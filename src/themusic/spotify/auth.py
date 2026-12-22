"""Spotify Authorization Code + PKCE flow (no client secret needed).

Spotify requires loopback redirect URIs to use an explicit IP (127.0.0.1),
not "localhost", so the default redirect is http://127.0.0.1:8888/callback.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

AUTH_URL = "https://accounts.spotify.com/authorize"
TOKEN_URL = "https://accounts.spotify.com/api/token"
PLAYBACK_SCOPE = "user-modify-playback-state"
SCOPES = [
    "user-read-recently-played",
    "user-top-read",
    "user-library-read",
    "playlist-read-private",
    "playlist-modify-private",
    "playlist-modify-public",
    PLAYBACK_SCOPE,
]


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)[:128]
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


class TokenStore:
    # Login and API clients can use separate auth objects pointing at the same file.
    lock = threading.RLock()

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> dict | None:
        if not self.path.exists():
            return None
        return json.loads(self.path.read_text())

    def save(self, token: dict) -> None:
        with self.lock:
            with tempfile.NamedTemporaryFile(dir=self.path.parent, mode="w", delete=False) as f:
                tmp = Path(f.name)
                try:
                    json.dump(token, f)
                    f.flush()
                    tmp.replace(self.path)
                finally:
                    tmp.unlink(missing_ok=True)


class SpotifyAuth:
    def __init__(self, client_id: str, redirect_uri: str, store: TokenStore):
        self.client_id = client_id
        self.redirect_uri = redirect_uri
        self.store = store

    def login(self, open_browser: bool = True, timeout: int = 180) -> dict:
        url, state, verifier = self.authorize()
        code = self._wait_for_code(url, state, open_browser, timeout)
        return self.exchange(code, verifier)

    def authorize(self, *, choose_account: bool = False) -> tuple[str, str, str]:
        verifier, challenge = _pkce_pair()
        state = secrets.token_urlsafe(16)
        url = AUTH_URL + "?" + urlencode(
            {
                "client_id": self.client_id,
                "response_type": "code",
                "redirect_uri": self.redirect_uri,
                "code_challenge_method": "S256",
                "code_challenge": challenge,
                "scope": " ".join(SCOPES),
                "state": state,
                **({"show_dialog": "true"} if choose_account else {}),
            }
        )
        return url, state, verifier

    def exchange(self, code: str, verifier: str) -> dict:
        resp = httpx.post(
            TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": self.redirect_uri,
                "client_id": self.client_id,
                "code_verifier": verifier,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return self._store(resp.json())

    def access_token(self) -> str:
        # Refresh tokens can rotate: read again under the lock, not before acquiring it.
        with self.store.lock:
            token = self.store.load()
            if token is None:
                raise RuntimeError("Not logged in to Spotify. Run `themusic login` first.")
            if token["expires_at"] - 60 < time.time():
                token = self.refresh(token)
            return token["access_token"]

    def has_playback_scope(self) -> bool:
        token = self.store.load() or {}
        return PLAYBACK_SCOPE in (token.get("scope") or "").split()

    def refresh(self, token: dict) -> dict:
        resp = httpx.post(
            TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "refresh_token": token["refresh_token"],
                "client_id": self.client_id,
            },
            timeout=30,
        )
        if resp.status_code == 400:
            # Spotify refresh tokens expire ~6 months after authorization.
            raise RuntimeError("Spotify session expired. Run `themusic login` again.")
        resp.raise_for_status()
        new = resp.json()
        new.setdefault("refresh_token", token["refresh_token"])
        new.setdefault("scope", token.get("scope", ""))
        return self._store(new)

    def _store(self, payload: dict) -> dict:
        token = {
            "access_token": payload["access_token"],
            "refresh_token": payload.get("refresh_token"),
            "expires_at": time.time() + int(payload.get("expires_in", 3600)),
            "scope": payload.get("scope", ""),
        }
        self.store.save(token)
        return token

    def _wait_for_code(self, url: str, state: str, open_browser: bool, timeout: int) -> str:
        parsed = urlparse(self.redirect_uri)
        result: dict[str, str] = {}

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                qs = parse_qs(urlparse(self.path).query)
                if urlparse(self.path).path != parsed.path:
                    self.send_response(404)
                    self.end_headers()
                    return
                if qs.get("state", [""])[0] != state:
                    result["error"] = "state_mismatch"
                elif "error" in qs:
                    result["error"] = qs["error"][0]
                else:
                    result["code"] = qs.get("code", [""])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                msg = "Logged in. You can close this tab." if "code" in result else "Login failed."
                self.wfile.write(f"<html><body><h3>{msg}</h3></body></html>".encode())

            def log_message(self, *args):
                pass

        server = HTTPServer((parsed.hostname or "127.0.0.1", parsed.port or 8888), Handler)
        server.timeout = 1
        thread = threading.Thread(target=self._serve_until, args=(server, result, timeout))
        thread.start()
        print(f"Opening Spotify login. If the browser doesn't open, visit:\n{url}\n")
        if open_browser:
            webbrowser.open(url)
        thread.join()
        server.server_close()
        if "code" not in result:
            raise RuntimeError(f"Spotify login failed: {result.get('error', 'timed out')}")
        return result["code"]

    @staticmethod
    def _serve_until(server: HTTPServer, result: dict, timeout: int) -> None:
        deadline = time.time() + timeout
        while not result and time.time() < deadline:
            server.handle_request()
