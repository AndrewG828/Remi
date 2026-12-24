"""Opt-in shared server. No fallback to the local owner's login."""

from __future__ import annotations

import hashlib
import re
import secrets
import threading
import time
from dataclasses import dataclass, replace
from math import ceil
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from ..config import Settings
from ..spotify import SpotifyAuth, SpotifyClient, TokenStore
from ..spotify.usage import SpotifyRateLimit, SpotifyUsage
from .app import create_app, mount_frontend
from .services import SharedEncoder, default_services

FLOW_TTL = 600
SESSION_TTL = 7 * 86400
GUEST_TTL = 365 * 86400
GUEST_ROUTES = {
    "GET": {"status", "search", "playlists", "feedback", "evals"},
    "POST": {"intent", "playlist", "playlists", "refresh", "artwork", "feedback", "evals", "evals/vote"},
}


def guest_route(method: str, path: str) -> bool:
    route = path.removeprefix("/api/").rstrip("/")
    return route in GUEST_ROUTES.get(method, ()) or (
        method == "GET" and bool(re.fullmatch(r"jobs/[a-f0-9]+|preview/[0-9]+", route))
    )


class MemoryTokens(TokenStore):
    """Shared mode never writes a Spotify credential into the owner's token file."""

    def __init__(self):
        self.lock = threading.RLock()
        self.token: dict | None = None

    def load(self) -> dict | None:
        with self.lock:
            return self.token

    def save(self, token: dict | None) -> None:
        with self.lock:
            self.token = token


@dataclass
class Flow:
    state: str
    verifier: str
    expires: float


@dataclass
class Account:
    app: FastAPI
    tokens: MemoryTokens
    guest: bool = False


@dataclass
class Session:
    account: Account
    tag: str
    expires: float


class Registry:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.usage = SpotifyUsage(settings.usage_path)
        self.encoder = SharedEncoder(settings.embedding_model)
        self.accounts: dict[str, Account] = {}
        self.sessions: dict[str, Session] = {}
        self.flows: dict[str, Flow] = {}
        self.lock = threading.RLock()

    def remove(self, sid: str) -> None:
        with self.lock:
            old = self.sessions.pop(sid, None)
            if old and not any(s.account is old.account for s in self.sessions.values()):
                old.account.tokens.save(None)

    def prune(self) -> None:
        with self.lock:
            now = time.monotonic()
            for sid, session in list(self.sessions.items()):
                if session.expires <= now:
                    self.remove(sid)
            for key, flow in list(self.flows.items()):
                if flow.expires <= now:
                    del self.flows[key]

    def current(self, sid: str) -> Session | None:
        with self.lock:
            self.prune()
            return self.sessions.get(sid)

    def start_flow(self, old: str, state: str, verifier: str) -> str:
        key = secrets.token_urlsafe(32)
        with self.lock:
            self.prune()
            self.flows.pop(old, None)
            if len(self.flows) >= 128:
                raise HTTPException(429, "Too many pending logins. Try again later.")
            self.flows[key] = Flow(state, verifier, time.monotonic() + FLOW_TTL)
        return key

    def take_flow(self, key: str, state: str) -> str | None:
        """Each sign-in attempt can finish once, in the browser that started it."""
        with self.lock:
            self.prune()
            flow = self.flows.get(key)
            if not flow or state != flow.state:
                return None
            del self.flows[key]
            return flow.verifier

    def _session(self, account: Account) -> str:
        sid = secrets.token_urlsafe(32)
        self.sessions[sid] = Session(account, secrets.token_urlsafe(16), time.monotonic() + SESSION_TTL)
        return sid

    def guest(self, key: str) -> tuple[str, str]:
        # A separate browser cookie remembers a guest library, not a Spotify identity.
        # Never use a browser-supplied value as a directory name or new guest ID.
        root = self.settings.home / "guests"
        with self.lock:
            guests = [s.account for s in self.sessions.values() if s.account.guest]
            if len(guests) >= 32:
                raise HTTPException(429, "Too many active guest sessions. Try again later.")
            home = root / hashlib.sha256(key.encode()).hexdigest()
            if not key or not home.is_dir():
                key = secrets.token_urlsafe(32)
                home = root / hashlib.sha256(key.encode()).hexdigest()
                home.mkdir(mode=0o700, parents=True)
            for account in guests:
                if account.app.state.services.library_home == home:
                    return self._session(account), key
            tokens = MemoryTokens()
            config = replace(self.settings, home=home, spotify_client_id="", llm_api_key="")
            services = default_services(config, token_store=tokens, encoder=self.encoder)
            account = Account(create_app(services, static_dir=None, shared=True), tokens, guest=True)
            return self._session(account), key

    def sign_in(self, profile: dict, token: dict) -> str:
        # The account comes only from Spotify /me, never from browser input.
        uid = profile["id"]
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError("Missing Spotify identity")
        with self.lock:
            if uid not in self.accounts:
                home = self.settings.home / "accounts" / hashlib.sha256(uid.encode()).hexdigest()
                home.mkdir(mode=0o700, parents=True, exist_ok=True)
                tokens = MemoryTokens()
                services = default_services(replace(self.settings, home=home),
                                            usage=self.usage, token_store=tokens, encoder=self.encoder)
                self.accounts[uid] = Account(create_app(services, static_dir=None, shared=True), tokens)
            account = self.accounts[uid]
            account.tokens.save(token)
            account.app.state.services._me = profile
            return self._session(account)


def create_shared_app(settings: Settings, origin: str, registry: Registry | None = None) -> FastAPI:
    """Serve the UI and its OAuth callback on the same trusted origin."""
    settings.require("spotify_client_id")
    origin = origin.rstrip("/")
    url = urlsplit(origin)
    secure = url.scheme == "https"
    if (not url.hostname or url.username is not None or url.netloc != url.netloc.lower()
            or origin != f"{url.scheme}://{url.netloc}"
            or not (secure or (url.scheme == "http" and url.hostname in {"127.0.0.1", "::1"}))):
        raise ValueError("Use an HTTPS origin without a path, or http://127.0.0.1:8000 for local testing.")
    settings = replace(settings, spotify_redirect_uri=origin + "/callback")
    registry = registry or Registry(settings)
    app = FastAPI(openapi_url=None)
    app.state.registry = registry
    prefix = "__Host-" if secure else ""
    session_cookie, flow_cookie = prefix + "music_session", prefix + "music_flow"
    guest_cookie = prefix + "remi_guest"
    guest_available = url.hostname in {"127.0.0.1", "::1"}
    cookie_options = dict(httponly=True, secure=secure, samesite="lax", path="/")

    @app.middleware("http")
    async def boundaries(request: Request, call_next):
        if request.headers.get("host") != url.netloc:
            return JSONResponse({"detail": "Unexpected host"}, status_code=400)
        if request.method not in {"GET", "HEAD"} and request.headers.get("origin") != origin:
            return JSONResponse({"detail": "Unexpected origin"}, status_code=403)
        path = request.scope["path"]
        if path.startswith("/api/") or path == "/callback":
            sid = request.cookies.get(session_cookie, "")
            session = await run_in_threadpool(registry.current, sid)
            request.state.session = session
            if session:
                request.state.session_tag = session.tag
        response = await call_next(request)
        policy = "private, no-store"
        if response.status_code in {200, 304}:
            if re.fullmatch(r"/assets/[\w.-]+-[\w-]{8,}\.(js|css)", path):
                policy = "public, max-age=31536000, immutable"
            elif (re.fullmatch(r"/art/[\w-]+\.webp", path)
                  and response.headers.get("content-type") == "image/webp"):
                policy = "public, max-age=3600"
        response.headers["Cache-Control"] = policy
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.post("/api/guest")
    def enter_guest(request: Request):
        if not guest_available:
            raise HTTPException(403, "Guest mode is only available locally.")
        if request.state.session:
            raise HTTPException(409, "Sign out before switching accounts.")
        sid, key = registry.guest(request.cookies.get(guest_cookie, ""))
        response = JSONResponse({"ok": True})
        response.set_cookie(guest_cookie, key, max_age=GUEST_TTL, **cookie_options)
        response.set_cookie(session_cookie, sid, max_age=SESSION_TTL, **cookie_options)
        response.delete_cookie(flow_cookie, **cookie_options)
        return response

    @app.post("/api/login")
    def login(request: Request):
        if request.state.session:
            raise HTTPException(409, "Sign out before switching accounts.")
        retry_at = registry.usage.summary()["retry_at"]
        if retry_at:
            raise HTTPException(429, "Spotify sign-in is paused. Try again after the cooldown.",
                                headers={"Retry-After": str(max(1, ceil(retry_at - time.time())))})
        auth = SpotifyAuth(settings.spotify_client_id, settings.spotify_redirect_uri, MemoryTokens())
        target, state, verifier = auth.authorize(choose_account=True)
        key = registry.start_flow(request.cookies.get(flow_cookie, ""), state, verifier)
        response = JSONResponse({"url": target})
        response.set_cookie(flow_cookie, key, max_age=FLOW_TTL, **cookie_options)
        return response

    @app.get("/callback")
    def callback(request: Request, state: str = "", code: str = "", error: str = ""):
        key = request.cookies.get(flow_cookie, "")
        verifier = None if request.state.session else registry.take_flow(key, state)
        if verifier is None:
            return RedirectResponse("/?login_error=expired", 303)
        if error or not code:
            return RedirectResponse("/?login_error=denied", 303)
        try:
            if registry.usage.summary()["retry_at"]:
                return RedirectResponse("/?login_error=paused", 303)
            auth = SpotifyAuth(settings.spotify_client_id, settings.spotify_redirect_uri, MemoryTokens())
            token = auth.exchange(code, verifier)
            profile = SpotifyClient(auth.access_token, usage=registry.usage).me()
            sid = registry.sign_in(profile, token)
        except SpotifyRateLimit:
            return RedirectResponse("/?login_error=paused", 303)
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError, OSError):
            return RedirectResponse("/?login_error=failed", 303)
        response = RedirectResponse("/", 303)
        response.delete_cookie(flow_cookie, **cookie_options)
        response.set_cookie(session_cookie, sid, max_age=SESSION_TTL, **cookie_options)
        return response

    @app.post("/api/logout")
    def logout(request: Request):
        session = request.state.session
        if session and request.headers.get("x-music-session") != session.tag:
            raise HTTPException(401, "Session changed")
        registry.remove(request.cookies.get(session_cookie, ""))
        response = JSONResponse({"ok": True})
        response.delete_cookie(session_cookie, **cookie_options)
        return response

    async def private_api(scope: Scope, receive: Receive, send: Send):
        request = Request(scope)
        session = request.state.session
        if not session and scope["path"] == "/api/status" and request.method == "GET":
            usage = await run_in_threadpool(registry.usage.summary)
            response = JSONResponse({"multi_user": True, "logged_in": False,
                                     "guest_available": guest_available,
                                     "retry_at": usage["retry_at"],
                                     "spotify_configured": True, "login": {"status": "idle"}})
        elif not session or ((request.method != "GET" or "x-music-session" in request.headers) and
                             request.headers.get("x-music-session") != session.tag):
            response = JSONResponse({"detail": "Sign in again"}, status_code=401)
        elif session.account.guest and not guest_route(request.method, scope["path"]):
            response = JSONResponse({"detail": "Requires Spotify sign-in."}, status_code=403)
        else:
            await session.account.app({**scope, "root_path": ""}, receive, send)
            return
        await response(scope, receive, send)

    app.mount("/api", private_api)
    mount_frontend(app)
    return app
