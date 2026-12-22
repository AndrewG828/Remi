"""Thin Spotify Web API client limited to endpoints available on the Personal tier.

Not used (closed to new apps): /recommendations, /audio-features, /audio-analysis,
/artists/{id}/related-artists, /artists/{id}/top-tracks, batch /tracks.
Search is capped at limit=10; playlists use /me/playlists and /playlists/{id}/items.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from email.utils import parsedate_to_datetime
from math import ceil
from typing import Any

import httpx

from ..cache import Cache
from ..models import Track
from .matching import SAME, Memory, Recording, best, recording
from .usage import SpotifyRateLimit, SpotifyUsage

API = "https://api.spotify.com/v1"


class SpotifyClient:
    def __init__(
        self,
        token_provider: Callable[[], str],
        cache: Cache | None = None,
        transport: httpx.BaseTransport | None = None,
        usage: SpotifyUsage | None = None,
    ):
        self._token = token_provider
        self.cache = cache or Cache()
        self.memory = Memory(self.cache)
        self.usage = usage or SpotifyUsage()
        self._standalone = usage is None
        self.automatic = False
        self.on_page: Callable[[int, int], None] | None = None
        self._http = httpx.Client(base_url=API, timeout=30, transport=transport)

    # ---- low level -------------------------------------------------------
    def _request(self, method: str, path: str, **kw: Any) -> Any:
        for attempt in range(4):
            with self.usage.attempt(automatic=self.automatic):
                backoff = 6 * 3600 if self.automatic else 900
                try:
                    token = self._token()
                    self.usage.record(method, path)
                    resp = self._http.request(
                        method, path, headers={"Authorization": f"Bearer {token}"}, **kw
                    )
                except (httpx.HTTPError, OSError, RuntimeError, ValueError):
                    self.usage.pause_auto(backoff)
                    raise
                if resp.status_code in (401, 403, 408) or resp.status_code >= 500:
                    self.usage.pause_auto(max(backoff, _cooldown(resp)[0]))
                if resp.status_code == 429:
                    delay, reason = _cooldown(resp)
                    retry_at = time.time() + delay
                    # Don't replay writes after a snapshot check or probe an exhausted quota.
                    if self.automatic:
                        self.usage.pause_auto(backoff)
                    retry = (not self.automatic and method == "GET" and reason != "quota"
                             and attempt < 3 and delay <= 30)
                    if retry and self._standalone:
                        # A private in-memory client can simply keep its lock through the wait.
                        time.sleep(delay)
                        continue
                    self.usage.block_until(retry_at, reason)
                    if not retry:
                        raise SpotifyRateLimit(retry_at, reason)
            if resp.status_code == 429:
                # Release shared storage while sleeping. The next attempt rechecks the deadline.
                time.sleep(delay)
                continue
            if path == "/me/player/play":
                if resp.status_code == 404:
                    raise RuntimeError(
                        "No active Spotify device. Open Spotify, play a song, then try again."
                    )
                if resp.status_code in (401, 403):
                    raise RuntimeError(
                        "Spotify playback requires Premium and playback permission. "
                        "Reconnect Spotify and try an active device that allows playback control."
                    )
            if path.startswith("/playlists/") and resp.status_code == 404:
                raise RuntimeError("Linked Spotify playlist unavailable. Save a new copy instead.")
            if resp.status_code == 403:
                raise RuntimeError(
                    f"Spotify returned 403 for {path}. Make sure your account is added under "
                    "User Management in the Spotify developer dashboard."
                )
            resp.raise_for_status()
            return resp.json() if resp.content else None
        raise RuntimeError(f"Spotify rate limited too many times on {path}")

    def _pages(self, path: str, params: dict | None = None,
               max_items: int | None = None) -> Iterator[list[dict]]:
        params = {"limit": 50, **(params or {})}
        url: str | None = path
        seen = 0
        visited = set()
        while url and (max_items is None or seen < max_items):
            if url in visited:
                raise RuntimeError("Spotify repeated a page. Retry sync without replacing your history.")
            visited.add(url)
            data = self._request("GET", url, params=params if url == path else None)
            items = data.get("items", [])
            if max_items is not None:
                items = items[:max_items - seen]
            seen += len(items)
            if self.on_page:
                self.on_page(seen, data.get("total") or 0)
            yield items
            if max_items is not None and seen >= max_items:
                return
            nxt = data.get("next")
            if nxt and nxt.split("?")[0] != API + path:
                raise RuntimeError("Unexpected next page for Spotify library.")
            url = nxt.removeprefix(API) if nxt else None

    def _paged(self, path: str, params: dict | None = None, max_items: int | None = None) -> Iterator[dict]:
        for page in self._pages(path, params, max_items):
            yield from page

    # ---- user data -------------------------------------------------------
    def me(self) -> dict:
        return self._request("GET", "/me")

    def top_tracks(self, time_range: str = "medium_term", max_items: int | None = None) -> list[Track]:
        items = self._paged("/me/top/tracks", {"time_range": time_range}, max_items)
        return [_to_track(t) for t in items]

    def top_artists(self, time_range: str = "medium_term", max_items: int | None = None) -> list[str]:
        return [a["name"] for a in self._paged("/me/top/artists", {"time_range": time_range}, max_items)]

    def recently_played(self) -> list[tuple[Track, str]]:
        """Last 50 plays as (track, played_at ISO timestamp). Spotify caps this at 50."""
        data = self._request("GET", "/me/player/recently-played", params={"limit": 50})
        return [(_to_track(i["track"]), i["played_at"]) for i in data.get("items", [])]

    def saved_pages(self, max_items: int | None = None) -> Iterator[list[Track]]:
        """Yield saved tracks in Spotify's newest-first order, without prefetching."""
        for page in self._pages("/me/tracks", max_items=max_items):
            yield [_to_track(i["track"]) for i in page if i and i.get("track") and i["track"].get("name")]

    def saved_tracks(self, max_items: int | None = None) -> list[Track]:
        return [track for page in self.saved_pages(max_items) for track in page]

    def start_playback(self, uris: list[str]) -> None:
        """Omitting device_id targets the active player, never a different device."""
        if not uris:
            raise ValueError("Select at least one track to play.")
        self._request("PUT", "/me/player/play", json={"uris": uris})

    # ---- catalog ---------------------------------------------------------
    def artist_tracks(self, artist: str) -> list[Track]:
        """Search, not the restricted top-tracks endpoint. Never trust a fuzzy hit."""
        name = artist.strip().casefold()
        if not name or '"' in name:
            return []
        key = f"sp:artist-tracks:v2:{name}"
        rows = self.cache.get(key)
        if rows is None:
            rows = [dict(name=r.name, artist=r.artists[0], spotify_uri=r.uri, image_url=r.cover)
                    for r in self._search(f'artist:"{artist}"') if r.artists[0].casefold() == name]
            self.cache.set(key, rows)
        return [Track(**row) for row in rows]

    def _search(self, query: str, offset: int = 0) -> list[Recording]:
        """One request. Everything it returns is remembered, not just the song it was for."""
        params: dict[str, Any] = {"q": query, "type": "track", "limit": 10}
        data = self._request("GET", "/search", params={**params, "offset": offset} if offset else params)
        items = ((data or {}).get("tracks") or {}).get("items") or []
        rows = [r for item in items if item and (r := recording(item))]
        self.memory.learn(rows)
        return rows

    def find_track(self, name: str, artist: str) -> str | None:
        """Resolve a Spotify URI. Another take of the song is used only when the one asked for isn't there."""
        return next(self.find_tracks([(name, artist)]))

    def find_tracks(self, songs: Sequence[tuple[str, str]]) -> Iterator[str | None]:
        """URIs for (title, artist) pairs, in order and in as few searches as possible.

        Each answer is stored before the next request, so a run stopped by a rate limit picks up
        where it left off.
        """
        tried: set[str] = set()
        for k, (name, artist) in enumerate(songs):
            known, row = self.memory.recall(name, artist)
            if not known and artist.casefold() not in tried:
                tried.add(artist.casefold())
                self._search_artist(artist, [n for n, a in songs[k:] if a.casefold() == artist.casefold()])
                known, row = self.memory.recall(name, artist)
            if not known:
                title, by = (x.replace('"', " ") for x in (name, artist))
                self._search(f'track:"{title}" artist:"{by}"')
                row = self.memory.settle(name, artist)
            yield row.uri if row else None

    def _search_artist(self, artist: str, names: list[str]) -> None:
        """Look for several songs by one artist at once, for as long as that beats asking one by one."""
        def missing() -> int:
            return sum(not self.memory.recall(n, artist)[0] for n in dict.fromkeys(names))

        left = missing()
        for page in range(3):
            if left < 3 or '"' in artist or len(self._search(f'artist:"{artist}"', 10 * page)) < 10:
                return
            before, left = left, missing()
            if before - left < 2:
                return

    def searches_needed(self, songs: Iterable[tuple[str, str]]) -> int:
        """Roughly how many requests `find_tracks` would make. Asks nothing itself."""
        return sum(not self.memory.recall(name, artist)[0] for name, artist in dict.fromkeys(songs))

    def cover_art(self, name: str, artist: str) -> str | None:
        """Artwork of this exact song from an earlier search. A picture is never worth a request."""
        row, grade = best(self.memory.by(artist), name, artist)
        return row.cover if row and grade <= SAME else None

    # ---- playlists -------------------------------------------------------
    def create_playlist(self, name: str, description: str = "", public: bool = False) -> dict:
        return self._request(
            "POST", "/me/playlists",
            json={"name": name, "description": description[:300], "public": public},
        )

    def add_items(self, playlist_id: str, uris: list[str]) -> str | None:
        snapshot = None
        for i in range(0, len(uris), 100):
            result = self._request("POST", f"/playlists/{playlist_id}/items",
                                   json={"uris": uris[i : i + 100]})
            snapshot = _snapshot(result)
        return snapshot

    def playlist_details(self, playlist_id: str) -> dict:
        result = self._request("GET", f"/playlists/{playlist_id}",
                               params={"fields": "snapshot_id,name,description"})
        _snapshot(result)
        return result

    def playlist_items(self, playlist_id: str) -> Iterator[dict]:
        for row in self._paged(f"/playlists/{playlist_id}/items",
                               {"additional_types": "track,episode"}):
            # Keep unavailable items in the diff. Older API responses use "track".
            yield row.get("item") or row.get("track") or {}

    def replace_items(self, playlist_id: str, uris: list[str]) -> str:
        if not 1 <= len(uris) <= 100:
            raise ValueError("Select 1 to 100 tracks for the playlist update.")
        return _snapshot(self._request("PUT", f"/playlists/{playlist_id}/items", json={"uris": uris}))

    def update_details(self, playlist_id: str, name: str, description: str) -> None:
        self._request("PUT", f"/playlists/{playlist_id}",
                      json={"name": name, "description": description[:300]})


def _snapshot(data: dict | None) -> str:
    value = (data or {}).get("snapshot_id")
    if not isinstance(value, str) or not value:
        raise RuntimeError("Could not verify the Spotify playlist version. Check Spotify and retry.")
    return value


def _cooldown(resp: httpx.Response) -> tuple[int, str]:
    body = _json_or_none(resp)
    reasons = []
    if isinstance(body, dict):
        reasons.append(body.get("reason"))
        if isinstance(body.get("error"), dict):
            reasons.append(body["error"].get("reason"))
    value = resp.headers.get("Retry-After", "")
    try:
        delay = int(value)
    except ValueError:
        try:
            delay = ceil(parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            delay = None
    reason = "unknown"
    if "QUOTA_EXCEEDED" in reasons:
        reason = "quota"
    elif delay is not None or "RATE_LIMIT_EXCEEDED" in reasons:
        reason = "rate"
    # Without a usable Retry-After, pause locally for a minute rather than guessing
    # the server's reset time and repeatedly retrying a potentially exhausted quota.
    return (max(1, delay) if delay is not None else 60), reason


def _cover(t: dict) -> str | None:
    images = (t.get("album") or {}).get("images") or []
    return next((i["url"] for i in images if i and i.get("url")), None)


def _to_track(t: dict) -> Track:
    artist = t["artists"][0]["name"] if t.get("artists") else ""
    return Track(name=t["name"], artist=artist, spotify_uri=t.get("uri"), image_url=_cover(t))


def _json_or_none(resp: httpx.Response) -> dict | None:
    try:
        return resp.json()
    except ValueError:
        return None
