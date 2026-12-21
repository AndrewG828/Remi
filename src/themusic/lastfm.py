"""Last.fm API client: similar artists, top tracks, and crowd-sourced tags.

Last.fm fills the gap left by Spotify's removed related-artists and audio-features
endpoints. Tags ("late night", "melodic rap", "chill") are our vibe signal.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from .cache import Cache
from .models import Track, norm

API = "https://ws.audioscrobbler.com/2.0/"
# Tags that carry no vibe information.
JUNK_TAGS = {"seen live", "favorites", "favourite", "favorite", "my favorite", "love", "awesome",
             "beautiful", "spotify", "albums i own", "under 2000 listeners"}


def _as_list(x: Any) -> list:
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


class LastFM:
    def __init__(
        self,
        api_key: str,
        cache: Cache | None = None,
        transport: httpx.BaseTransport | None = None,
        min_interval: float = 0.2,
    ):
        self.api_key = api_key
        self.cache = cache or Cache()
        self._http = httpx.Client(timeout=20, transport=transport)
        self._min_interval = min_interval
        self._last = 0.0

    def _call(self, method: str, **params: Any) -> dict:
        key = "lfm:" + method + ":" + "&".join(f"{k}={norm(str(v))}" for k, v in sorted(params.items()))
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        wait = self._min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        resp = self._http.get(
            API,
            params={"method": method, "api_key": self.api_key, "format": "json",
                    "autocorrect": 1, **params},
        )
        data = resp.json() if resp.content else {}
        if "error" in data:
            # 6 = not found: cache the miss so we don't keep asking.
            if data["error"] == 6:
                self.cache.set(key, {})
                return {}
            raise RuntimeError(f"Last.fm {method} failed: {data.get('message')}")
        resp.raise_for_status()
        self.cache.set(key, data)
        return data

    def artist_exists(self, artist: str, min_listeners: int = 5000) -> str | None:
        """Return the canonical artist name if it's a real, reasonably known artist."""
        data = self._call("artist.getInfo", artist=artist)
        info = data.get("artist")
        if not info:
            return None
        listeners = int((info.get("stats") or {}).get("listeners", 0))
        return info["name"] if listeners >= min_listeners else None

    def similar_artists(self, artist: str, limit: int = 30) -> list[tuple[str, float]]:
        data = self._call("artist.getSimilar", artist=artist, limit=limit)
        out = []
        for a in _as_list((data.get("similarartists") or {}).get("artist")):
            out.append((a["name"], float(a.get("match", 0))))
        return out

    def artist_top_tracks(self, artist: str, limit: int = 15) -> list[Track]:
        data = self._call("artist.getTopTracks", artist=artist, limit=limit)
        out = []
        for t in _as_list((data.get("toptracks") or {}).get("track")):
            out.append(Track(name=t["name"], artist=t["artist"]["name"],
                             listeners=int(t.get("listeners", 0))))
        return out

    def tag_top_tracks(self, tag: str, limit: int = 50) -> list[Track]:
        data = self._call("tag.getTopTracks", tag=tag, limit=limit)
        return [Track(name=t["name"], artist=t["artist"]["name"])
                for t in _as_list((data.get("tracks") or {}).get("track"))]

    def track_tags(self, artist: str, track: str, limit: int = 12) -> list[str]:
        data = self._call("track.getTopTags", artist=artist, track=track)
        return _clean_tags((data.get("toptags") or {}).get("tag"), limit)

    def artist_tags(self, artist: str, limit: int = 12) -> list[str]:
        data = self._call("artist.getTopTags", artist=artist)
        return _clean_tags((data.get("toptags") or {}).get("tag"), limit)


def _clean_tags(raw: Any, limit: int) -> list[str]:
    tags = []
    for t in _as_list(raw):
        name = t["name"].strip().lower()
        if int(t.get("count", 0)) < 5 or name in JUNK_TAGS or len(name) > 30:
            continue
        tags.append(name)
    return tags[:limit]
