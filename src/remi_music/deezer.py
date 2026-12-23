"""Deezer public API catalog: related artists, top tracks, genres and mood playlists.

No API key is required.

Vibe signal: instead of crowd tags, we search user-made Deezer playlists for the
mood ("late night vibes") and treat membership in those playlists as a tag.
A track that appears in many "late night" playlists *is* a late-night track
according to thousands of listeners. That's collaborative tagging via co-occurrence.
"""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from . import vocab
from .cache import Cache
from .models import Track, norm

API = "https://api.deezer.com"
# Another take of a song says so in brackets or after a dash. "Live Forever" and "Cover Me" are only titles.
_OTHER_TAKE = re.compile(
    r"(?:[(\[][^)\]]*|\s[-–—]\s.*)\b(?:(?<!to )live|remix\w*|rmx|covers?|tribute|medley|demo|karaoke|"
    r"instrumental\w*|sped|speed up|slowed|reverb|nightcore|a[ -]?c+ap+ella|8d)\b", re.I)
# Many Latin hits only exist as a concert recording, so these just make way for a studio take.
_IN_CONCERT = re.compile(r"\b(?:vivo|directo|unplugged)\b", re.I)
# Remixes and covers are told by the song. "Live Through This" is a studio album.
_LIVE_ALBUM = re.compile(r"^live$|(?:[(\[]|\s[-–—]\s)live\b|\blive (?:at|in|from)\b", re.I)
_FEW_SONGS = 12  # fewer than this can't carry a mix of one artist

# Playlist titles use compact spellings as well as punctuation-separated words.
_GENRE_FORMS = {
    "hip hop": "hiphop", "lo fi": "lofi", "k pop": "kpop", "r b": "rnb", "r and b": "rnb",
    "dance hall": "dancehall", "drum and bass": "dnb", "drum bass": "dnb", "edm": "electronic",
}
_GENRE_PATTERN = re.compile(r"\b(?:" + "|".join(_GENRE_FORMS) + r")\b")


@dataclass
class DeezerTrack(Track):
    """A song with what its Deezer row says about limits a request may set. None: it doesn't say."""

    explicit: bool | None = None
    seconds: int | None = None
    credits: tuple[str, ...] = ()  # everyone who performs on it
    full_title: str = ""  # with the guest or version that the name may leave out


def _full_name(value: str) -> str:
    """Unlike discovery keys, retain punctuation, scripts and qualifiers."""
    return " ".join(unicodedata.normalize("NFC", value.casefold()).split())


def _latin_fold(value: str) -> str:
    # Allow unaccented Latin input, but never discard letters in other scripts.
    folded = re.sub(r"[\u0300-\u036f]", "", unicodedata.normalize("NFD", value))
    return folded if folded and folded.isascii() else value


class Deezer:
    def __init__(self, cache: Cache | None = None, transport: httpx.BaseTransport | None = None,
                 min_interval: float = 0.11):
        self.cache = cache or Cache()
        self._http = httpx.Client(base_url=API, timeout=20, transport=transport)
        self._min_interval = min_interval
        self._last = 0.0
        self._pace = threading.Lock()
        # Recheck the cache under a bounded set of locks: a repeated keystroke
        # can reach us while the browser's cancelled request is still in flight.
        self._search_locks = [threading.Lock() for _ in range(32)]
        self._genres: dict[int, str] | None = None

    def _get(self, path: str, *, interactive: bool = False, **params: Any) -> dict:
        if "q" in params:
            mode = "interactive" if interactive else "query"
            key = f"dz:{mode}:{path}:{params['limit']}:{_full_name(params['q'])}"
        else:
            key = "dz:" + path + "?" + "&".join(f"{k}={norm(str(v))}" for k, v in sorted(params.items()))
        cached = self.cache.get(key)
        if cached is not None and not cached.get("error"):  # Ignore legacy cached quota failures.
            return cached
        for attempt in range(4):
            with self._pace:
                wait = self._min_interval - (time.monotonic() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            resp = self._http.get(path, params=params)
            resp.raise_for_status()
            data = resp.json()
            err = data.get("error") if isinstance(data, dict) else None
            if err:
                if err.get("code") == 4 and not interactive and attempt < 3:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                if err.get("code") == 800:  # no data
                    data = {}
                    break
                raise RuntimeError(f"Deezer {path} failed: {err.get('message')}")
            break
        self.cache.set(key, data)
        return data

    # ---- artists ---------------------------------------------------------
    def _artist(self, name: str) -> dict | None:
        want = _full_name(name)
        if not want:
            return None
        data = self._get("/search/artist", q=name, limit=5)
        items = data.get("data", [])
        for a in items:
            if _full_name(a["name"]) == want:
                return a
        folded = _latin_fold(want)
        if folded.isascii():
            for a in items:
                if _latin_fold(_full_name(a["name"])) == folded:
                    return a
        return None

    def artist_exists(self, name: str, min_fans: int = 5000) -> str | None:
        a = self._artist(name)
        if a and _full_name(a["name"]) == _full_name(name):
            return a["name"]
        return a["name"] if a and a.get("nb_fan", 0) >= min_fans else None

    def related(self, artist: str, limit: int = 20) -> list[tuple[str, int | None]]:
        """Artists played alongside this one, closest first, with their catalog ids."""
        a = self._artist(artist)
        rows = self._get(f"/artist/{a['id']}/related", limit=limit).get("data", []) if a else []
        return [(r["name"], r.get("id")) for r in rows[:limit]]

    def similar_artists(self, artist: str, limit: int = 20) -> list[tuple[str, float]]:
        rel = self.related(artist, limit)
        # Deezer returns related artists ranked but unscored; turn rank into a 1.0 -> 0.4 score.
        return [(name, round(1.0 - 0.6 * i / len(rel), 3)) for i, (name, _) in enumerate(rel)]

    def artist_top_tracks(self, artist: str, limit: int = 10) -> list[Track]:
        a = self._artist(artist)
        if not a:
            return []
        rows = self._get(f"/artist/{a['id']}/top", limit=limit).get("data", [])
        return [_track(r) for r in rows]

    def artist_songs(self, artist: str, artist_id: int | None = None, *, clean: bool = False,
                     seasonal: bool = False) -> list[Track]:
        """An artist's own studio recordings, best known first. An id avoids mixing up shared names.

        The top list is short or wrong for some artists, so a few of their albums fill it up.
        """
        if artist_id is None:
            artist_id = (self._artist(artist) or {}).get("id")
        if not artist_id:
            return []

        def usable(title: str, unwanted: re.Pattern) -> bool:
            return not unwanted.search(title) and (seasonal or not vocab.SEASONAL.search(title))

        songs: dict[str, Track] = {}
        concerts: dict[str, Track] = {}

        def keep(rows: list[dict]) -> None:
            for r in rows:
                if r["artist"].get("id") != artist_id or clean and r.get("explicit_lyrics"):
                    continue
                album = (r.get("album") or {}).get("title") or ""
                if usable(r["title"], _OTHER_TAKE) and usable(album, _LIVE_ALBUM):
                    track = _track(r)
                    takes = concerts if _IN_CONCERT.search(f"{r['title']} {album}") else songs
                    takes.setdefault(track.key, track)

        keep(self._get(f"/artist/{artist_id}/top", limit=50).get("data", []))
        if len(concerts | songs) < _FEW_SONGS:
            albums = self._get(f"/artist/{artist_id}/albums", limit=100).get("data", [])
            records = [a for a in albums if a.get("record_type") in ("album", "ep")
                       and usable(a["title"], _LIVE_ALBUM) and not _OTHER_TAKE.search(a["title"])]
            for album in (records or albums)[:4]:
                rows = self._get(f"/album/{album['id']}/tracks", limit=50).get("data", [])
                keep([{**r, "album": album} for r in rows])
        return sorted((concerts | songs).values(), key=lambda t: -t.listeners)

    def cached_artist_tracks(self, artist: str) -> list[Track]:
        """Read only unexpired exact matches. A Discovery retry must never fetch."""
        name = _full_name(artist)
        lookup = self.cache.get(f"dz:query:/search/artist:5:{name}") or {}
        for match in lookup.get("data", []):
            if _full_name(match["name"]) != name:
                continue
            for depth in (200, 100, 50, 20, 16, 10, 8):
                chart = self.cache.get(f"dz:/artist/{match['id']}/top?limit={depth}") or {}
                if chart.get("data") and not chart.get("error"):
                    return [_track(row) for row in chart["data"]
                            if _full_name(row["artist"]["name"]) == name
                            and not _OTHER_TAKE.search(row["title"])]
            break
        return []

    def artist_tags(self, artist: str, limit: int = 5) -> list[str]:
        """Genres of the artist's recent albums (e.g. 'rap/hip hop', 'r&b')."""
        a = self._artist(artist)
        if not a:
            return []
        albums = self._get(f"/artist/{a['id']}/albums", limit=10).get("data", [])
        genres = self._genre_names()
        counts = Counter(genres[g] for al in albums if (g := al.get("genre_id")) in genres)
        return [g for g, _ in counts.most_common(limit)]

    def _genre_names(self) -> dict[int, str]:
        if self._genres is None:
            rows = self._get("/genre").get("data", [])
            self._genres = {r["id"]: r["name"].lower() for r in rows if r["id"] != 0}
        return self._genres

    # ---- moods via playlists --------------------------------------------
    @staticmethod
    def _phrase(value: str) -> str:
        words = "".join(c if c.isalnum() or unicodedata.category(c).startswith("M") else " "
                        for c in _full_name(value))
        return _latin_fold(" ".join(words.split()))

    def match_theme(self, query: str) -> str | None:
        """Confirm a theme against a nonempty playlist before fetching its tracks."""
        want = self._phrase(query)
        if not want:
            return None
        rows = self._get("/search/playlist", q=query, limit=10).get("data", [])
        for row in rows:
            title = self._phrase(row.get("title") or "")
            if (row.get("nb_tracks") or 0) > 0 and f" {want} " in f" {title} ":
                return query
        return None

    def reference_neighbors(self, track: Track, limit: int = 30) -> list[Track]:
        """Find neighbors only in song-themed playlists containing the actual recording."""
        want = self._phrase(track.name)
        if not want or limit <= 0:
            return []
        try:
            rows = self._get("/search/playlist", q=f"{track.name} {track.artist}", limit=10)
        except (httpx.HTTPError, RuntimeError, ValueError):
            return []  # Optional signal; artist and model retrieval can still work.
        playlists = dict.fromkeys(
            p["id"] for p in rows.get("data", []) if p.get("id")
            and f" {want} " in f" {self._phrase(p.get('title') or '')} "
        )
        scores: Counter[str] = Counter()
        found: dict[str, Track] = {}
        for pid in list(playlists)[:2]:
            try:
                data = self._get(f"/playlist/{pid}/tracks", limit=100)
            except (httpx.HTTPError, RuntimeError, ValueError):
                continue
            songs = [r for r in data.get("data", [])[:100]
                     if r.get("title") and (r.get("artist") or {}).get("name")]
            anchor = next((i for i, r in enumerate(songs) if (
                r["id"] == track.deezer_id if track.deezer_id and r.get("id") else
                Track(r["title"], r["artist"]["name"]).feedback_key == track.feedback_key
            )), None)
            if anchor is None:
                continue
            # One vote per playlist. Break ties by proximity to the reference.
            seen = {track.key}
            for i in sorted(range(len(songs)), key=lambda j: abs(j - anchor)):
                if i == anchor:
                    continue
                t = _track(songs[i])
                if t.key not in seen:
                    seen.add(t.key)
                    found.setdefault(t.key, t)
                    scores[t.key] += 1 + 0.25 / abs(i - anchor)
        return [found[key] for key, _ in scores.most_common(limit)]

    @classmethod
    def _chart_phrase(cls, value: str) -> str:
        return _GENRE_PATTERN.sub(lambda m: _GENRE_FORMS[m[0]], cls._phrase(value))

    def tag_top_tracks(self, tag: str, limit: int = 60, playlists: int = 5) -> list[Track]:
        """Tracks that recur across user playlists matching the mood/genre phrase."""
        tag = re.sub(r"^holiday\b", "christmas", tag)  # "holiday" playlists are as often about summer
        want = self._chart_phrase(tag)
        if not want or limit <= 0 or playlists <= 0:
            return []
        return self._playlist_chart(tag, (want,), limit, playlists, playlists * 2)

    def joint_top_tracks(self, genre: str, mood: str, limit: int = 40) -> list[Track]:
        """Require both phrases in one playlist title, in either order."""
        phrases = self._chart_phrase(genre), self._chart_phrase(mood)
        if not all(phrases) or phrases[0] == phrases[1] or limit <= 0:
            return []
        try:
            return self._playlist_chart(f"{genre} {mood}", phrases, limit, 3, 10)
        except (httpx.HTTPError, RuntimeError, ValueError):
            return []  # The independent charts still provide a complete baseline.

    def _playlist_chart(self, query: str, phrases: tuple[str, ...], limit: int,
                        playlists: int, search_limit: int) -> list[Track]:
        found = self._get("/search/playlist", q=query, limit=search_limit).get("data", [])
        # Search also returns partial matches. A generic mood playlist isn't
        # evidence for a conditioned query like "late night Don Toliver".
        sizes = {}
        for p in found:
            size = p.get("nb_tracks", 1)
            if not p.get("id") or not size or size < 0:
                continue
            title = f" {self._chart_phrase(p.get('title') or '')} "
            if all(f" {phrase} " in title for phrase in phrases):
                sizes[p["id"]] = min(size, 300)
        counts: Counter[str] = Counter()
        tracks: dict[str, Track] = {}
        for pid in sorted(sizes, key=sizes.__getitem__, reverse=True)[:playlists]:
            rows = self._get(f"/playlist/{pid}/tracks", limit=100).get("data", [])
            seen = set()
            for r in rows:
                if not (r.get("title_short") or r.get("title")) or not (r.get("artist") or {}).get("name"):
                    continue
                t = _track(r)
                seen.add(t.key)
                tracks.setdefault(t.key, t)
            counts.update(seen)
        # Rank by how many playlists agree, then by Deezer popularity.
        ranked = sorted(tracks.values(), key=lambda t: (-counts[t.key], -t.listeners))
        return ranked[:limit]

    def track_tags(self, artist: str, track: str, limit: int = 12) -> list[str]:
        return []  # Deezer has no per-track tags; mood tags come from playlist membership.

    # ---- display helpers (web UI) ----------------------------------------
    def search(self, query: str, limit: int = 20, *,
               kind: Literal["all", "tracks", "artists"] = "all") -> tuple[list[Track], list[dict]]:
        def rows(endpoint):
            if kind not in ("all", endpoint + "s"):
                return []
            # Separate stripes so the two halves of a single search never block each other.
            stripe = hash((_full_name(query), limit)) % 16 + (16 if endpoint == "artist" else 0)
            with self._search_locks[stripe]:
                data = self._get(f"/search/{endpoint}", interactive=True, q=query, limit=limit)
            return data.get("data", [])[:limit]

        tracks = {}
        for row in rows("track"):
            track = _track(row)
            tracks.setdefault(track.key, track)
        artists = {}
        for row in rows("artist"):
            name = row["name"]
            image = row.get("picture_big") or row.get("picture_medium")
            artists.setdefault(name.casefold(), {"name": name, "image_url": image})
        return list(tracks.values()), list(artists.values())

    def artist_info(self, name: str) -> dict | None:
        """Raw Deezer artist row (id, name, picture_*, nb_fan) for a name, or None."""
        return self._artist(name)

    def find_track(self, name: str, artist: str) -> Track | None:
        """Look up a (name, artist) pair on Deezer to get cover art and a preview."""
        rows = self._get("/search/track", q=f'artist:"{artist}" track:"{name}"', limit=5).get("data", [])
        want_a, want_t = _full_name(artist), norm(name)
        exact = [r for r in rows if _full_name(r["artist"]["name"]) == want_a]
        matches = exact or [r for r in rows if _latin_fold(_full_name(r["artist"]["name"]))
                            == _latin_fold(want_a)]
        for r in matches:
            if norm(r.get("title_short") or r["title"]) == want_t:
                return _track(r)
        return _track(matches[0]) if matches else None

    def preview_url(self, track_id: int) -> str | None:
        """Fresh 30s preview URL. Deezer signs these with a short expiry, so never cache."""
        resp = self._http.get(f"/track/{int(track_id)}")
        resp.raise_for_status()
        data = resp.json()
        return data.get("preview") or None if isinstance(data, dict) else None


def _track(r: dict) -> DeezerTrack:
    album = r.get("album") or {}
    return DeezerTrack(name=r.get("title_short") or r["title"], artist=r["artist"]["name"],
                       listeners=int(r.get("rank", 0)),
                       image_url=album.get("cover_big") or album.get("cover_medium"),
                       preview_url=r.get("preview") or None, deezer_id=r.get("id"),
                       explicit=r.get("explicit_lyrics"), seconds=r.get("duration"),
                       credits=tuple(c["name"] for c in r.get("contributors") or ()),
                       full_title=r.get("title") or "")
