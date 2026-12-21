"""Training data: playlists as co-occurrence "sentences".

`themusic collect` searches Deezer user playlists for your top artists and a
mood/genre lexicon, then stores each playlist's tracks as one JSON line in
THEMUSIC_HOME/data/playlists.jsonl. Collection is resumable: playlists already
in the file are skipped, so re-running only fetches what's new.

Playlist bodies are not written to the shared SQLite cache (the JSONL file *is*
the cache), which keeps the cache small even after thousands of playlists.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .deezer import Deezer
from .history import TasteProfile
from .intent import GENRE_LEXICON, MOOD_LEXICON
from .models import Track, norm

MIN_TRACKS = 8  # tiny playlists carry little co-occurrence signal
MAX_TRACKS = 200


@dataclass
class Playlist:
    id: str
    title: str
    query: str
    tracks: list[Track] = field(default_factory=list)

    @property
    def keys(self) -> list[str]:
        return [t.key for t in self.tracks]

    def to_json(self) -> dict:
        return {"id": self.id, "title": self.title, "query": self.query,
                "tracks": [[t.name, t.artist, t.listeners] for t in self.tracks]}

    @classmethod
    def from_json(cls, d: dict) -> Playlist:
        return cls(id=str(d["id"]), title=d.get("title", ""), query=d.get("query", ""),
                   tracks=[Track(name=n, artist=a, listeners=int(r or 0)) for n, a, r in d["tracks"]])


def read_playlists(path: Path) -> list[Playlist]:
    if not path.exists():
        return []
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(Playlist.from_json(json.loads(line)))
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue  # a half-written last line from an interrupted run
    return out


def history_sequences(taste: TasteProfile, chunk: int = 50,
                      exclude: set[str] | None = None) -> list[Playlist]:
    """Your own listening as pseudo-playlists.

    The synced profile keeps tracks in insertion order (short-term top tracks,
    medium, long, recent plays, saved), so consecutive chunks are coherent
    "what I listened to in that period" sequences.
    """
    if taste.spotify_derived:
        raise ValueError("Spotify history is not a training corpus.")
    exclude = exclude or set()
    tracks = [t for k, t in taste.tracks.items() if k not in exclude]
    return [Playlist(id=f"user:{i // chunk}", title="my listening", query="user",
                     tracks=tracks[i:i + chunk]) for i in range(0, len(tracks), chunk)]


def seed_queries(taste: TasteProfile, n_artists: int = 40) -> list[str]:
    """Search phrases: your top artists, every mood/genre, and mood x top-artist combos."""
    artists = taste.top_artists(n_artists)
    moods = list(dict.fromkeys(MOOD_LEXICON.values()))
    genres = list(dict.fromkeys(GENRE_LEXICON.values()))
    queries = list(artists)
    queries += moods + genres
    queries += [f"{m} vibes" for m in ("late night", "chill", "sad", "driving", "night")]
    queries += ["late night drive", "night drive", "2am", "rnb late night", "melodic rap", "sad rap",
                "alt rnb", "bedroom pop", "indie rnb", "underground rap", "house music", "tech house"]
    queries += [f"{m} {a}" for a in artists[:10] for m in ("late night", "chill", "vibes")]
    return list(dict.fromkeys(q.strip() for q in queries if q.strip()))


class PlaylistCollector:
    def __init__(self, deezer: Deezer, out_path: Path, per_query: int = 50, workers: int = 8,
                 log: Callable[[str], None] | None = None):
        self.dz = deezer
        self.path = out_path
        self.per_query = per_query
        self.log = log or (lambda _msg: None)
        self.workers = workers
        self._interval = 0.12
        self._last = 0.0
        self._lock = threading.Lock()

    def _fetch(self, path: str, **params: Any) -> dict:
        """Rate-limited GET that bypasses the SQLite cache (for bulky playlist bodies).

        Thread-safe: Deezer answers in ~1s, so we keep several requests in flight
        while a shared limiter holds us under the 50 req / 5 s quota.
        """
        for attempt in range(5):
            with self._lock:
                wait = self._interval - (time.time() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.time()
            try:
                resp = self.dz._http.get(path, params=params)
                resp.raise_for_status()
            except Exception:  # network hiccup: back off and retry
                time.sleep(1.0 * (attempt + 1))
                continue
            data = resp.json()
            err = data.get("error") if isinstance(data, dict) else None
            if not err:
                return data
            if err.get("code") == 4:  # quota
                time.sleep(1.0 * (attempt + 1))
                continue
            return {}
        return {}

    def search(self, query: str) -> list[dict]:
        found: list[dict] = []
        index = 0
        while len(found) < self.per_query:
            page = self.dz._get("/search/playlist", q=query, limit=min(50, self.per_query), index=index)
            rows = page.get("data", [])
            if not rows:
                break
            found += rows
            index += len(rows)
            if not page.get("next"):
                break
        return [p for p in found[: self.per_query]
                if MIN_TRACKS <= int(p.get("nb_tracks", 0) or 0) <= 2000]

    def tracks(self, playlist_id: str) -> list[Track]:
        rows = self._fetch(f"/playlist/{playlist_id}/tracks", limit=MAX_TRACKS).get("data", [])
        out, seen = [], set()
        for r in rows:
            try:
                t = Track(name=r.get("title_short") or r["title"], artist=r["artist"]["name"],
                          listeners=int(r.get("rank", 0) or 0))
            except (KeyError, TypeError):
                continue
            if t.key not in seen and norm(t.name):
                seen.add(t.key)
                out.append(t)
        return out

    def run(self, queries: Iterable[str], max_playlists: int = 3000,
            progress: Callable[[int, int, str], None] | None = None) -> int:
        """Fetch up to `max_playlists` playlists in total (existing ones count). Returns # new."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        have = {p.id for p in read_playlists(self.path)}
        seen_bad: set[str] = set()
        new = 0
        queries = list(queries)
        with self.path.open("a") as f, ThreadPoolExecutor(self.workers) as pool:
            for qi, q in enumerate(queries):
                if len(have) >= max_playlists:
                    break
                skip = have | seen_bad
                todo = [p for p in self.search(q) if str(p["id"]) not in skip]
                todo = todo[: max_playlists - len(have)]
                for p, tracks in zip(todo, pool.map(lambda p: self.tracks(str(p["id"])), todo), strict=True):
                    pid = str(p["id"])
                    if len(tracks) < MIN_TRACKS or pid in have:
                        seen_bad.add(pid)
                        continue
                    pl = Playlist(id=pid, title=p.get("title", ""), query=q, tracks=tracks)
                    f.write(json.dumps(pl.to_json()) + "\n")
                    have.add(pid)
                    new += 1
                    if progress:
                        progress(len(have), max_playlists, f"[{qi + 1}/{len(queries)}] {q}")
                f.flush()
        return new


def iter_keys(playlists: Iterable[Playlist]) -> Iterator[list[str]]:
    for p in playlists:
        yield p.keys
