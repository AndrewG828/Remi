"""App-wide Spotify Web API cooldown and anonymous daily request counters."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from datetime import UTC, datetime
from math import ceil, isfinite
from pathlib import Path

_ROUTES = {
    "/me", "/me/tracks", "/me/top/tracks", "/me/top/artists", "/me/player/recently-played",
    "/me/player/play", "/me/playlists", "/search",
}


def _endpoint(method: str, path: str) -> str:
    # Allow-list static routes rather than trying to redact arbitrary input.
    path = path.partition("?")[0]
    if path not in _ROUTES:
        match path.split("/"):
            case ["", "playlists", _]:
                path = "/playlists/{id}"
            case ["", "playlists", _, "items"]:
                path = "/playlists/{id}/items"
            case _:
                path = "/other"
    verb = method if method in {"GET", "POST", "PUT", "DELETE"} else "OTHER"
    return f"{verb} {path}"


def _day() -> str:
    return datetime.fromtimestamp(time.time(), UTC).date().isoformat()


class SpotifyRateLimit(RuntimeError):
    def __init__(self, retry_at: float, reason: str):
        self.retry_at = retry_at
        self.reason = reason
        message = {
            "quota": "Spotify API quota exceeded",
            "rate": "Spotify rate limit reached",
            "unknown": "Spotify requests paused",
        }[reason]
        super().__init__(f"{message}. Try again in {max(0, ceil(retry_at - time.time()))} seconds.")


class SpotifyUsage:
    """Share a dedicated database path across workers, web and CLI. None is in-memory."""

    def __init__(self, path: Path | None = None):
        self._path = path
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path or ":memory:", timeout=65, isolation_level=None,
                                   check_same_thread=False)
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS requests (
                day TEXT NOT NULL, endpoint TEXT NOT NULL, count INTEGER NOT NULL,
                PRIMARY KEY (day, endpoint)
            );
            CREATE TABLE IF NOT EXISTS cooldown (
                id INTEGER PRIMARY KEY CHECK(id = 1), retry_at REAL NOT NULL, reason TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS auto_pause (
                id INTEGER PRIMARY KEY CHECK(id = 1), until_ts REAL NOT NULL
            );
        """)

    def pause_auto(self, seconds: float = 900) -> None:
        """Keep background work off an unhealthy API without locking out manual recovery."""
        with self._lock:
            self._db.execute(
                "INSERT INTO auto_pause VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET "
                "until_ts = max(until_ts, excluded.until_ts)", (time.time() + seconds,),
            )

    def auto_resume_at(self) -> float:
        with self._lock:
            row = self._db.execute("SELECT until_ts FROM auto_pause").fetchone()
            return row[0] if row else 0

    @contextmanager
    def attempt(self, *, automatic: bool = False) -> Iterator[None]:
        """Admit one request at a time, including across processes sharing the file.

        Hold SQLite's writer reservation through the response, not a shared cooldown.
        The next caller sees any 429 before it can even ask for a token.
        """
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                row = self._db.execute("SELECT retry_at, reason FROM cooldown").fetchone()
                if row and row[0] > time.time():
                    raise SpotifyRateLimit(*row)
                if automatic and self.auto_resume_at() > time.time():
                    raise RuntimeError("Automatic sync paused after a Spotify request failed.")
                yield
            finally:
                # Even unsuccessful HTTP attempts count, including transport errors.
                self._db.commit()

    def record(self, method: str, path: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO requests VALUES (?, ?, 1) "
                "ON CONFLICT(day, endpoint) DO UPDATE SET count = count + 1",
                (_day(), _endpoint(method, path)),
            )

    def block_until(self, timestamp: float, reason: str) -> None:
        if not isfinite(timestamp) or reason not in {"quota", "rate", "unknown"}:
            raise ValueError("Invalid Spotify cooldown")
        with self._lock:
            self._db.execute(
                "INSERT INTO cooldown VALUES (1, ?, ?) ON CONFLICT(id) DO UPDATE SET "
                "retry_at = excluded.retry_at, reason = excluded.reason "
                "WHERE excluded.retry_at > cooldown.retry_at",
                (timestamp, reason),
            )

    def summary(self) -> dict:
        # A separate reader keeps status polling responsive during a slow Web API call.
        reader = closing(sqlite3.connect(self._path)) if self._path else nullcontext(self._db)
        day = _day()
        with reader as db:
            rows = db.execute(
                "SELECT endpoint, count FROM requests WHERE day = ? ORDER BY count DESC, endpoint",
                (day,),
            ).fetchall()
            block = db.execute("SELECT retry_at, reason FROM cooldown WHERE retry_at > ?",
                               (time.time(),)).fetchone()
        return {
            "day": day,
            "total": sum(count for _, count in rows),
            "endpoints": [{"endpoint": endpoint, "count": count} for endpoint, count in rows],
            "retry_at": block[0] if block else None,
            "reason": block[1] if block else None,
        }
