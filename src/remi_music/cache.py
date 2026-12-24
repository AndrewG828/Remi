"""Tiny SQLite-backed JSON cache so repeated API lookups are free."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .storage import Postgres

_SELECT_MANY = "SELECT k, v, ts FROM kv WHERE k IN ({})"


def _marks(keys: list[str]) -> str:
    return ", ".join("?" * len(keys)) or "NULL"


class Cache:
    def __init__(self, path: Path | str = ":memory:", ttl_seconds: int = 7 * 24 * 3600):
        self.ttl = ttl_seconds
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL, ts REAL NOT NULL)"
        )

    def get(self, key: str, ttl: float | None = None) -> Any | None:
        """The stored value, unless it's older than `ttl` seconds (the cache's own limit by default)."""
        row = self._read(key)
        if row is None:
            return None
        value, ts = row
        if time.time() - ts > (self.ttl if ttl is None else ttl):
            return None
        return json.loads(value)

    def get_many(self, keys: list[str], ttl: float) -> dict[str, Any]:
        oldest = time.time() - ttl
        return {k: json.loads(v) for k, v, ts in self._read_many(keys) if ts >= oldest}

    def set(self, key: str, value: Any) -> None:
        self._write(key, json.dumps(value), time.time())

    def _read(self, key: str) -> Any:
        with self._lock:
            return self._db.execute("SELECT v, ts FROM kv WHERE k = ?", (key,)).fetchone()

    def _read_many(self, keys: list[str]) -> Any:
        with self._lock:
            return self._db.execute(_SELECT_MANY.format(_marks(keys)), tuple(keys)).fetchall()

    def _write(self, key: str, payload: str, now: float) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO kv (k, v, ts) VALUES (?, ?, ?)", (key, payload, now))


class SharedCache(Cache):
    """The same cache in the hosted database, for answers worth keeping between servers."""

    def __init__(self, database: Postgres, ttl_seconds: int = 7 * 24 * 3600):
        self.ttl = ttl_seconds
        self._database = database
        database.prepare("CREATE TABLE IF NOT EXISTS kv "
                         "(k TEXT PRIMARY KEY, v TEXT NOT NULL, ts DOUBLE PRECISION NOT NULL)")

    def _read(self, key: str) -> Any:
        with self._database.read() as db:
            return db.execute("SELECT v, ts FROM kv WHERE k = ?", (key,)).fetchone()

    def _read_many(self, keys: list[str]) -> Any:
        with self._database.read() as db:
            return db.execute(_SELECT_MANY.format(_marks(keys)), tuple(keys)).fetchall()

    def _write(self, key: str, payload: str, now: float) -> None:
        with self._database.read() as db:
            db.execute("INSERT INTO kv (k, v, ts) VALUES (?, ?, ?) ON CONFLICT(k) DO UPDATE SET "
                       "v = excluded.v, ts = excluded.ts", (key, payload, now))
