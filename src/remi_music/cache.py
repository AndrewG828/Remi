"""Tiny SQLite-backed JSON cache so repeated API lookups are free."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class Cache:
    def __init__(self, path: Path | str = ":memory:", ttl_seconds: int = 7 * 24 * 3600):
        self.ttl = ttl_seconds
        # Catalog workers share one connection; fence SQLite, not network or JSON work.
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL, ts REAL NOT NULL)"
        )

    def get(self, key: str, ttl: float | None = None) -> Any | None:
        """The stored value, unless it's older than `ttl` seconds (the cache's own limit by default)."""
        with self._lock:
            row = self._db.execute("SELECT v, ts FROM kv WHERE k = ?", (key,)).fetchone()
        if row is None:
            return None
        value, ts = row
        if time.time() - ts > (self.ttl if ttl is None else ttl):
            return None
        return json.loads(value)

    def set(self, key: str, value: Any) -> None:
        payload = json.dumps(value)
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO kv (k, v, ts) VALUES (?, ?, ?)",
                (key, payload, time.time()),
            )
