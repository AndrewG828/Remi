"""Where saved data lives: one SQLite file on a computer, or one Postgres database when hosted."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Protocol


class Storage(Protocol):
    def prepare(self, schema: str) -> None: ...
    def read(self): ...
    def write(self, lock: str): ...
    def version(self, table: str, owner: str) -> Any: ...


class SqliteFile:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path

    def prepare(self, schema: str) -> None:
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(schema.replace("{rowid}", ""))

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            yield db

    @contextmanager
    def write(self, lock: str) -> Iterator[sqlite3.Connection]:
        with self.read() as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE")
            yield db

    def version(self, table: str, owner: str) -> int:
        return self.path.stat().st_mtime_ns


class _Row(tuple):
    names: list[str]

    def keys(self) -> list[str]:
        return self.names

    def __getitem__(self, key):
        return super().__getitem__(self.names.index(key) if isinstance(key, str) else key)


def _rows(cursor):
    names = [c.name for c in cursor.description or ()]

    def build(values):
        row = _Row(values)
        row.names = names
        return row

    return build


class _Session:
    def __init__(self, connection):
        self._connection = connection

    def execute(self, sql: str, params: tuple = ()):
        return self._connection.execute(sql.replace("?", "%s"), params or None)


class Postgres:
    """Several copies of the server can share this. Named locks hold across all of them."""

    def __init__(self, url: str):
        from psycopg_pool import ConnectionPool

        self._pool = ConnectionPool(
            url, min_size=0, max_size=8, open=True, check=ConnectionPool.check_connection,
            kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": _rows},
        )
        self._prepared: set[str] = set()
        self._lock = threading.Lock()

    def close(self) -> None:
        self._pool.close()

    def prepare(self, schema: str) -> None:
        with self._lock:
            if schema not in self._prepared:
                with self.write("schema") as db:
                    db.execute(schema.replace("{rowid}", "rowid BIGINT GENERATED ALWAYS AS IDENTITY,"))
                self._prepared.add(schema)

    @contextmanager
    def read(self) -> Iterator[_Session]:
        with self._pool.connection() as connection:
            yield _Session(connection)

    @contextmanager
    def write(self, lock: str) -> Iterator[_Session]:
        with self._pool.connection() as connection, connection.transaction():
            db = _Session(connection)
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(?, 0))", (lock,))
            yield db

    @contextmanager
    def hold(self, lock: str) -> Iterator[_Session]:
        """Keep a lock across a slow outside request, and commit even if that request fails."""
        with self._pool.connection() as connection:
            db = _Session(connection)
            db.execute("BEGIN")
            db.execute("SET LOCAL lock_timeout = '65s'")
            db.execute("SET LOCAL idle_in_transaction_session_timeout = '90s'")
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(?, 0))", (lock,))
            try:
                yield db
            finally:
                db.execute("COMMIT")

    def version(self, table: str, owner: str) -> str | None:
        with self.read() as db:
            return db.execute(f"SELECT md5(string_agg(xmin::text || ctid::text, ',' ORDER BY ctid)) "
                              f"FROM {table} WHERE owner = ?", (owner,)).fetchone()[0]


def storage(home: Path | Postgres, name: str) -> SqliteFile | Postgres:
    return SqliteFile(home / f"{name}.sqlite3") if isinstance(home, Path) else home
