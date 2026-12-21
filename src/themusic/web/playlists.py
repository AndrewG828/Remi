"""Account-scoped local snapshots, independent of the Spotify library and cache."""

import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path


class PlaylistStore:
    def __init__(self, home: Path):
        home.mkdir(parents=True, exist_ok=True)
        self.path = home / "playlists.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS playlists (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, saved INTEGER NOT NULL,
                    updated REAL NOT NULL, snapshot TEXT NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS by_owner ON playlists(owner, saved, updated)")

    def list_for(self, owner: str, playlist_id: str | None = None) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""
                SELECT id, saved, updated, snapshot FROM playlists
                WHERE owner = ? AND (? IS NULL OR id = ?) ORDER BY updated DESC, rowid DESC
            """, (owner, playlist_id, playlist_id))
            return [dict(json.loads(data), id=pid, saved=bool(saved), updated=updated)
                    for pid, saved, updated, data in rows]

    def write(self, owner: str, title: str, description: str, tracks: list[dict],
              saved: bool = False, playlist_id: str | None = None) -> dict | None:
        snapshot = {"title": title, "description": description, "tracks": tracks}
        data = json.dumps(snapshot, allow_nan=False)
        # Serialize edits and pruning together, even across multiple app instances.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            updated = time.time()
            if playlist_id is None:
                playlist_id = uuid.uuid4().hex
                db.execute("""
                    INSERT INTO playlists (id, owner, saved, updated, snapshot) VALUES (?, ?, ?, ?, ?)
                """, (playlist_id, owner, saved, updated, data))
            else:
                result = db.execute("""
                    UPDATE playlists SET saved = ?, updated = ?, snapshot = ?
                    WHERE owner = ? AND id = ?
                """, (saved, updated, data, owner, playlist_id))
                if not result.rowcount:
                    return None
            if not saved:
                db.execute("""
                    DELETE FROM playlists WHERE id IN (
                        SELECT id FROM playlists WHERE owner = ? AND saved = 0
                        ORDER BY updated DESC, rowid DESC LIMIT -1 OFFSET 50
                    )
                """, (owner,))
        return dict(snapshot, id=playlist_id, saved=saved, updated=updated)
