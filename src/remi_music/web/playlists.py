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
            db.execute("""
                CREATE TABLE IF NOT EXISTS spotify_links (
                    playlist_id TEXT PRIMARY KEY REFERENCES playlists(id) ON DELETE CASCADE,
                    spotify_id TEXT NOT NULL, url TEXT NOT NULL, snapshot TEXT NOT NULL
                )
            """)

    def get_link(self, owner: str, playlist_id: str) -> dict | None:
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("""
                SELECT spotify_id, url, spotify_links.snapshot FROM spotify_links
                JOIN playlists ON playlist_id = id WHERE owner = ? AND id = ?
            """, (owner, playlist_id)).fetchone()
            return dict(row) if row else None

    def set_link(self, owner: str, playlist_id: str, spotify_id: str, url: str, snapshot: str):
        with closing(sqlite3.connect(self.path)) as db, db:
            result = db.execute("""
                INSERT OR REPLACE INTO spotify_links
                SELECT id, ?, ?, ? FROM playlists WHERE owner = ? AND id = ?
            """, (spotify_id, url, snapshot, owner, playlist_id))
            if not result.rowcount:
                raise ValueError("This playlist is no longer available.")
            db.execute("UPDATE playlists SET saved = 1 WHERE owner = ? AND id = ?", (owner, playlist_id))

    def enrich(self, owner: str, playlist_id: str, updates: dict[str, dict]):
        """Patch just display fields, never undo a concurrent edit or change recency."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT snapshot FROM playlists WHERE owner = ? AND id = ?",
                             (owner, playlist_id)).fetchone()
            if not row:
                return
            data = json.loads(row[0])
            for track in data["tracks"]:
                extra = updates.get(track["key"], {})
                for k in ("image_url", "deezer_id", "has_preview"):
                    if not track.get(k) and extra.get(k):
                        track[k] = extra[k]
            db.execute("UPDATE playlists SET snapshot = ? WHERE owner = ? AND id = ?",
                       (json.dumps(data), owner, playlist_id))

    def list_for(self, owner: str, playlist_id: str | None = None) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""
                SELECT id, saved, updated, p.snapshot, spotify_id, url FROM playlists p
                LEFT JOIN spotify_links ON playlist_id = id
                WHERE owner = ? AND (? IS NULL OR id = ?) ORDER BY updated DESC, p.rowid DESC
            """, (owner, playlist_id, playlist_id))
            items = []
            for pid, saved, updated, data, sid, url in rows:
                row = json.loads(data)
                if not (playlist_id or saved or sid) and _legacy_auto_mix(row):
                    continue
                row.update(id=pid, saved=bool(saved), updated=updated)
                if sid:
                    row.update(spotify_id=sid, url=url)
                items.append(row)
            return items

    def write(self, owner: str, title: str, description: str, tracks: list[dict],
              saved: bool = False, playlist_id: str | None = None,
              discovery: float | None = None, *, starter_artists: list[str] | None = None,
              starter_tracks: list[dict] | None = None, has_direction: bool = False) -> dict | None:
        snapshot = {"title": title, "description": description, "tracks": tracks}
        if playlist_id and not saved:
            snapshot["moved_to_recent"] = True
        if discovery is not None:
            snapshot["discovery"] = discovery
        if starter_artists:
            snapshot["starter_artists"] = starter_artists
            if starter_tracks:
                snapshot["starter_tracks"] = starter_tracks
            if has_direction:
                snapshot["has_direction"] = True
        # Serialize edits and pruning together, even across multiple app instances.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE")
            updated = time.time()
            if playlist_id is None:
                playlist_id = uuid.uuid4().hex
                db.execute("""
                    INSERT INTO playlists (id, owner, saved, updated, snapshot) VALUES (?, ?, ?, ?, ?)
                    """, (playlist_id, owner, saved, updated, json.dumps(snapshot, allow_nan=False)))
            else:
                # Keep the original search context through saves, renames and edits.
                previous = db.execute("SELECT snapshot FROM playlists WHERE owner=? AND id=?",
                                      (owner, playlist_id)).fetchone()
                if not previous:
                    return None
                original = json.loads(previous[0])
                for key in ("starter_artists", "starter_tracks", "has_direction"):
                    if key in original:
                        snapshot[key] = original[key]
                result = db.execute("""
                    UPDATE playlists SET saved = ?, updated = ?, snapshot = ?
                    WHERE owner = ? AND id = ?
                """, (saved, updated, json.dumps(snapshot, allow_nan=False), owner, playlist_id))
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


def _legacy_auto_mix(row: dict) -> bool:
    """Hide old automatic suggestions without deleting them or hiding manual moves."""
    return (row["title"] == "For You" and not row.get("moved_to_recent")
            and row["description"] in {"Picked from your listening history by Remi",
                                       "Picked from your listening history by The Music"})
