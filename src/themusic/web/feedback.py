"""Explicit local preferences only. Playlist edits never write to this store."""

import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, Response
from pydantic import BaseModel, ConfigDict, Field

from ..models import Track


class FeedbackIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    name: str = Field(min_length=1, max_length=1000)
    artist: str = Field(min_length=1, max_length=1000)
    less: bool = Field(strict=True)


class Feedback:
    def __init__(self, home: Path):
        self.path = home / "preferences.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS play_less (
                    owner TEXT NOT NULL, key TEXT NOT NULL, name TEXT NOT NULL, artist TEXT NOT NULL,
                    PRIMARY KEY(owner, key)
                )
            """)

    def keys(self, owner: str) -> frozenset[str]:
        with closing(sqlite3.connect(self.path)) as db:
            return frozenset(k for k, in db.execute("SELECT key FROM play_less WHERE owner=?", (owner,)))

    def choices(self, owner: str, change: FeedbackIn | None = None) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            if change:
                key = Track(change.name, change.artist).feedback_key
                if change.less:
                    db.execute("INSERT OR IGNORE INTO play_less (owner,key,name,artist) VALUES (?,?,?,?)",
                               (owner, key, change.name, change.artist))
                else:
                    db.execute("DELETE FROM play_less WHERE owner=? AND key=?", (owner, key))
            return [dict(row) for row in db.execute(
                "SELECT key,name,artist FROM play_less WHERE owner=? ORDER BY rowid DESC", (owner,))]


def register_feedback(app: FastAPI, feedback: Feedback, owner: Callable[[], str]) -> None:
    @app.get("/api/feedback")
    def review(response: Response) -> list[dict]:
        response.headers["Cache-Control"] = "private, no-store"
        return feedback.choices(owner())

    @app.post("/api/feedback")
    def change(body: FeedbackIn, response: Response) -> list[dict]:
        response.headers["Cache-Control"] = "private, no-store"
        return feedback.choices(owner(), body)
