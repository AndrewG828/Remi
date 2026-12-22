"""Private blind comparisons. The assignment never travels with the unvoted tracks."""

import json
import secrets
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Annotated, Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field

from .eval_ranker import ranker_mode

_RANKER = {"balanced": "balanced-v1", "fitted": "fitted-v1", "classic": "current-v2"}[ranker_mode()]
VERSION = f"{_RANKER}/song-mood-v1"
LABELS = {"baseline": "Current", "variant": "Song & mood", "tie": "Tie"}
Index = Annotated[int, Field(strict=True, ge=0, lt=10)]


class Replay(BaseModel, extra="forbid"):
    replay_id: str = Field(pattern="^[a-f0-9]{32}$")


class Vote(BaseModel, extra="forbid"):
    id: str = Field(pattern="^[a-f0-9]{32}$")
    winner: Literal["a", "b", "tie"]
    keep_a: list[Index] = Field(max_length=10)
    keep_b: list[Index] = Field(max_length=10)


class Evaluations:
    def __init__(self, home: Path):
        self.path = home / "evaluations.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS comparisons (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, created REAL NOT NULL,
                    version TEXT NOT NULL, engine TEXT NOT NULL, request TEXT NOT NULL,
                    snapshot TEXT NOT NULL, swapped INTEGER NOT NULL, size INTEGER NOT NULL,
                    winner TEXT, vote TEXT, baseline_kept INTEGER, variant_kept INTEGER
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS by_listener ON comparisons(owner, version, created)")

    def create(self, owner, request, engine, baseline, variant):
        if not baseline or len(baseline) != len(variant):
            raise ValueError("Not enough matches to compare. Try another song or a broader prompt.")
        swapped = secrets.randbelow(2)
        a, b = (variant, baseline) if swapped else (baseline, variant)
        same = [t["key"] for t in a] == [t["key"] for t in b]
        result = dict(id=uuid.uuid4().hex, prompt=request["prompt"], a=a, b=b, identical=same)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                INSERT INTO comparisons(id, owner, created, version, engine, request, snapshot, swapped, size)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (result["id"], owner, time.time(), VERSION, engine, json.dumps(request),
                  json.dumps(result), swapped, len(a)))
        return result

    @staticmethod
    def _find(db, owner, run_id):
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM comparisons WHERE owner=? AND id=?", (owner, run_id)).fetchone()
        if not row:
            raise HTTPException(404, "Comparison not found.")
        return row

    def replay(self, owner, run_id):
        with closing(sqlite3.connect(self.path)) as db:
            return json.loads(self._find(db, owner, run_id)["request"])

    @staticmethod
    def _summary(db, owner):
        db.row_factory = sqlite3.Row
        return dict(db.execute("""
            SELECT COUNT(*) AS total, COALESCE(SUM(winner='baseline'),0) AS baseline_wins,
                   COALESCE(SUM(winner='variant'),0) AS variant_wins,
                   COALESCE(SUM(winner='tie'),0) AS ties, COALESCE(SUM(baseline_kept),0) AS baseline_kept,
                   COALESCE(SUM(variant_kept),0) AS variant_kept, COALESCE(SUM(size),0) AS tracks_per_side
            FROM comparisons WHERE owner=? AND version=? AND winner IS NOT NULL
        """, (owner, VERSION)).fetchone())

    def history(self, owner):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("BEGIN")
            summary = self._summary(db, owner)
            rows = db.execute("""
                SELECT id, request, winner FROM comparisons WHERE owner=? AND version=?
                ORDER BY created DESC LIMIT 20
            """, (owner, VERSION))
            recent = [dict(id=r["id"], prompt=json.loads(r["request"])["prompt"],
                           winner=LABELS.get(r["winner"])) for r in rows]
            return dict(summary=summary, recent=recent)

    def vote(self, owner, vote: Vote):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = self._find(db, owner, vote.id)
            if row["vote"] and json.loads(row["vote"]) != vote.model_dump():
                raise HTTPException(409, "You already rated this comparison.")
            for indices in (vote.keep_a, vote.keep_b):
                if len(set(indices)) != len(indices) or any(i >= row["size"] for i in indices):
                    raise HTTPException(422, "Invalid song selection.")
            trial = json.loads(row["snapshot"])
            if trial["identical"] and vote.winner != "tie":
                raise HTTPException(422, "Identical mixes must be scored as a tie.")
            shared = {t["key"] for t in trial["a"]} & {t["key"] for t in trial["b"]}
            a_keys = {trial["a"][i]["key"] for i in vote.keep_a}
            b_keys = {trial["b"][i]["key"] for i in vote.keep_b}
            if shared & (a_keys ^ b_keys):
                raise HTTPException(422, "Shared songs must count for both mixes.")
            a, b = ("variant", "baseline") if row["swapped"] else ("baseline", "variant")
            winner = {"a": a, "b": b, "tie": "tie"}[vote.winner]
            counts = {a: len(vote.keep_a), b: len(vote.keep_b)}
            if not row["vote"]:
                db.execute("""
                    UPDATE comparisons SET winner=?, vote=?, baseline_kept=?, variant_kept=?
                    WHERE owner=? AND id=?
                """, (winner, vote.model_dump_json(), counts["baseline"], counts["variant"], owner, vote.id))
            return dict(a_label=LABELS[a], b_label=LABELS[b], winner=vote.winner,
                        keep_a=counts[a], keep_b=counts[b], summary=self._summary(db, owner))
