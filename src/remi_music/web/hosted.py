"""Shared mode for hosts that run several short-lived copies of the server over one Postgres database.

The database holds a hash of each session cookie, and what the session protects is encrypted with a
key made from the cookie itself. A copy of the database alone can't open anyone's Spotify account.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import hashlib
import json
import secrets
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace
from typing import Any

from cryptography.fernet import Fernet
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder

from ..cache import SharedCache
from ..config import Settings
from ..history import TasteProfile
from ..spotify.usage import SpotifyUsage
from ..storage import Postgres
from .app import create_app
from .jobs import Job, JobManager
from .multiuser import FLOW_TTL, SESSION_TTL, Account, MemoryTokens, Registry, Session, create_shared_app
from .services import SharedEncoder, default_services

SCHEMA = """
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY, expires DOUBLE PRECISION NOT NULL, tag TEXT NOT NULL,
        profile TEXT NOT NULL, token TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS flows (
        id TEXT PRIMARY KEY, expires DOUBLE PRECISION NOT NULL, state TEXT NOT NULL, verifier TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS histories (
        owner TEXT PRIMARY KEY, version DOUBLE PRECISION NOT NULL, profile TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL, created DOUBLE PRECISION NOT NULL,
        active INTEGER NOT NULL, data TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS jobs_by_owner ON jobs(owner, created);
"""
JOB_LIMIT = 330
JOB_KEEP = 86400
MOST_ACCOUNTS = 64

_running: contextvars.ContextVar[list[Future]] = contextvars.ContextVar("running")


class Sealed:
    """What a secret cookie names in the database, and the only key that opens it."""

    def __init__(self, cookie: str):
        self.id = hashlib.sha256(b"id:" + cookie.encode()).hexdigest()
        self._box = Fernet(base64.urlsafe_b64encode(hashlib.sha256(b"key:" + cookie.encode()).digest()))

    def close(self, value: Any) -> str:
        return self._box.encrypt(json.dumps(value).encode()).decode()

    def open(self, value: str) -> Any:
        return json.loads(self._box.decrypt(value))


class SessionTokens(MemoryTokens):
    """One browser's Spotify token. Another server may have renewed it, so an old copy is read again."""

    def __init__(self, database: Postgres, sealed: Sealed):
        super().__init__()
        self._database = database
        self._sealed = sealed

    def load(self) -> dict | None:
        with self.lock:
            if self.token and self.token["expires_at"] - 60 < time.time():
                with self._database.read() as db:
                    row = db.execute("SELECT token FROM sessions WHERE id = ?", (self._sealed.id,)).fetchone()
                self.token = self._sealed.open(row["token"]) if row else None
            return self.token

    def save(self, token: dict | None) -> None:
        with self.lock:
            self.token = token
            if token:
                with self._database.read() as db:
                    db.execute("UPDATE sessions SET token = ? WHERE id = ?",
                               (self._sealed.close(token), self._sealed.id))


class History:
    def __init__(self, database: Postgres, owner: str):
        self._database = database
        self._owner = owner
        self._copy: tuple[float | None, str] = (None, "")

    def version(self) -> float | None:
        with self._database.read() as db:
            row = db.execute("SELECT version FROM histories WHERE owner = ?", (self._owner,)).fetchone()
        return row["version"] if row else None

    def load(self) -> TasteProfile:
        version = self.version()
        if version is None:
            raise RuntimeError("No listening history yet. Sync Spotify first.")
        known, text = self._copy
        if known != version:
            with self._database.read() as db:
                known, text = db.execute("SELECT version, profile FROM histories WHERE owner = ?",
                                         (self._owner,)).fetchone()
            self._copy = known, text
        return TasteProfile.from_json(json.loads(text))

    def save(self, profile: TasteProfile) -> None:
        with self._database.read() as db:
            db.execute("INSERT INTO histories (owner, version, profile) VALUES (?, ?, ?) "
                       "ON CONFLICT(owner) DO UPDATE SET version = excluded.version, "
                       "profile = excluded.profile",
                       (self._owner, time.time(), json.dumps(profile.to_json())))


@dataclass
class StoredJob(Job):
    write: Callable[[Job], None] = lambda job: None
    written: float = 0.0

    def update(self, progress: float | None = None, message: str | None = None) -> None:
        super().update(progress, message)
        if time.monotonic() - self.written > 0.5:
            self.written = time.monotonic()
            self.write(self)


class StoredJobs(JobManager):
    """Jobs any server can report on. The one that took the request does the work."""

    def __init__(self, database: Postgres, owner: str):
        super().__init__()
        self._database = database
        self._owner = owner

    def submit(self, kind: str, fn: Callable[[Job], Any]) -> Job:
        job = StoredJob(id=uuid.uuid4().hex[:12], kind=kind, write=self._write)
        with self._database.write(f"jobs:{self._owner}") as db:
            db.execute("DELETE FROM jobs WHERE owner = ? AND created < ?",
                       (self._owner, job.created - JOB_KEEP))
            if kind == "sync":
                other = db.execute("SELECT data FROM jobs WHERE owner = ? AND kind = ? AND active = 1 "
                                   "AND created > ?", (self._owner, kind, job.created - JOB_LIMIT)).fetchone()
                if other:
                    return Job(**json.loads(other["data"]))
            db.execute("INSERT INTO jobs (id, owner, kind, created, active, data) VALUES (?, ?, ?, ?, 1, ?)",
                       (job.id, self._owner, kind, job.created, json.dumps(job.to_json())))
        future = self._pool_for(kind).submit(self._run, job, fn)
        _running.get([]).append(future)
        return job

    def _write(self, job: Job) -> None:
        active = int(job.status in ("queued", "running"))
        with self._database.read() as db:
            db.execute("UPDATE jobs SET data = ?, active = ? WHERE id = ? AND active = 1",
                       (json.dumps(jsonable_encoder(job.to_json())), active, job.id))

    def _run(self, job: Job, fn: Callable[[Job], Any]) -> None:
        super()._run(job, fn)
        self._write(job)

    def get(self, job_id: str) -> Job | None:
        with self._database.read() as db:
            row = db.execute("SELECT data, active, created FROM jobs WHERE id = ? AND owner = ?",
                             (job_id, self._owner)).fetchone()
        if not row:
            return None
        job = Job(**json.loads(row["data"]))
        if row["active"] and row["created"] < time.time() - JOB_LIMIT:
            job.status, job.error = "error", "This took too long and stopped. Try again."
        return job


class FinishJobs:
    """Hold a request open after its response until the jobs it started are done.

    A serverless host may stop the process as soon as no request is open.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        started: list[Future] = []
        _running.set(started)
        await self.app(scope, receive, send)
        if started:
            await asyncio.wait([asyncio.wrap_future(f) for f in started])


class HostedRegistry(Registry):
    def __init__(self, settings: Settings, database: Postgres):
        self.settings = settings
        self.database = database
        database.prepare(SCHEMA)
        self.usage = SpotifyUsage(database=database)
        self.spotify_cache = SharedCache(database)
        self.encoder = SharedEncoder(settings.embedding_model)
        self.accounts: OrderedDict[str, Account] = OrderedDict()
        self.lock = threading.RLock()

    def guest(self, key: str) -> tuple[str, str]:
        raise HTTPException(403, "Guest mode is only available locally.")

    def start_flow(self, old: str, state: str, verifier: str) -> str:
        key = secrets.token_urlsafe(32)
        sealed, now = Sealed(key), time.time()
        with self.database.write("flows") as db:
            db.execute("DELETE FROM flows WHERE expires < ? OR id = ?", (now, Sealed(old).id))
            db.execute("INSERT INTO flows (id, expires, state, verifier) VALUES (?, ?, ?, ?)",
                       (sealed.id, now + FLOW_TTL, state, sealed.close(verifier)))
        return key

    def take_flow(self, key: str, state: str) -> str | None:
        sealed = Sealed(key)
        with self.database.read() as db:
            row = db.execute("DELETE FROM flows WHERE id = ? AND state = ? AND expires > ? "
                             "RETURNING verifier", (sealed.id, state, time.time())).fetchone()
        return sealed.open(row["verifier"]) if row else None

    def sign_in(self, profile: dict, token: dict) -> str:
        uid = profile["id"]
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError("Missing Spotify identity")
        sid = secrets.token_urlsafe(32)
        sealed, now = Sealed(sid), time.time()
        with self.database.write("sessions") as db:
            db.execute("DELETE FROM sessions WHERE expires < ?", (now,))
            db.execute("INSERT INTO sessions (id, expires, tag, profile, token) VALUES (?, ?, ?, ?, ?)",
                       (sealed.id, now + SESSION_TTL, secrets.token_urlsafe(16),
                        sealed.close(profile), sealed.close(token)))
        return sid

    def current(self, sid: str) -> Session | None:
        if not sid:
            return None
        sealed = Sealed(sid)
        with self.database.read() as db:
            row = db.execute("SELECT * FROM sessions WHERE id = ? AND expires > ?",
                             (sealed.id, time.time())).fetchone()
        with self.lock:
            if not row:
                self._forget(sealed.id)
                return None
            if sealed.id not in self.accounts:
                self.accounts[sealed.id] = self._account(sealed, sealed.open(row["profile"]))
                self.accounts[sealed.id].tokens.token = sealed.open(row["token"])
            self.accounts.move_to_end(sealed.id)
            if len(self.accounts) > MOST_ACCOUNTS:
                self.accounts.popitem(last=False)
            return Session(self.accounts[sealed.id], row["tag"], row["expires"])

    def remove(self, sid: str) -> None:
        sealed = Sealed(sid)
        with self.database.read() as db:
            db.execute("DELETE FROM sessions WHERE id = ?", (sealed.id,))
        with self.lock:
            self._forget(sealed.id)

    def _forget(self, session_id: str) -> None:
        old = self.accounts.pop(session_id, None)
        if old:
            old.tokens.save(None)

    def _account(self, sealed: Sealed, profile: dict) -> Account:
        owner = f"spotify:{profile['id']}"
        home = self.settings.home / "accounts" / hashlib.sha256(profile["id"].encode()).hexdigest()
        home.mkdir(mode=0o700, parents=True, exist_ok=True)
        tokens = SessionTokens(self.database, sealed)
        services = default_services(replace(self.settings, home=home), usage=self.usage, token_store=tokens,
                                    encoder=self.encoder, spotify_cache=self.spotify_cache)
        history = History(self.database, owner)
        services.database = self.database
        services.load_taste, services.save_taste = history.load, history.save
        services.history_mtime = history.version
        services._me = profile
        jobs = StoredJobs(self.database, owner)
        return Account(create_app(services, jobs, static_dir=None, shared=True), tokens)


def create_hosted_app(settings: Settings, origin: str, database: Postgres) -> FastAPI:
    app = create_shared_app(settings, origin, HostedRegistry(settings, database))
    app.add_middleware(FinishJobs)
    return app
