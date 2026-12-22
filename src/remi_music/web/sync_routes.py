"""Manual and automatic Spotify history sync routes."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from ..history import TasteProfile, build_from_spotify
from ..spotify import SpotifyClient
from ..spotify.usage import SpotifyUsage
from ..sync import quick_sync
from .jobs import Job, JobManager
from .library import Library, same_profile
from .services import Services


def _next_midnight(timestamp: float) -> float:
    """One local calendar day per installation, including 23/25-hour days."""
    tomorrow = datetime.fromtimestamp(timestamp).date() + timedelta(days=1)
    return datetime.combine(tomorrow, datetime.min.time()).timestamp()


class SyncIn(BaseModel):
    mode: Literal["quick", "full"] = "quick"


def _full_sync(sp: SpotifyClient, job: Job) -> TasteProfile:
    def stage(start: float, span: float, label: str):
        job.update(start, label)

        def report(count, total):
            progress = start + span * min(1, count / total) if total else start
            suffix = f"{count:,} of {total:,}" if total else f"{count:,}"
            job.update(progress, f"{label} · {suffix}")

        if isinstance(sp, SpotifyClient):
            sp.on_page = report

    ranges = ["short_term", "medium_term", "long_term"]
    top_tracks, top_artists = {}, {}
    for n, r in enumerate(ranges):
        stage(0.02 + 0.16 * n, 0.12, f"Reading top tracks ({r.replace('_', ' ')})")
        top_tracks[r] = sp.top_tracks(r)
        stage(0.14 + 0.16 * n, 0.04, f"Reading top artists ({r.replace('_', ' ')})")
        top_artists[r] = sp.top_artists(r)
    job.update(0.5, "Reading recent plays")
    recent = sp.recently_played()
    stage(0.53, 0.43, "Reading saved tracks")
    saved = sp.saved_tracks()
    job.update(0.97, "Updating your taste")
    return build_from_spotify(top_tracks, top_artists, recent, saved)


def register_sync_routes(
    app: FastAPI,
    services: Services,
    jobs: JobManager,
    usage: SpotifyUsage,
    playlist_owner: Callable[[], str],
    library: Callable[[], Library | None],
    invalidate_caches: Callable[[], None],
) -> None:
    auto_lock = threading.Lock()
    next_attempt: dict[str, float] = {}

    @app.post("/api/sync/auto")
    def auto_sync() -> dict:
        # Tabs share this gate. Check local state before even looking up the account.
        with auto_lock:
            now = time.time()
            tomorrow = _next_midnight(now)
            wait = tomorrow - now
            synced = services.history_mtime()
            if not synced or not services.logged_in():
                return {"wait": wait}
            due = max(_next_midnight(synced), usage.summary()["retry_at"] or 0, usage.auto_resume_at())
            if due > now:
                return {"wait": due - now}
            account = services.cached_account()
            if not account:
                return {"wait": wait}
            owner = f"spotify:{account}"
            if next_attempt.get(owner, 0) > now:
                return {"wait": next_attempt[owner] - now}
            profile = services.taste()
            if not profile.tracks or not same_profile(profile, owner, library()):
                return {"wait": wait}
            # Also bound failed attempts, without blocking an explicit manual sync.
            next_attempt[owner] = tomorrow
            return {"wait": wait, **submit_sync(owner, "quick", automatic=True)}

    @app.post("/api/sync")
    def sync(body: SyncIn | None = None) -> dict:
        return submit_sync(playlist_owner(), body.mode if body else "quick")

    def submit_sync(owner: str, requested: str, automatic: bool = False) -> dict:
        def run(job: Job) -> dict:
            sp = services.spotify()
            if automatic and isinstance(sp, SpotifyClient):
                sp.automatic = True
            previous = services.taste()
            mode = requested
            if not previous.tracks or not same_profile(previous, owner, library()):
                if automatic:
                    raise RuntimeError("Profile changed. Run a manual sync for this account.")
                mode = "full"
            if mode == "quick":
                profile = quick_sync(sp, previous, job.update)
            else:
                profile = _full_sync(sp, job)
            if playlist_owner() != owner:
                raise RuntimeError("Account changed during sync. Sync again for the new account.")
            profile.spotify_owner = owner
            services.save_taste(profile)
            invalidate_caches()
            return {"mode": mode, "tracks": len(profile.tracks), "artists": len(profile.artist_weights),
                    "top_artists": profile.top_artists(10)}

        return {"job_id": jobs.submit("sync", run).id}
