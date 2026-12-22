"""Spotify player and linked playlist jobs for the local editor."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..spotify import SpotifyClient
from ..spotify.usage import SpotifyRateLimit
from .jobs import Job, JobManager
from .library import exact_key
from .playlists import PlaylistStore
from .services import Services


class SaveTrack(BaseModel):
    name: str
    artist: str
    spotify_uri: str | None = None


class PlayIn(BaseModel):
    tracks: list[SaveTrack] = Field(min_length=1, max_length=100)


class UpdateIn(PlayIn):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=300)
    expected_snapshot: str | None = Field(default=None, min_length=1)


def _unmatched(tracks: list[SaveTrack], local: dict) -> dict[tuple[str, str], tuple[str, str]]:
    """Songs only a Spotify search can place, once each."""
    return {exact_key(t.name, t.artist): (t.name, t.artist) for t in tracks
            if not (t.spotify_uri or local.get(exact_key(t.name, t.artist)))}


def _resolve(sp: SpotifyClient, job: Job, tracks: list[SaveTrack], local: dict) -> tuple[
    list[tuple[str, str]], list[str]
]:
    matches, missing = [], []
    wanted = _unmatched(tracks, local)
    answers, resolved = sp.find_tracks(list(wanted.values())), {}
    for i, track in enumerate(tracks):
        job.update(0.85 * i / len(tracks), f"Matching {track.name} on Spotify")
        label = f"{track.name} - {track.artist}"
        key = exact_key(track.name, track.artist)
        uri = track.spotify_uri or local.get(key)
        if not uri:
            if key not in resolved:
                try:
                    resolved[key] = next(answers)
                except SpotifyRateLimit as e:
                    raise RuntimeError(f"{e} {i} of {len(tracks)} songs are matched, "
                                       "and the next try picks up from there.") from e
            uri = resolved[key]
        if uri and re.fullmatch(r"spotify:track:[A-Za-z0-9]+", uri):
            matches.append((uri, label))
        else:
            missing.append(label)
    if not matches:
        raise RuntimeError("Couldn't match any of these songs on Spotify.")
    return matches, missing


def match_tracks(sp: SpotifyClient, job: Job, tracks: list[SaveTrack],
                 local: dict) -> tuple[list[str], list[str]]:
    matches, missing = _resolve(sp, job, tracks, local)
    return [uri for uri, _ in matches], missing


def _difference(left: list[tuple[str, str]], right: list[tuple[str, str]]) -> list[str]:
    """Preserve both order and duplicate counts in the overwrite preview."""
    remaining = Counter(uri for uri, _ in right)
    labels = []
    for uri, label in left:
        if remaining[uri]:
            remaining[uri] -= 1
        else:
            labels.append(label)
    return labels


def _preview(sp: SpotifyClient, pid: str, snapshot: str, matches: list[tuple[str, str]]) -> dict:
    remote = []
    for item in sp.playlist_items(pid):
        name = item.get("name") or "Unavailable item"
        artists = ", ".join(a["name"] for a in item.get("artists") or [] if a.get("name"))
        remote.append((item.get("uri") or "", f"{name} - {artists}" if artists else name))
    if sp.playlist_details(pid)["snapshot_id"] != snapshot:
        raise RuntimeError("Spotify changed while preparing the preview. Try updating again.")
    return {"conflict": True, "snapshot": snapshot, "added": _difference(matches, remote),
            "removed": _difference(remote, matches)}


def register_spotify_actions(app: FastAPI, services: Services, jobs: JobManager,
                             playlists: PlaylistStore, playlist_owner: Callable[[], str],
                             local_matches: Callable[[str], dict]) -> None:
    @app.post("/api/spotify-plan")
    def plan(body: PlayIn) -> dict:
        """What matching these songs would cost, worked out from what is already known."""
        wanted = _unmatched(body.tracks, local_matches(playlist_owner()))
        searches = services.spotify().searches_needed(list(wanted.values())) if wanted else 0
        return {"songs": len(body.tracks), "searches": searches}

    @app.post("/api/play")
    def play(body: PlayIn) -> dict:
        owner = playlist_owner()

        def run(job: Job) -> dict:
            if owner == "guest" or (services.auth and not services.auth.has_playback_scope()):
                raise RuntimeError("Reconnect Spotify to grant playback permission, then try again.")
            sp = services.spotify()
            uris, missing = match_tracks(sp, job, body.tracks, local_matches(owner))
            if playlist_owner() != owner:
                raise RuntimeError("Spotify account changed. Reload before playing.")
            job.update(0.95, "Starting playback on Spotify")
            sp.start_playback(uris)
            return {"played": len(uris), "missing": missing}

        return {"job_id": jobs.submit("play", run).id}

    @app.post("/api/spotify-update")
    def update(body: UpdateIn) -> dict:
        owner = playlist_owner()
        link = playlists.get_link(owner, body.id)
        if owner == "guest" or not link:
            raise HTTPException(404, "No linked Spotify playlist. Save a new copy first.")

        def run(job: Job) -> dict:
            sp = services.spotify()
            matches, missing = _resolve(sp, job, body.tracks, local_matches(owner))
            pid = link["spotify_id"]
            job.update(0.9, "Checking for changes on Spotify")
            if playlist_owner() != owner or playlists.get_link(owner, body.id) != link:
                raise RuntimeError("Spotify account or playlist link changed. Reload before updating.")

            # Spotify accepts a snapshot precondition for reorder, not replacement.
            # Read after all slow matching, including on every confirmed retry.
            details = sp.playlist_details(pid)
            current = details["snapshot_id"]
            if current != (body.expected_snapshot or link["snapshot"]) or (
                missing and not body.expected_snapshot
            ):
                return {**_preview(sp, pid, current, matches), "missing": missing}

            job.update(0.95, "Updating the Spotify playlist")
            snapshot = sp.replace_items(pid, [uri for uri, _ in matches])
            playlists.set_link(owner, body.id, pid, link["url"], snapshot)
            if details.get("name") != body.name or (details.get("description") or "") != body.description:
                try:
                    sp.update_details(pid, body.name, body.description)
                except Exception as e:
                    raise RuntimeError(f"Tracks updated, but Spotify playlist details failed: {e}") from e
            return {"url": link["url"], "id": pid, "saved": len(matches),
                    "missing": missing, "snapshot": snapshot}

        return {"job_id": jobs.submit("spotify-update", run).id}
