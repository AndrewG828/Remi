"""Add new Spotify signals without replacing the last complete taste profile.

Quick Sync is additive: only Full Sync reconciles unsaves and refreshes top
rankings. Spotify exposes just the latest 50 plays, not an exhaustive log.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from .models import Track

if TYPE_CHECKING:
    from .history import TasteProfile
    from .spotify.client import SpotifyClient


def _id(track: Track) -> str:
    return track.spotify_uri or track.key


def index_plays(recent: Iterable[tuple[Track, str]]) -> dict[tuple[str, str], Track]:
    """Distinguish repeat listens from overlapping responses, including UTC aliases."""
    plays = {}
    for track, stamp in recent:
        ts = datetime.fromisoformat(stamp).astimezone(UTC).isoformat(timespec="microseconds")
        plays[ts, _id(track)] = track
    return plays


def index_saves(saved: Iterable[Track]) -> dict[str, Track]:
    return {_id(track): track for track in saved}


@dataclass
class SyncState:
    plays: set[tuple[str, str]] = field(default_factory=set)
    saved_ids: set[str] = field(default_factory=set)
    # Pre-checkpoint history can't distinguish saves from other sources. Never
    # treat these uncertain keys as pagination markers, only as a dedup guard.
    legacy_keys: set[str] = field(default_factory=set)

    def to_json(self) -> dict:
        return {"plays": sorted(self.plays), "saved_ids": sorted(self.saved_ids),
                "legacy_keys": sorted(self.legacy_keys)}

    @classmethod
    def from_json(cls, data: dict) -> SyncState:
        return cls({(ts, tid) for ts, tid in data["plays"]}, set(data["saved_ids"]),
                   set(data.get("legacy_keys", [])))


def record_full(profile: TasteProfile, recent: list[tuple[Track, str]], saved: list[Track]) -> None:
    """Seed the checkpoint without adding any weight to the completed profile."""
    profile.sync_state = SyncState(set(index_plays(recent)), set(index_saves(saved)))


def quick_sync(
    sp: SpotifyClient,
    existing: TasteProfile,
    progress: Callable[[float, str], None],
) -> TasteProfile:
    """Return a new snapshot. Leave readers on the old one, even on failure.

    With legacy files, take one page of saves and the latest plays as a
    baseline. Only credit tracks absent from the old aggregate during that
    first pass; a later play of a familiar song has its own event identity.
    """
    previous = existing.sync_state
    state = previous or SyncState(legacy_keys=set(existing.tracks))
    progress(0.1, "Reading recent plays")
    plays = index_plays(sp.recently_played())
    progress(0.4, "Checking new saved tracks")
    saves = {}
    for page in sp.saved_pages():
        saves.update(index_saves(page))
        # Process the whole page: a previously saved song may have been
        # re-liked ahead of new songs. Duplicates in this run aren't markers.
        if previous is None or (page and _id(page[-1]) in state.saved_ids):
            break
        progress(0.6, f"Checking saved tracks · {len(saves):,} read")

    progress(0.9, "Updating your taste")
    profile = replace(existing, spotify_derived=True, tracks=existing.tracks.copy(),
                      track_weights=existing.track_weights.copy(),
                      artist_weights=existing.artist_weights.copy())
    now = datetime.now(UTC)
    # Retain a bounded rolling window even across empty or stale responses.
    # Anything older than a full window cannot be a new recent play.
    cutoff = min(state.plays) if len(state.plays) >= 50 else None
    for event, track in plays.items():
        if event in state.plays or (cutoff and event < cutoff):
            continue
        if previous is None and existing.knows(track):
            continue
        profile.add_play(track, event[0], now)
    for tid, track in saves.items():
        if tid not in state.saved_ids and track.key not in state.legacy_keys:
            profile.add_saved(track)
    profile.sync_state = SyncState(
        set(sorted(state.plays | plays.keys())[-50:]),
        state.saved_ids | saves.keys(),
        state.legacy_keys - {t.key for t in saves.values()} if state.legacy_keys else set(),
    )
    return profile
