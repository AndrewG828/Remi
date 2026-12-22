"""Turn raw listening data into a taste profile.

A taste profile is a weighted bag of artists and tracks. Weights combine
frequency (how often), recency (exponential decay), and source strength
(a saved track or an all-time top track says more than one random play).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from .models import Track, norm
from .sync import SyncState, index_plays, index_saves, record_full

HALF_LIFE_DAYS = 30.0
MIN_MS_PLAYED = 30_000  # Spotify's own threshold for counting a stream


def recency_weight(played_at: datetime, now: datetime, half_life_days: float = HALF_LIFE_DAYS) -> float:
    age_days = max((now - played_at).total_seconds() / 86400, 0.0)
    return 0.5 ** (age_days / half_life_days)


@dataclass
class TasteProfile:
    artist_weights: dict[str, float] = field(default_factory=dict)  # display name -> weight
    track_weights: dict[str, float] = field(default_factory=dict)  # Track.key -> weight
    tracks: dict[str, Track] = field(default_factory=dict)  # Track.key -> Track
    spotify_derived: bool = False
    spotify_owner: str | None = None
    sync_state: SyncState | None = None

    def add(self, track: Track, weight: float) -> None:
        self.track_weights[track.key] = self.track_weights.get(track.key, 0.0) + weight
        self.tracks.setdefault(track.key, track)
        self.artist_weights[track.artist] = self.artist_weights.get(track.artist, 0.0) + weight

    def add_artist(self, artist: str, weight: float) -> None:
        self.artist_weights[artist] = self.artist_weights.get(artist, 0.0) + weight

    def add_play(self, track: Track, played_at: str, now: datetime) -> None:
        self.add(track, 0.5 * recency_weight(datetime.fromisoformat(played_at), now))

    def add_saved(self, track: Track) -> None:
        self.add(track, 0.3)

    def normalized_artists(self) -> dict[str, float]:
        """Artist weights scaled to [0, 1], keyed by normalized name."""
        if not self.artist_weights:
            return {}
        merged: dict[str, float] = defaultdict(float)
        for a, w in self.artist_weights.items():
            merged[norm(a)] += w
        top = max(merged.values())
        return {a: w / top for a, w in merged.items()}

    def top_artists(self, n: int = 20) -> list[str]:
        return [a for a, _ in sorted(self.artist_weights.items(), key=lambda kv: -kv[1])[:n]]

    def knows(self, track: Track) -> bool:
        return track.key in self.track_weights

    # ---- persistence -----------------------------------------------------
    def to_json(self) -> dict:
        return {
            "artist_weights": self.artist_weights,
            "track_weights": self.track_weights,
            "tracks": {k: [t.name, t.artist, t.spotify_uri, t.image_url] for k, t in self.tracks.items()},
            "spotify_owner": self.spotify_owner,
            "sync_state": self.sync_state.to_json() if self.sync_state is not None else None,
        }

    @classmethod
    def from_json(cls, data: dict) -> TasteProfile:
        # Legacy synced files also came from Spotify.
        p = cls(artist_weights=data["artist_weights"], track_weights=data["track_weights"],
                spotify_derived=True, spotify_owner=data.get("spotify_owner"))
        if data.get("sync_state") is not None:
            p.sync_state = SyncState.from_json(data["sync_state"])
        p.tracks = {k: Track(name=v[0], artist=v[1], spotify_uri=v[2],
                             image_url=v[3] if len(v) > 3 else None) for k, v in data["tracks"].items()}
        return p

    def save(self, path: Path) -> None:
        # Readers see either complete profile while a background sync finishes.
        payload = json.dumps(self.to_json())
        with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
            tmp.write(payload)
        Path(tmp.name).replace(path)

    @classmethod
    def load(cls, path: Path) -> TasteProfile:
        if not path.exists():
            raise RuntimeError("No listening history yet. Run `themusic sync` first.")
        return cls.from_json(json.loads(path.read_text()))


# Rank-decayed weights for Spotify's top lists: #1 counts most, #50 still counts.
TOP_RANGE_WEIGHT = {"short_term": 1.0, "medium_term": 0.8, "long_term": 0.5}


def _rank_weight(rank: int) -> float:
    return 1.0 / math.log2(rank + 2)


def build_from_spotify(
    top_tracks: dict[str, list[Track]],
    top_artists: dict[str, list[str]],
    recent: list[tuple[Track, str]],
    saved: list[Track],
    now: datetime | None = None,
) -> TasteProfile:
    now = now or datetime.now(UTC)
    p = TasteProfile(spotify_derived=True)
    for rng, tracks in top_tracks.items():
        for i, t in enumerate(tracks):
            p.add(t, 3.0 * TOP_RANGE_WEIGHT.get(rng, 0.5) * _rank_weight(i))
    for rng, artists in top_artists.items():
        for i, a in enumerate(artists):
            p.add_artist(a, 3.0 * TOP_RANGE_WEIGHT.get(rng, 0.5) * _rank_weight(i))
    for (played_at, _), t in index_plays(recent).items():
        p.add_play(t, played_at, now)
    for t in index_saves(saved).values():
        p.add_saved(t)
    record_full(p, recent, saved)
    return p


def merge_streaming_export(profile: TasteProfile, files: list[Path], now: datetime | None = None) -> int:
    """Add plays from a Spotify 'Extended streaming history' export (Streaming_History_Audio_*.json).

    Request it at spotify.com/account/privacy. It's your full lifetime history,
    far richer than the 50-play recently-played endpoint.
    """
    now = now or datetime.now(UTC)
    profile.spotify_derived = True
    count = 0
    for f in files:
        for row in json.loads(Path(f).read_text()):
            name = row.get("master_metadata_track_name")
            artist = row.get("master_metadata_album_artist_name")
            if not name or not artist or row.get("ms_played", 0) < MIN_MS_PLAYED:
                continue
            ts = datetime.fromisoformat(row["ts"].replace("Z", "+00:00"))
            w = 0.2 * recency_weight(ts, now, half_life_days=180)
            if row.get("skipped"):
                w *= 0.3
            profile.add(Track(name=name, artist=artist, spotify_uri=row.get("spotify_track_uri")), w)
            count += 1
    return count
