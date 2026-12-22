import json
from datetime import UTC, datetime, timedelta

from remi_music.history import (
    TasteProfile,
    build_from_spotify,
    merge_streaming_export,
    recency_weight,
)
from remi_music.models import Track, norm

NOW = datetime(2026, 12, 21, tzinfo=UTC)


def test_recency_half_life():
    assert recency_weight(NOW, NOW) == 1.0
    assert abs(recency_weight(NOW - timedelta(days=30), NOW) - 0.5) < 1e-9


def test_build_profile_ranks_top_artist_first():
    top = {"short_term": [Track("Marvins Room", "Drake"), Track("No Idea", "Don Toliver")]}
    recent = [(Track("Passionfruit", "Drake"), "2026-12-20T03:00:00Z")]
    p = build_from_spotify(top, {"short_term": ["Drake"]}, recent, [Track("Starboy", "The Weeknd")], NOW)
    assert p.top_artists(1) == ["Drake"]
    assert p.knows(Track("Marvin's Room", "Drake"))  # normalization ignores punctuation
    assert p.normalized_artists()[norm("Drake")] == 1.0


def test_streaming_export_skips_short_plays(tmp_path):
    rows = [
        {"ts": "2026-12-01T00:00:00Z", "ms_played": 200_000, "master_metadata_track_name": "Wicked Games",
         "master_metadata_album_artist_name": "The Weeknd", "spotify_track_uri": "spotify:track:1"},
        {"ts": "2026-12-01T00:00:00Z", "ms_played": 5_000, "master_metadata_track_name": "Skip Me",
         "master_metadata_album_artist_name": "Nobody"},
        {"ts": "2026-12-01T00:00:00Z", "ms_played": 100_000, "master_metadata_track_name": None},
    ]
    f = tmp_path / "Streaming_History_Audio_2026.json"
    f.write_text(json.dumps(rows))
    p = TasteProfile()
    assert merge_streaming_export(p, [f], NOW) == 1
    assert "Nobody" not in p.artist_weights


def test_profile_roundtrip(tmp_path):
    p = TasteProfile()
    p.add(Track("Starboy", "The Weeknd", "spotify:track:x"), 1.0)
    p.save(tmp_path / "h.json")
    q = TasteProfile.load(tmp_path / "h.json")
    assert q.tracks[p.tracks.popitem()[0]].spotify_uri == "spotify:track:x"
