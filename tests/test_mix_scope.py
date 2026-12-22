from unittest.mock import Mock

from remi_music.embed import HashingEmbedder
from remi_music.history import TasteProfile
from remi_music.models import Intent, Track
from remi_music.web.engine import Ranking

from .fakes import fake_catalog


def test_web_mix_skips_artist_fanout_on_unreachable_mood_results(tmp_path):
    catalog = fake_catalog()
    catalog.artist_tags = Mock(wraps=catalog.artist_tags)
    catalog.tag_top_tracks = Mock(return_value=[
        Track("Mood", f"Unrelated {n}") for n in range(40)
    ] + [Track("Deep cut", "Drake")])
    intent = Intent(seed_artists=["Drake"], moods=["late night"], discovery=1, length=10)
    rec = Ranking(tmp_path)
    picks = rec.playlist(catalog, HashingEmbedder(), TasteProfile(), intent, pool_key="guest")
    assert "Deep cut" in {c.track.name for c in picks}
    assert {c.args[0] for c in catalog.artist_tags.call_args_list} == {
        "Drake", "Future", "PARTYNEXTDOOR", "The Weeknd",
    }

    # Non-seeded mood mixes still need the chart artists.
    mood = Intent(moods=["late night"], discovery=1, length=10)
    picks = rec.playlist(catalog, HashingEmbedder(), TasteProfile(), mood, pool_key="guest")
    assert any(c.track.artist.startswith("Unrelated") for c in picks)


def test_song_evidence_can_reach_outside_artist_neighborhood(tmp_path):
    catalog = fake_catalog()
    catalog.reference_neighbors = Mock(return_value=[Track("Shared vibe", "Other")])
    intent = Intent(seed_artists=["Drake"], reference_tracks=[Track("Original", "Drake")],
                    discovery=1, length=10)
    picks = Ranking(tmp_path).playlist(catalog, HashingEmbedder(), TasteProfile(), intent, pool_key="guest")
    assert "Shared vibe" in {c.track.name for c in picks}
