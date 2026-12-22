from remi_music.embed import HashingEmbedder
from remi_music.history import TasteProfile
from remi_music.models import Track
from remi_music.web.engine import Ranking

from .fakes import FakeCatalog


class Charts(FakeCatalog):
    def artist_top_tracks(self, artist, limit=8):
        return [Track(f"Song {i}", artist, listeners=100 - i) for i in range(limit)]


def test_for_you_rotation_is_request_local(tmp_path):
    ranking = Ranking(tmp_path)
    taste = TasteProfile()
    for i in range(12):
        taste.add(Track("Song 7", f"Artist {i}"), 1)

    def mix(**options):
        rows = ranking.recommend(Charts(), HashingEmbedder(), taste, 20, **options)
        assert len({row.track.key for row in rows}) == len(rows) == 20
        return tuple(row.track.key for row in rows)

    first = mix()
    second = mix(current_keys=first)
    assert len(set(second) - set(first)) >= 16
    third = mix(current_keys=second, recent_keys=second + first)
    assert len(set(third) - set(first + second)) >= 16
    assert mix() == first


def test_for_you_small_pool_reuses_oldest_before_current_and_less(tmp_path):
    ranking = Ranking(tmp_path)
    taste = TasteProfile()
    taste.add(Track("Song 7", "Artist"), 1)
    tracks = Charts().artist_top_tracks("Artist")
    keys = tuple(t.key for t in tracks)
    less = frozenset({tracks[0].feedback_key})

    def mix(n):
        return {row.track.key for row in ranking.recommend(
            Charts(), HashingEmbedder(), taste, n, current_keys=keys[1:3],
            recent_keys=keys, less_keys=less,
        )}

    assert mix(0) == set()
    assert mix(2) == set(keys[5:7])  # Song 7 is already in the listening history.
    assert mix(7) == set(keys[1:])
    assert mix(20) == set(keys)
