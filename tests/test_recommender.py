from remi_music.embed import HashingEmbedder
from remi_music.history import TasteProfile
from remi_music.models import Intent, Track, norm
from remi_music.recommender import Recommender

from .fakes import fake_catalog


def _rec(taste=None):
    return Recommender(fake_catalog(), HashingEmbedder(), taste)


def test_prompt_playlist_stays_in_the_neighborhood():
    intent = Intent(seed_artists=["Don Toliver", "Drake"], moods=["late night"], length=10)
    out = _rec().playlist(intent)
    artists = {norm(c.track.artist) for c in out}
    assert len(out) == 10
    assert artists <= {"don toliver", "drake", "travis scott", "gunna", "lil uzi vert",
                       "partynextdoor", "the weeknd", "future"}
    assert "taylor swift" not in artists


def test_late_night_tracks_rank_above_party_tracks():
    intent = Intent(seed_artists=["Drake"], moods=["late night"], length=10)
    out = _rec().playlist(intent)
    scores = {c.track.name: c.score for c in out}
    assert scores["Marvins Room"] > scores.get("Hotline Bling", -1)


def test_artist_cap_and_no_back_to_back_repeats():
    intent = Intent(seed_artists=["Drake"], moods=["rnb"], length=10)
    out = _rec().playlist(intent)
    counts = {}
    for c in out:
        counts[norm(c.track.artist)] = counts.get(norm(c.track.artist), 0) + 1
    assert max(counts.values()) <= 3
    for a, b in zip(out, out[1:], strict=False):
        assert not (norm(a.track.artist) == norm(b.track.artist) and len(counts) > 2)


def test_exclude_artists():
    intent = Intent(seed_artists=["Drake"], exclude_artists=["The Weeknd"], length=8)
    assert all(norm(c.track.artist) != "the weeknd" for c in _rec().playlist(intent))


def test_for_you_keeps_prompt_weights_intact_during_scoring(monkeypatch):
    taste = TasteProfile()
    taste.add(Track("Passionfruit", "Drake"), 1.0)
    rec = _rec(taste)
    weights = rec.cfg.weights
    expected = weights.vibe, weights.tag_hit
    score = rec._score

    def observe(*args, **kwargs):
        assert (weights.vibe, weights.tag_hit) == expected
        return score(*args, **kwargs)

    monkeypatch.setattr(rec, "_score", observe)
    assert rec.recommend(6)


def test_recommend_prefers_new_songs_near_taste():
    taste = TasteProfile()
    for t in ["Passionfruit", "Marvins Room", "God's Plan", "Hotline Bling"]:
        taste.add(Track(t, "Drake"), 1.0)
    out = _rec(taste).recommend(6)
    assert out
    known = [c for c in out if taste.knows(c.track)]
    assert len(known) < len(out)
    top = out[0] if out[0].score >= max(c.score for c in out) else max(out, key=lambda c: c.score)
    assert norm(top.track.artist) in {"drake", "partynextdoor", "the weeknd", "future"}


def test_mood_only_prompt_uses_tag_charts():
    intent = Intent(moods=["late night"], length=5)
    out = _rec().playlist(intent)
    assert out
    assert any("tag:late night" in c.sources for c in out)
