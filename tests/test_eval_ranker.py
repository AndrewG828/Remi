from copy import deepcopy
from unittest.mock import Mock

import pytest

from remi_music.embed import HashingEmbedder
from remi_music.models import Candidate, Intent, Track
from remi_music.recommender import CandidatePool, Recommender
from remi_music.web.eval_ranker import compare, current

from .fakes import fake_catalog


def _pick(name, artist, score, *, match=0.0, tags=(), seed=0.0, pop=0.0):
    return Candidate(Track(name, artist, tags=list(tags)), score=score, reference_match=match,
                     features={"known": 0.0, "seed": seed, "pop": pop})


def _fixture(monkeypatch, *candidates):
    rec = Recommender(fake_catalog(), HashingEmbedder())
    pool = CandidatePool(list(candidates), {}, {})
    monkeypatch.setattr(rec, "prepare", Mock(return_value=pool))
    return rec, pool


def test_one_pool_normal_baseline_and_song_first_challenger(monkeypatch):
    monkeypatch.setenv("REMI_RANKER", "classic")
    intent = Intent(length=2, discovery=1, reference_tracks=[Track("Original", "Seed")],
                    seed_artists=["Seed"], moods=["late night"])
    rec, pool = _fixture(
        monkeypatch,
        _pick("Original", "Seed", 5, seed=1),
        _pick("Hit", "Seed", 1.9, seed=1, pop=1),
        _pick("Single", "Seed", 1.8, seed=1, pop=1),
        _pick("Neighbor", "Other", 1.4, match=0.9),
        _pick("Quiet", "Third", 1.2, seed=0.4, tags=["Late Night"]),
    )
    snapshot = deepcopy((pool, intent, rec.cfg))
    expected = rec.select(pool, intent, mix=True)
    baseline, alternate = compare(rec, intent, (), None, pinned=(), less_keys=frozenset())
    rec.prepare.assert_called_once_with(intent)
    assert baseline == expected
    assert [c.track.name for c in baseline] == ["Hit", "Single"]
    assert [c.track.name for c in alternate] == ["Neighbor", "Quiet"]
    alternate[0].track.tags.append("display edit")
    assert (pool, intent, rec.cfg) == snapshot


def test_soft_artist_penalty_breaks_close_calls(monkeypatch):
    monkeypatch.setenv("REMI_RANKER", "classic")
    rec, _ = _fixture(monkeypatch, _pick("First", "A", 1), _pick("Second", "A", 0.9),
                      _pick("Third", "B", 0.8))
    normal, alternate = compare(rec, Intent(length=2), (), None, pinned=(), less_keys=frozenset())
    assert [c.track.artist for c in normal] == ["A", "A"]
    assert [c.track.artist for c in alternate] == ["A", "B"]


def test_fitted_genre_evidence_repeat_cost_and_shared_pool(monkeypatch):
    monkeypatch.setenv("REMI_RANKER", "fitted")
    rec, pool = _fixture(monkeypatch, _pick("Only mood", "A", 1.1, tags=["chill"]),
                         _pick("Genre", "B", 0.3, pop=1), _pick("Repeat", "B", 0.2),
                         _pick("Neighbor", "C", 0.1))
    for c in pool.candidates[1:]:
        c.sources.add("tag:house")
    initial = deepcopy(pool)
    intent = Intent(length=2, genres=["house"], moods=["chill"], discovery=1)
    first, other = compare(rec, intent, (), None, pinned=(), less_keys=frozenset())
    assert [c.track.name for c in first] == ["Genre", "Neighbor"]
    assert first[0].score == pytest.approx(1.8)
    assert other[0].track.name == "Only mood"
    assert pool == initial
    # Pinned and downranked tracks shouldn't consume the free first slot.
    for args in (dict(pinned=(first[0].track,), less_keys=frozenset()),
                 dict(pinned=(), less_keys=frozenset({first[0].track.feedback_key}))):
        picks, _ = compare(rec, intent, (), None, **args)
        assert picks[0].track.name == "Repeat"
    assert pool == initial


def test_balanced_respects_holiday_context_and_reserved_tracks(monkeypatch):
    monkeypatch.delenv("REMI_RANKER", raising=False)  # Exercise the application default.
    rec, pool = _fixture(monkeypatch, _pick("Christmas Lights", "A", 1.4),
                         _pick("Ordinary", "A", 1.1), _pick("Other", "B", 1))
    original = deepcopy(pool)
    for request, expected in [("winter drive", [1.4 - 0.55918 - 0.09, 1.1, 1]),
                              ("holiday drive", [1.4, 1.01, 1])]:
        rows = current(pool, Intent(raw_prompt=request), rec, (), frozenset()).candidates
        assert [c.score for c in rows] == pytest.approx(expected)
    pin = pool.candidates[0].track
    assert current(pool, Intent(), rec, (pin,), frozenset()) is pool
    less = frozenset([pin.feedback_key])
    rows = current(pool, Intent(raw_prompt="Christmas"), rec, (), less).candidates
    assert rows[1].score == 1.1
    assert pool == original


def test_balanced_adds_genre_and_seed_evidence_without_replacing_fitted(monkeypatch):
    monkeypatch.setenv("REMI_RANKER", "balanced")
    rec, pool = _fixture(monkeypatch, _pick("A", "Seed", 1, seed=1, pop=1))
    track = pool.candidates[0]
    track.artist_genres = ("country",)
    track.sources.add("tag:country")
    track.features["vibe"] = 0.5
    intent = Intent(moods=["happy"], genres=["country"])
    base = 1 + 0.11741 + 0.31237 - 0.5251 * 0.5 + 0.00496
    ranked = current(pool, intent, rec, (), frozenset())
    assert ranked.candidates[0].score == pytest.approx(base + 1.5)
    intent.seed_artists = ["Seed"]
    ranked = current(pool, intent, rec, (), frozenset())
    assert ranked.candidates[0].score == pytest.approx(base + 0.2035 + 0.06441)
    assert track.score == 1


@pytest.mark.parametrize("mode", ["fitted", "balanced"])
def test_fitted_does_not_override_learned_model(monkeypatch, mode):
    monkeypatch.setenv("REMI_RANKER", mode)
    rec, pool = _fixture(monkeypatch, _pick("Hit", "A", 1, pop=1))
    rec.item_model = Mock()
    first, _ = compare(rec, Intent(length=1, genres=["house"], moods=["chill"]), (), None,
                       pinned=(), less_keys=frozenset())
    assert first == pool.candidates


@pytest.mark.parametrize("intent", [
    Intent(genres=["house"]), Intent(moods=["chill"]),
    Intent(genres=["house"], moods=["chill"], seed_artists=["A"]),
    Intent(genres=["house"], moods=["chill"], reference_tracks=[Track("Seed", "A")]),
])
def test_no_global_rollout(intent, monkeypatch):
    monkeypatch.setenv("REMI_RANKER", "fitted")
    rec, pool = _fixture(monkeypatch, _pick("Hit", "A", 1, pop=1, seed=1))
    first, _ = compare(rec, intent, (), None, pinned=(), less_keys=frozenset())
    assert first == pool.candidates


@pytest.mark.parametrize(("discovery", "expected"), [
    (0, {"Known", "Less"}), (0.5, {"Known", "New"}), (1, {"New"}),
])
def test_both_arms_honor_library_feedback_pins_and_exclusions(monkeypatch, discovery, expected):
    pin = Track("Pinned", "A")
    less = Track("Less", "B")
    rec, _ = _fixture(monkeypatch, _pick(pin.name, pin.artist, 10), _pick(less.name, less.artist, 8),
                      _pick("Blocked", "Excluded", 9), _pick("New", "C", 1))
    intent = Intent(length=2, discovery=discovery, exclude_artists=["excluded"])
    hits = (Track("Known", "D"),)
    arms = compare(rec, intent, hits, lambda t: t.name in {"Known", "Less"},
                   pinned=(pin,), less_keys=frozenset({less.feedback_key}))
    for arm in arms:
        assert len(arm) == len(expected)
        assert {c.track.name for c in arm} == expected


def test_no_partial_comparison_when_library_changes(monkeypatch):
    rec, _ = _fixture(monkeypatch, _pick("Only", "A", 1))
    assert compare(rec, Intent(length=1, discovery=0), (), Mock(side_effect=[True, False]),
                   pinned=(), less_keys=frozenset()) == ([], [])
