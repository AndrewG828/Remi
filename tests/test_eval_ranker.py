from copy import deepcopy
from unittest.mock import Mock

import pytest

from remi_music.embed import HashingEmbedder
from remi_music.models import Candidate, Intent, Track
from remi_music.recommender import CandidatePool, Recommender
from remi_music.web.eval_ranker import compare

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
    rec, _ = _fixture(monkeypatch, _pick("First", "A", 1), _pick("Second", "A", 0.9),
                      _pick("Third", "B", 0.8))
    normal, alternate = compare(rec, Intent(length=2), (), None, pinned=(), less_keys=frozenset())
    assert [c.track.artist for c in normal] == ["A", "A"]
    assert [c.track.artist for c in alternate] == ["A", "B"]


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
