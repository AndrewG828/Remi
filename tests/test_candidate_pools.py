"""Create slider and refresh behavior, with offline catalog and embedding call counts."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from remi_music.embed import HashingEmbedder
from remi_music.history import TasteProfile
from remi_music.models import Intent, Track
from remi_music.web import engine

from .fakes import fake_catalog


@pytest.fixture
def ranking(tmp_path):
    return engine.Ranking(tmp_path)


def test_identical_requests_cache_only_inside_their_app(tmp_path):
    a, b = engine.Ranking(tmp_path / "a"), engine.Ranking(tmp_path / "b")
    cat, emb = Mock(wraps=fake_catalog()), HashingEmbedder()
    taste, intent = TasteProfile(), Intent(seed_artists=["Drake"], length=3)

    def retrieved(ranking):
        cat.reset_mock()
        ranking.playlist(cat, emb, taste, intent, pool_key="guest")
        return bool(cat.method_calls)

    assert retrieved(a) and retrieved(b)
    a.clear_pools()
    assert not retrieved(b) and retrieved(a)


def test_slider_and_refresh_do_not_retrieve_or_embed_again(ranking):
    cat, emb = Mock(wraps=fake_catalog()), Mock(wraps=HashingEmbedder())
    taste = TasteProfile(spotify_derived=True)
    for title in ["Passionfruit", "Hotline Bling", "Marvins Room"]:
        taste.add(Track(title, "Drake"), 1)
    intent = Intent(seed_artists=["Drake"], length=4, discovery=.5)
    first = ranking.playlist(cat, emb, taste, intent, pool_key="a")
    calls = len(cat.method_calls), emb.encode.call_count
    assert calls[0] > 0 and calls[1] > 0
    assert len(first) == 4 and sum(taste.knows(c.track) for c in first) == 2
    known = next(c for c in first if taste.knows(c.track))
    known.track.image_url = "display only"
    known.features.clear()

    reloaded = TasteProfile.from_json(taste.to_json())
    familiar = ranking.playlist(cat, emb, reloaded, replace(intent, length=8, discovery=0), pool_key="a")
    assert len(familiar) == 3 and all(taste.knows(c.track) for c in familiar)
    restored = next(c for c in familiar if c.track.key == known.track.key)
    assert restored.track.image_url is None and restored.features["known"] == 1
    assert restored.score == pytest.approx(known.score + .4)

    fresh = ranking.playlist(cat, emb, reloaded, replace(intent, length=3, discovery=1), pool_key="a",
                            pinned=(first[0].track,), exclude_keys=tuple(c.track.key for c in first[1:]))
    assert len(fresh) == 3 and not any(taste.knows(c.track) for c in fresh)
    assert not {c.track.key for c in fresh} & {c.track.key for c in first}
    assert (len(cat.method_calls), emb.encode.call_count) == calls


def test_key_scopes_expiry_and_sync(monkeypatch, ranking):
    now = 10
    monkeypatch.setattr(engine, "monotonic", lambda: now)
    monkeypatch.setattr(engine, "_POOL_LIMIT", 2)
    cat, emb = Mock(wraps=fake_catalog()), HashingEmbedder()
    taste = TasteProfile(spotify_derived=True)
    taste.add(Track("Passionfruit", "Drake"), 1)
    intent = Intent(seed_artists=["Drake"], raw_prompt="Drake")

    def request(owner="a", **changes):
        cat.reset_mock()
        ranking.playlist(cat, emb, taste, replace(intent, **changes), pool_key=owner)
        return bool(cat.method_calls)

    assert request() and not request()
    assert request("b") and not request()
    assert request("c") and request("b")  # LRU evicted b
    assert request() and not request()
    now += engine._POOL_TTL + 1
    assert request() and not request()
    ranking.clear_pools()
    assert request() and not request()
    taste.add(Track("Passionfruit", "Drake"), 1)  # same counts, different weights
    assert request()
    assert request(raw_prompt="Drake vibes")
    assert request(exclude_artists=["Future"])
    assert request("") and request("")  # no owner: no cache


def test_library_and_spotify_metadata_are_request_local(ranking):
    cat, emb = Mock(wraps=fake_catalog()), HashingEmbedder()
    taste = TasteProfile(spotify_derived=True)
    intent = Intent(seed_artists=["Drake"], length=5, discovery=0)
    track = Track("Passionfruit", "Drake", "spotify:track:fixture")

    def library(t):
        return t.spotify_uri == track.spotify_uri

    assert not ranking.playlist(cat, emb, taste, intent, pool_key="a")
    cat.reset_mock()
    result = ranking.playlist(cat, emb, taste, intent, (track,), library, pool_key="a")
    assert [c.track.spotify_uri for c in result] == [track.spotify_uri]
    assert not ranking.playlist(cat, emb, taste, intent, (track,), library, pool_key="a",
                               pinned=(replace(track, name="alternate title"),))
    assert not ranking.playlist(cat, emb, taste, intent, in_library=library, pool_key="a")
    assert not cat.method_calls


@pytest.mark.parametrize("refresh", [False, True])
def test_short_pool_refills_once_in_the_same_neighborhood(refresh, ranking):
    cat, emb = Mock(wraps=fake_catalog()), HashingEmbedder()
    cat.artist_top_tracks.side_effect = lambda artist, limit: [
        Track(f"song {i}", artist) for i in range(min(limit, 25))
    ]
    taste = TasteProfile(spotify_derived=True)
    taste.add(Track("Shake It Off", "Taylor Swift"), 1)
    intent = Intent(seed_artists=["Solo"], length=6, discovery=1)
    initial = ranking.playlist(cat, emb, taste, intent, pool_key="a")
    assert len(initial) == 6 and cat.artist_top_tracks.call_count == 1
    old = tuple(c.track.key for c in initial[1:]) if refresh else ()
    changed = replace(intent, length=5 if refresh else 12, discovery=1 if refresh else .5)
    result = ranking.playlist(cat, emb, taste, changed, pool_key="a", pinned=(initial[0].track,),
                             exclude_keys=old)
    assert len(result) == changed.length and all(c.track.artist == "Solo" for c in result)
    assert not {c.track.key for c in result} & {initial[0].track.key, *old}
    assert cat.artist_top_tracks.call_count == 2
    cat.reset_mock()
    full = ranking.playlist(cat, emb, taste, replace(intent, length=30), pool_key="a")
    assert len(full) == 25 and not cat.method_calls


def test_old_tracks_are_soft_exclusions_but_pins_and_endpoints_are_strict(ranking):
    taste = TasteProfile(spotify_derived=True)
    known = [Track(name, "Drake") for name in ("Marvins Room", "Passionfruit", "Hotline Bling")]
    for t in known:
        taste.add(t, 1)
    result = ranking.playlist(fake_catalog(), HashingEmbedder(), taste,
                             Intent(seed_artists=["Drake"], length=5, discovery=0),
                             tuple(known), pool_key="a", pinned=(known[0],),
                             exclude_keys=(known[1].key,))
    assert {c.track.key for c in result} == {t.key for t in known[1:]}
