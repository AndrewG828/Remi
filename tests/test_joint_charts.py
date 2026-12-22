from dataclasses import replace
from unittest.mock import Mock

import httpx

from remi_music.deezer import Deezer
from remi_music.embed import HashingEmbedder
from remi_music.models import Intent, Track
from remi_music.recommender import Recommender, RecommenderConfig

from .fakes import fake_catalog


def test_joint_chart_requires_both_phrases_and_limits_cached_requests():
    paths = []

    def handler(req):
        paths.append(req.url.path)
        if req.url.path == "/search/playlist":
            assert req.url.params["q"] == "hip-hop late night"
            titles = ["Late Night", "Hip Hop", "Hiphop Late Nights", "Hip-Hop Night",
                      "Late Night / chill hip hop", "Hiphop late night", "Hip Hop late night",
                      "Late night hip-hop"]
            data = [{"id": i, "title": t, "nb_tracks": 100} for i, t in enumerate(titles, 1)]
        else:
            data = [{"title": "Recurring", "artist": {"name": "A"}}, {"artist": None}]
            if req.url.path == "/playlist/5/tracks":
                data.extend([{"title": "Popular", "artist": {"name": "B"}, "rank": 500}] * 4)
        return httpx.Response(200, json={"data": data})

    dz = Deezer(transport=httpx.MockTransport(handler), min_interval=0)
    assert not dz.joint_top_tracks("hip-hop", "!")
    assert not dz.joint_top_tracks("hip-hop", "late night", limit=0)
    for _ in range(2):
        assert [t.name for t in dz.joint_top_tracks("hip-hop", "late night")] == ["Recurring", "Popular"]
    assert paths == ["/search/playlist", *(f"/playlist/{pid}/tracks" for pid in [5, 6, 7])]


def test_optional_joint_failure_preserves_baseline():
    def handler(req):
        if req.url.path == "/search/playlist":
            tag = req.url.params["q"]
            if tag == "rock chill":
                return httpx.Response(503)
            return httpx.Response(200, json={"data": [{"title": tag, "id": 1}]})
        if req.url.path == "/playlist/1/tracks":
            return httpx.Response(200, json={"data": [{"title": "Song", "artist": {"name": "A"}}]})
        return httpx.Response(200, json={"data": []})

    rec = Recommender(Deezer(transport=httpx.MockTransport(handler), min_interval=0), HashingEmbedder())
    rec.cfg.strict_mix = True
    intent = Intent(genres=["rock"], moods=["chill"])
    baseline = rec.prepare(intent)
    assert baseline.candidates
    rec.cfg.joint_charts = True
    assert rec.prepare(intent) == baseline


def test_joint_chart_is_opt_in_and_unseeded_only():
    catalog = fake_catalog()
    catalog.joint_top_tracks = Mock(return_value=[])
    rec = Recommender(catalog, HashingEmbedder())
    intent = Intent(genres=["rap"], moods=["late night"])
    rec.cfg.strict_mix = True
    baseline = rec.prepare(intent)
    rec.cfg.strict_mix = False
    rec.cfg.joint_charts = True
    rec.prepare(intent)
    rec.cfg.strict_mix = True
    for overrides in ({"seed_artists": ["Drake"]}, {"reference_tracks": [Track("Fireworks", "Drake")]},
                      {"genres": []}, {"moods": []}):
        rec.prepare(replace(intent, **overrides))
    catalog.joint_top_tracks.assert_not_called()
    assert rec.prepare(intent) == baseline
    catalog.joint_top_tracks.assert_called_once_with("rap", "late night", limit=40)


def test_joint_chart_merges_evidence_without_artist_fanout():
    catalog = fake_catalog()
    original = Track("Original", "A")
    catalog.tag_top_tracks = lambda tag, limit: [original] if tag == "rock" else []
    catalog.artist_tags = Mock(return_value=["alternative"])
    catalog.joint_top_tracks = Mock(return_value=[
        replace(original, listeners=50), Track("More", "A"), Track("New", "B"),
        Track("Skip", "C"), Track("Song (Karaoke)", "D"),
    ])
    config = RecommenderConfig(strict_mix=True, joint_charts=True)
    rec = Recommender(catalog, HashingEmbedder(), config=config)
    pool = rec.prepare(Intent(genres=["rock", "pop"], moods=["chill", "sunset"], exclude_artists=["c"]))
    catalog.joint_top_tracks.assert_called_once_with("rock", "chill", limit=40)
    catalog.artist_tags.assert_called_once_with("A")
    assert [c.track.name for c in pool.candidates] == ["Original", "More", "New"]
    assert [c.artist_genres for c in pool.candidates] == [("alternative",), ("alternative",), ()]
    assert pool.candidates[0].track.listeners == 50
    assert original == Track("Original", "A")
    for c in pool.candidates:
        assert c.sources == {"joint", "tag:rock", "tag:chill"}
        assert c.features["tag_hit"] == 0.5
