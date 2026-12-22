from dataclasses import replace
from unittest.mock import Mock

import httpx
import numpy as np

from remi_music.deezer import Deezer
from remi_music.embed import HashingEmbedder
from remi_music.history import TasteProfile
from remi_music.itemmodel import ItemModel
from remi_music.models import Intent, Track
from remi_music.recommender import Recommender
from remi_music.web.engine import Ranking, contributions

from .fakes import FakeCatalog


def test_playlist_evidence_is_exact_bounded_and_cached():
    calls = []

    def song(title, artist="Band", **kwargs):
        return dict(title=title, artist={"name": artist}, **kwargs)

    def handler(req):
        calls.append(req.url.path)
        if req.url.path == "/search/playlist":
            assert req.url.params["q"] == "Dawn Band"
            rows = [{"title": title, "id": i} for i, title in enumerate(
                ["Top 40", "Dawning", "Dawn radio", "Dawn vibes", "Dawn mix"], 1)]
        elif req.url.path == "/playlist/3/tracks":
            rows = [song("Dawn", "Cover"), song("Dawn (Live)", title_short="Dawn"),
                    song("Unrelated")]
        elif req.url.path == "/playlist/4/tracks":
            rows = [song("Dawn", id=12), song("Twin"), song("Twin")]
        else:
            raise AssertionError(req.url)
        return httpx.Response(200, json={"data": rows})

    catalog = Deezer(transport=httpx.MockTransport(handler), min_interval=0)
    ref = Track("Dawn", "Band")
    for selected in [ref, replace(ref, deezer_id=12), ref]:
        assert [t.name for t in catalog.reference_neighbors(selected)] == ["Twin"]
    assert not catalog.reference_neighbors(replace(ref, deezer_id=13))
    assert len(calls) == 3


def test_optional_playlist_failure():
    transport = httpx.MockTransport(lambda req: httpx.Response(503))
    assert not Deezer(transport=transport).reference_neighbors(Track("Dawn", "Band"))


class Songs(FakeCatalog):
    def artist_top_tracks(self, artist, limit=10):
        return [Track(n, "Band") for n in ["Dawn", "Dusk", "Slow", "Fast"]]

    def artist_tags(self, artist, limit=5):
        return ["pop" if artist == "Band" else "folk"]

    def track_tags(self, artist, track, limit=12):
        return ["soft"] if track in {"Slow", "Dawn"} else ["loud"]

    def tag_top_tracks(self, tag, limit=50):
        return []


def request(title):
    return Intent(seed_artists=["Band"], reference_tracks=[Track(title, "Band")], length=1, discovery=1)


def test_guest_cache_is_per_reference_and_mood(tmp_path):
    cat = Songs()
    calls = []
    cat.track_tags = lambda artist, name: ["soft"] if name == "Slow" else []

    def neighbors(ref, limit):
        calls.append(ref.name)
        return [Track("Twin " + ref.name, "Other")]

    cat.reference_neighbors = neighbors
    ranking = Ranking(tmp_path)

    def pick(intent):
        chosen, = ranking.playlist(cat, HashingEmbedder(), TasteProfile(), intent, pool_key="guest")
        assert abs(sum(contributions(chosen, intent.discovery).values()) - chosen.score) < 0.01
        return chosen.track.name

    assert pick(request("Dawn")) == "Twin Dawn"
    assert pick(request("Dusk")) == "Twin Dusk"
    assert pick(request("Dawn")) == "Twin Dawn"
    assert calls == ["Dawn", "Dusk"]
    assert pick(replace(request("Dawn"), moods=["soft"])) == "Slow"


def test_track_tags_and_familiar_only():
    taste = TasteProfile()
    for name in ["Dawn", "Slow", "Fast"]:
        taste.add(Track(name, "Band"), 1)
    rec = Recommender(Songs(), HashingEmbedder(), taste)
    for title, expected in [("Dawn", "Slow"), ("Dusk", "Fast")]:
        intent = replace(request(title), discovery=0)
        chosen, = rec.select(rec.prepare(intent), intent, mix=True)
        assert chosen.track.name == expected


def test_mood_can_reorder_playlist_neighbors_without_looking_up_their_artists():
    cat = Songs()
    cat.artist_top_tracks = lambda artist, limit: []
    cat.reference_neighbors = lambda ref, limit: [Track("Fast", "X"), Track("Slow", "Y")]
    cat.artist_tags = Mock(side_effect=AssertionError("unexpected artist lookup"))
    rec = Recommender(cat, HashingEmbedder())
    intent = request("Dusk")
    assert rec.playlist(intent)[0].track.name == "Fast"
    assert rec.playlist(replace(intent, moods=["soft"]))[0].track.name == "Slow"


def test_song_vectors_not_artist_centroid_guide_guest_neighbors():
    cat = Songs()
    cat.track_tags = lambda artist, name: []
    tracks = [Track("Dawn", "Band"), Track("Dusk", "Band"), Track("East", "X"), Track("West", "Y")]
    model = ItemModel.build("item2vec", [t.key for t in tracks], np.tile(np.eye(2), (2, 1)),
                            [(t.name, t.artist, 1) for t in tracks], counts=np.ones(4), center=False)
    rec = Recommender(cat, HashingEmbedder(), item_model=model)
    for title, expected in [("Dawn", "East"), ("Dusk", "West")]:
        intent = request(title)
        chosen, = rec.select(rec.prepare(intent), intent, mix=True)
        assert chosen.track.name == expected
        assert chosen.features["emb_seed"] > 0
