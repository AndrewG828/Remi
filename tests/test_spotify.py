import json

import httpx
import pytest

from remi_music.spotify.auth import _pkce_pair
from remi_music.spotify.client import SpotifyClient


def _client(handler):
    return SpotifyClient(lambda: "tok", transport=httpx.MockTransport(handler))


def test_seed_search_only_accepts_exact_primary_and_caches():
    from remi_music.intent import HeuristicIntentParser, spotify_seeds

    calls = []

    def search(req):
        calls.append(req.url.path)
        assert req.url.params["q"] == 'artist:"jigitz"'
        rows = [{"name": "car crash", "artists": [{"name": a}], "uri": "spotify:track:1"}
                for a in ["jigitz", "jigitz tribute", "Another artist"]]
        return httpx.Response(200, json={"tracks": {"items": rows}})

    sp = _client(search)
    for history in [{}, {"jigitz": 2.0}]:
        intent, tracks = spotify_seeds(HeuristicIntentParser(), "Jigitz vibes", history, sp)
        assert intent.seed_artists == ["jigitz"]
        assert [t.artist for t in tracks] == ["jigitz"]
    assert calls == ["/v1/search"]


def test_seed_survives_spotify_outage():
    from remi_music.intent import HeuristicIntentParser, spotify_seeds

    sp = _client(lambda _: httpx.Response(503))
    intent, tracks = spotify_seeds(HeuristicIntentParser(), "Jigitz vibes", {"jigitz": 1}, sp)
    assert intent.seed_artists == ["jigitz"] and not tracks


def test_find_track_matches_artist_and_title():
    calls = []

    def handler(req):
        calls.append(req)
        assert req.url.params["limit"] == "10"  # Personal-tier max
        return httpx.Response(200, json={"tracks": {"items": [
            {"name": "Marvins Room", "uri": "spotify:track:wrong", "artists": [{"name": "Cover Band"}]},
            {"name": "Marvins Room", "uri": "spotify:track:right", "artists": [{"name": "Drake"}],
             "album": {"images": [{"url": "https://img.test/right"}]}},
        ]}})

    sp = _client(handler)
    assert sp.cover_art("Marvin's Room", "Drake") is None and not calls  # a picture isn't worth a request
    assert sp.find_track("Marvin's Room", "Drake") == "spotify:track:right"
    assert sp.find_track("Marvin's Room", "Drake") == "spotify:track:right"
    assert sp.cover_art("Marvin's Room", "Drake") == "https://img.test/right"
    assert len(calls) == 1  # later lookups are remembered


def test_no_art_for_loose_prefix_match():
    item = {"name": "pressure live", "artists": [{"name": "jigitz"}], "uri": "spotify:track:live",
            "album": {"images": [{"url": "https://img.test/live"}]}}
    sp = _client(lambda _: httpx.Response(200, json={"tracks": {"items": [item]}}))
    assert sp.cover_art("pressure", "jigitz") is None


def test_create_playlist_uses_me_endpoint_and_items():
    seen = []

    def handler(req):
        seen.append((req.method, req.url.path))
        if req.url.path == "/v1/me/playlists":
            assert json.loads(req.content)["public"] is False
            return httpx.Response(201, json={"id": "p1", "external_urls": {"spotify": "u"}})
        return httpx.Response(201, json={"snapshot_id": "s"})

    sp = _client(handler)
    pl = sp.create_playlist("Test")
    sp.add_items(pl["id"], [f"spotify:track:{i}" for i in range(150)])
    assert seen == [("POST", "/v1/me/playlists"), ("POST", "/v1/playlists/p1/items"),
                    ("POST", "/v1/playlists/p1/items")]


def test_quota_exceeded_is_reported():
    def handler(req):
        return httpx.Response(429, json={"reason": "QUOTA_EXCEEDED"})

    with pytest.raises(RuntimeError, match="quota"):
        _client(handler).me()


def test_pkce_pair_shapes():
    v, c = _pkce_pair()
    assert 43 <= len(v) <= 128 and "=" not in c


def test_sync_pages_past_old_top_track_cap():
    def page(req):
        offset = int(req.url.params.get("offset", "0"))
        url = f"https://api.spotify.com/v1/me/top/tracks?offset={offset + 50}&limit=50"
        return httpx.Response(200, json={
            "items": [{"name": str(i)} for i in range(offset, offset + 50)],
            "total": 150,
            "next": url if offset < 100 else None,
        })

    client = _client(page)
    progress = []
    client.on_page = lambda count, total: progress.append((count, total))
    assert len(client.top_tracks()) == 150
    assert progress == [(50, 150), (100, 150), (150, 150)]
