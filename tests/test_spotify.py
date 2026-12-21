import json

import httpx
import pytest

from themusic.spotify.auth import _pkce_pair
from themusic.spotify.client import SpotifyClient


def _client(handler):
    return SpotifyClient(lambda: "tok", transport=httpx.MockTransport(handler))


def test_find_track_matches_artist_and_title():
    calls = []

    def handler(req):
        calls.append(req)
        assert req.url.params["limit"] == "10"  # Personal-tier max
        return httpx.Response(200, json={"tracks": {"items": [
            {"name": "Marvins Room", "uri": "spotify:track:wrong", "artists": [{"name": "Cover Band"}]},
            {"name": "Marvins Room", "uri": "spotify:track:right", "artists": [{"name": "Drake"}]},
        ]}})

    sp = _client(handler)
    assert sp.find_track("Marvin's Room", "Drake") == "spotify:track:right"
    assert sp.find_track("Marvin's Room", "Drake") == "spotify:track:right"
    assert len(calls) == 1  # second lookup cached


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
