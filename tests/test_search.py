import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import httpx
import pytest
from fastapi.testclient import TestClient

from remi_music.deezer import Deezer
from remi_music.history import TasteProfile
from remi_music.models import Track
from remi_music.web import create_app
from remi_music.web.library import account_path
from remi_music.web.playlists import PlaylistStore
from remi_music.web.services import Services

EMPTY = {"tracks": [], "artists": [], "playlists": []}


@pytest.fixture
def search_env(tmp_path):
    def offline(*args):
        pytest.fail("Unexpected network or account lookup")

    profile = TasteProfile(spotify_owner="spotify:a")
    services = Services(
        catalog=Deezer(transport=httpx.MockTransport(offline), min_interval=0),
        load_taste=lambda: profile, save_taste=offline, spotify=offline,
        logged_in=lambda: True, parser=None, embedder_factory=offline,
        library_home=tmp_path, _me={"id": "a"},
    )
    services.me = offline
    return TestClient(create_app(services, static_dir=None)), services, profile, PlaylistStore(tmp_path)


def test_local_ranking_offline(search_env):
    client, _, profile, store = search_env
    for title in ["Helol", "Hello World", "Héllo", "Say Hello"]:
        profile.add(Track(title, "Beyoncé", "spotify:track:original"), 1)
    profile.add_artist("Beyoncé Knowles", 2)
    store.write("spotify:a", "Hello", "", [{"name": "Héllo", "artist": "Beyoncé", "deezer_id": 3},
                                           {"name": "Hello (Remix)", "artist": "Beyoncé", "deezer_id": 4}])
    response = client.get("/api/search?q=hello")
    assert response.headers["cache-control"] == "private, no-store"
    tracks = response.json()["tracks"]
    assert tracks[0]["deezer_id"] == 3 and tracks[0]["spotify_uri"] == "spotify:track:original"
    assert [t["name"] for t in tracks] == ["Héllo", "Hello World", "Say Hello", "Helol"]
    assert client.get("/api/search?q=beyonce+hello").json()["tracks"] == tracks
    assert client.get("/api/search?q=beynoce").json()["artists"] == [
        {"name": "Beyoncé", "image_url": None}, {"name": "Beyoncé Knowles", "image_url": None}]
    assert client.get("/api/search?q=hello+missing").json() == EMPTY


def test_isolation_and_refresh(search_env):
    client, services, profile, store = search_env
    profile.add(Track("Blue", "Moon"), 1)
    store.write("spotify:b", "Blue B", "", [])
    store.write("guest", "Blue guest", "", [])
    assert client.get("/api/search?q=blue").json()["playlists"] == []
    item = store.write("spotify:a", "Blue A", "", [
        {"name": "Blue skies", "artist": "Sky", "image_url": "cover", "deezer_id": 5}], saved=True)
    result = client.get("/api/search?q=blue").json()
    assert result["playlists"] == [{"title": "Blue A", "count": 1, "saved": True,
                                    "image_url": "cover", "id": item["id"]}]
    assert result["tracks"][1]["has_preview"]
    services.forget_me()
    assert client.get("/api/search?q=blue").json() == EMPTY
    services._me = {"id": "b"}
    result = client.get("/api/search?q=blue").json()
    assert not result["tracks"] and [p["title"] for p in result["playlists"]] == ["Blue B"]
    services.logged_in = lambda: False
    result = client.get("/api/search?q=blue").json()
    assert not result["tracks"] and [p["title"] for p in result["playlists"]] == ["Blue guest"]


def test_snapshot_and_limit(search_env, tmp_path):
    client, _, profile, _ = search_env
    path = account_path(tmp_path, "a")
    path.mkdir(parents=True)
    rows = [{"title": f"Song {n}", "artists": ["Singer"], "uri": f"spotify:track:{n:022}"}
            for n in range(25)]
    (path / "saved.json").write_text(json.dumps({"retrieved_at": "2026-01-01", "items": rows}))
    profile.spotify_owner = None
    profile.add(Track("Song private", "Other"), 1)
    tracks = client.get("/api/search?q=song&scope=library").json()["tracks"]
    assert len(tracks) == 20
    assert tracks[0]["spotify_uri"] == rows[0]["uri"]
    assert client.get("/api/search?q=private").json() == EMPTY


def test_catalog_cached_and_explicit(search_env):
    client, services, profile, _ = search_env
    profile.add(Track("Sun", "Local"), 1)
    calls = []

    def transport(request):
        calls.append(request.url.path)
        assert request.url.params["q"] == "Sun"
        row = ({"name": "Sun", "picture_medium": "portrait"} if request.url.path == "/search/artist"
               else {"title": "Sun", "artist": {"name": "Star"}, "id": 7})
        return httpx.Response(200, json={"data": [row, row]})

    services.catalog = Deezer(transport=httpx.MockTransport(transport), min_interval=0)
    assert client.get("/api/search?q=Sun").json()["tracks"][0]["artist"] == "Local"
    assert client.get("/api/search?scope=catalog&q=%20").json() == EMPTY
    assert client.get("/api/search?scope=other&q=Sun").status_code == 422
    assert not calls
    for query in ["Sun", "sun"]:
        result = client.get(f"/api/search?scope=catalog&q={query}").json()
        assert result == {"tracks": [{"name": "Sun", "artist": "Star", "key": "star::sun",
                                      "deezer_id": 7, "has_preview": True, "spotify_uri": None,
                                      "image_url": None}],
                          "artists": [{"name": "Sun", "image_url": "portrait"}], "playlists": []}
    assert calls == ["/search/track", "/search/artist"]


def test_catalog_failure(search_env):
    client, services, *_ = search_env
    services.catalog = Deezer(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    assert client.get("/api/search?scope=catalog&q=sun").status_code == 502
    assert client.get("/api/search?q=sun").json() == EMPTY


def test_independent_search_halves_overlap_and_coalesce(search_env):
    client, services, *_ = search_env
    calls = []
    both = Barrier(2, timeout=3)

    def handle(request):
        calls.append(request.url.path)
        both.wait()
        if request.url.path.endswith("artist"):
            return httpx.Response(200, json={"data": [{"name": "Moon"}]})
        return httpx.Response(200, json={"data": [{"title": "Moon", "artist": {"name": "Blue"}}]})

    services.catalog = Deezer(transport=httpx.MockTransport(handle), min_interval=0)
    url = "/api/search?scope=catalog&q=moon&kind="
    with client, ThreadPoolExecutor(max_workers=3) as pool:
        tracks, artists, duplicate = pool.map(client.get, [url + "tracks", url + "artists", url + "tracks"])
    assert tracks.json() == duplicate.json()
    assert tracks.json()["tracks"][0]["name"] == "Moon" and not tracks.json()["artists"]
    assert artists.json()["artists"][0]["name"] == "Moon" and not artists.json()["tracks"]
    assert sorted(calls) == ["/search/artist", "/search/track"]
    assert client.get(url + "other").status_code == 422


def test_song_search_does_not_depend_on_artist_availability(search_env):
    client, services, *_ = search_env

    def handle(request):
        if request.url.path.endswith("artist"):
            return httpx.Response(503)
        return httpx.Response(200, json={"data": [{"title": "Sun", "artist": {"name": "Star"}}]})

    services.catalog = Deezer(transport=httpx.MockTransport(handle), min_interval=0)
    url = "/api/search?scope=catalog&q=sun&kind="
    assert client.get(url + "artists").status_code == 502
    assert client.get(url + "tracks").json()["tracks"][0]["name"] == "Sun"
