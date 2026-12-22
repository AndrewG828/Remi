"""Exercise the web jobs through a mocked Spotify transport, never a live player."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from remi_music.history import TasteProfile
from remi_music.spotify import SpotifyAuth, SpotifyClient, TokenStore
from remi_music.spotify.auth import PLAYBACK_SCOPE, SCOPES
from remi_music.web import create_app
from remi_music.web.jobs import JobManager
from remi_music.web.playlists import PlaylistStore

TRACK = {"name": "First", "artist": "A", "spotify_uri": "spotify:track:1"}
SONG = {"name": "Second", "artist": "B"}
MISS = {"name": "Missing", "artist": "C"}
URL = "https://open.spotify.com/playlist/p"


@pytest.fixture
def actions(tmp_path):
    store = PlaylistStore(tmp_path)
    jobs = JobManager()
    state = SimpleNamespace(owner="spotify:me", auth=None, requests=[], version="one", status=204,
                            add_status=201)
    state.pid = store.write(state.owner, "Mix", "", [], saved=True)["id"]
    store.set_link(state.owner, state.pid, "p", URL, state.version)

    def handle(req):
        path = req.url.path.removeprefix("/v1")
        body = json.loads(req.content) if req.content else None
        state.requests.append((req.method, path, body))
        if path == "/search":
            hit = {"name": "Second", "artists": [{"name": "B"}], "uri": "spotify:track:2"}
            return httpx.Response(200, json={"tracks": {"items": [hit]}})
        if path == "/me/player/play":
            assert not req.url.query
            return httpx.Response(state.status)
        if path == "/me/playlists" and req.method == "POST":
            return httpx.Response(201, json={"id": "p", "external_urls": {"spotify": URL},
                                             "snapshot_id": "empty"})
        if path == "/playlists/p/items" and req.method == "POST":
            if state.add_status != 201:
                return httpx.Response(state.add_status)
            return httpx.Response(201, json={"snapshot_id": state.version})
        if path == "/playlists/p":
            if req.method == "PUT":
                return httpx.Response(200)
            return httpx.Response(200, json={"snapshot_id": state.version, "name": "Mix"})
        if path == "/playlists/p/items" and req.method == "GET":
            if "offset" in req.url.params:
                return httpx.Response(200, json={"items": [{"item": None}], "next": None})
            item = {"name": "First", "artists": [{"name": "A"}], "uri": "spotify:track:1"}
            return httpx.Response(200, json={
                "items": [{"item": item}, {"track": item}],
                "next": "https://api.spotify.com/v1/playlists/p/items?offset=2",
            })
        if path == "/playlists/p/items" and req.method == "PUT":
            state.version = "new"
            return httpx.Response(201, json={"snapshot_id": state.version})
        pytest.fail(f"Unexpected Spotify request: {req}")

    sp = SpotifyClient(lambda: "fake", transport=httpx.MockTransport(handle))
    state.spotify = lambda: sp
    state.taste = TasteProfile
    state.library_home = tmp_path
    state.logged_in = lambda: True
    state.me = lambda: {"id": state.owner.removeprefix("spotify:")}
    client = TestClient(create_app(state, jobs, static_dir=None))

    def run(path="/api/play", **body):
        response = client.post(path, json=body)
        assert response.status_code == 200, response.text
        return jobs.wait(response.json()["job_id"])

    state.run, state.store, state.client = run, store, client
    return state


def test_play_matches_in_order_and_never_resumes_empty_playback(actions):
    job = actions.run(tracks=[SONG, MISS, TRACK])
    assert job.result == {"played": 2, "missing": ["Missing - C"]}
    assert actions.requests[-1] == ("PUT", "/me/player/play",
                                    {"uris": ["spotify:track:2", "spotify:track:1"]})
    job = actions.run(tracks=[MISS, dict(TRACK, spotify_uri="spotify:episode:1")])
    assert job.status == "error" and "match" in job.error
    assert len([req for req in actions.requests if req[0] == "PUT"]) == 1
    for tracks in [[], [TRACK] * 101]:
        assert actions.client.post("/api/play", json={"tracks": tracks}).status_code == 422


@pytest.mark.parametrize(("status", "message"), [(404, "active Spotify device"), (403, "Premium")])
def test_play_error_explains_next_step(actions, status, message):
    actions.status = status
    job = actions.run(tracks=[TRACK])
    assert job.status == "error" and message in job.error


def test_play_needs_consent_before_search_or_play(actions):
    actions.auth = SimpleNamespace(has_playback_scope=lambda: False)
    assert "Reconnect Spotify" in actions.run(tracks=[SONG]).error
    assert not actions.requests


def test_save_links_once_and_can_update_without_recreating(actions):
    local = actions.store.write(actions.owner, "Mix", "", [], saved=True)
    body = dict(id=local["id"], tracks=[TRACK], name="Mix")
    assert actions.run("/api/save", **body).result["snapshot"] == "one"
    assert actions.store.get_link(actions.owner, local["id"]) == {
        "spotify_id": "p", "url": URL, "snapshot": "one",
    }
    assert "Already linked" in actions.run("/api/save", **body).error
    assert actions.run("/api/spotify-update", **body).result["snapshot"] == "new"
    assert [path for method, path, _ in actions.requests if method == "POST"] == [
        "/me/playlists", "/playlists/p/items",
    ]


def test_a_half_finished_save_is_completed_not_repeated(actions):
    local = actions.store.write(actions.owner, "Mix", "", [], saved=True)
    body = dict(id=local["id"], tracks=[TRACK], name="Mix")
    actions.add_status, actions.version = 500, "empty"
    assert "Update Spotify" in actions.run("/api/save", **body).error
    assert actions.store.get_link(actions.owner, local["id"])["snapshot"] == "empty"
    assert "Already linked" in actions.run("/api/save", **body).error
    assert actions.run("/api/spotify-update", **body).result["saved"] == 1
    assert [path for method, path, _ in actions.requests if method == "POST"].count("/me/playlists") == 1


def test_plan_counts_searches_without_making_any(actions):
    def plan(*tracks):
        return actions.client.post("/api/spotify-plan", json={"tracks": tracks}).json()

    assert plan(TRACK, SONG, MISS, MISS) == {"songs": 4, "searches": 2}
    assert not actions.requests
    actions.run(tracks=[TRACK, SONG, MISS])
    before = len(actions.requests)
    assert plan(TRACK, SONG, MISS) == {"songs": 3, "searches": 0}
    assert len(actions.requests) == before
    assert actions.client.post("/api/spotify-plan", json={"tracks": []}).status_code == 422


def test_update_rechecks_confirmation_and_saves_result_snapshot(actions):
    path = "/api/spotify-update"
    body = dict(id=actions.pid, tracks=[TRACK, SONG, MISS], name="Edited", description="Updated")
    actions.version = "two"
    preview = actions.run(path, **body).result
    assert preview == {"conflict": True, "snapshot": "two", "added": ["Second - B"],
                       "removed": ["First - A", "Unavailable item"], "missing": ["Missing - C"]}
    assert actions.store.get_link(actions.owner, actions.pid)["snapshot"] == "one"
    actions.version = "three"
    newer = actions.run(path, **body, expected_snapshot=preview["snapshot"]).result
    assert newer == dict(preview, snapshot="three")
    assert all(method == "GET" for method, *_ in actions.requests)
    result = actions.run(path, **body, expected_snapshot=newer["snapshot"]).result
    assert result == {"url": URL, "id": "p", "saved": 2, "missing": ["Missing - C"], "snapshot": "new"}
    assert actions.requests[-3:] == [
        ("GET", "/playlists/p", None),
        ("PUT", "/playlists/p/items", {"uris": ["spotify:track:1", "spotify:track:2"]}),
        ("PUT", "/playlists/p", {"name": "Edited", "description": "Updated"}),
    ]
    assert actions.store.get_link(actions.owner, actions.pid)["snapshot"] == "new"


def test_update_no_conflict_replaces_once_without_changing_visibility(actions):
    job = actions.run("/api/spotify-update", id=actions.pid, tracks=[TRACK], name="Mix")
    assert job.result["saved"] == 1
    assert actions.requests == [
        ("GET", "/playlists/p", None),
        ("PUT", "/playlists/p/items", {"uris": ["spotify:track:1"]}),
    ]


def test_partial_match_requires_confirmation_even_without_remote_edits(actions):
    job = actions.run("/api/spotify-update", id=actions.pid, tracks=[TRACK, MISS], name="Mix")
    assert job.result["conflict"] and job.result["missing"] == ["Missing - C"]
    assert all(method == "GET" for method, *_ in actions.requests)


def test_update_never_clears_unmatched_or_unverified_playlist(actions):
    body = dict(id=actions.pid, tracks=[MISS], name="Mix")
    assert "match" in actions.run("/api/spotify-update", **body).error
    actions.version = None
    assert "verify" in actions.run("/api/spotify-update", **dict(body, tracks=[TRACK])).error
    actions.owner = "spotify:other"
    assert actions.client.post("/api/spotify-update", json=body).status_code == 404
    assert all(method == "GET" for method, *_ in actions.requests)


def test_rate_limit_obeys_delay_and_never_blindly_repeats_write(monkeypatch):
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    responses = iter([httpx.Response(429, headers={"Retry-After": "3"}),
                      httpx.Response(429, headers={"Retry-After": "5"}),
                      httpx.Response(200, json={"id": "me"}),
                      httpx.Response(429, headers={"Retry-After": "120"}),
                      httpx.Response(429, headers={"Retry-After": "1"})])
    sp = SpotifyClient(lambda: "fake", transport=httpx.MockTransport(lambda _: next(responses)))
    assert sp.me() == {"id": "me"}
    with pytest.raises(RuntimeError, match="120 seconds"):
        sp.me()
    with pytest.raises(RuntimeError, match="rate limit"):
        sp.replace_items("p", ["spotify:track:1"])
    assert waits == [3, 5]


def test_concurrent_refresh_once_and_preserve_playback_consent(monkeypatch, tmp_path):
    assert PLAYBACK_SCOPE in SCOPES
    store = TokenStore(tmp_path / "test.json")
    store.save({"access_token": "old", "refresh_token": "test", "expires_at": 0,
                "scope": PLAYBACK_SCOPE})
    calls = []
    start = threading.Barrier(4)

    def fake_refresh(url, **kwargs):
        calls.append(url)
        time.sleep(0.02)
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "access_token": "fresh", "refresh_token": "rotated", "expires_in": 3600,
        })

    def get_token(_):
        auth = SpotifyAuth("client", "redirect", TokenStore(store.path))
        start.wait(timeout=3)
        return auth.access_token()

    monkeypatch.setattr(httpx, "post", fake_refresh)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(get_token, range(4))) == ["fresh"] * 4
    assert len(calls) == 1
    assert store.load()["refresh_token"] == "rotated"
    assert SpotifyAuth("client", "redirect", store).has_playback_scope()
    assert store.path.stat().st_mode & 0o077 == 0
