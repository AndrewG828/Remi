from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from remi_music.embed import HashingEmbedder
from remi_music.history import TasteProfile
from remi_music.intent import HeuristicIntentParser
from remi_music.models import Track
from remi_music.web.app import create_app
from remi_music.web.services import Services

from .fakes import fake_catalog


@pytest.fixture
def setup(tmp_path):
    catalog = fake_catalog()
    services = Services(
        catalog=catalog, load_taste=TasteProfile, save_taste=Mock(),
        spotify=Mock(side_effect=AssertionError("Unexpected Spotify call")),
        parser=HeuristicIntentParser(catalog.artist_exists), embedder_factory=HashingEmbedder,
        library_home=tmp_path, logged_in=lambda: True, _me={"id": "one"},
    )
    return TestClient(create_app(services, static_dir=None)), services


def test_choices_are_explicit_reversible_and_account_bound(setup):
    client, services = setup
    path = "/api/feedback"
    body = dict(name="夜", artist="音楽", less=True)
    expected = [{"key": Track("夜", "音楽").feedback_key, "name": "夜", "artist": "音楽"}]
    assert client.post(path, json=body).json() == expected
    assert client.post(path, json=body).json() == expected
    assert client.post(path, json=dict(body, name="  ")).status_code == 422
    assert client.post(path, json=dict(body, owner="two")).status_code == 422
    assert client.post(path, json=dict(body, less=False, name="夜 (Live)")).json() == expected
    services._me = {"id": "two"}
    assert client.get(path).json() == []
    services._me = {"id": "one"}
    other = TestClient(create_app(services, static_dir=None))
    assert other.get(path).json() == expected
    assert other.post(path, json=dict(body, less=False)).json() == []
    assert not client.get(path).json()
    services.spotify.assert_not_called()


def test_starter_without_history_and_feedback_reorders_warm_pool(setup):
    client, services = setup
    body = {"prompt": "Drake vibes", "starter_artists": ["Drake"], "length": 5}

    def mix():
        job = client.post("/api/playlist", json=body).json()
        result = client.app.state.jobs.wait(job["job_id"])
        assert result.status == "done", result.error
        assert result.result["intent"]["seed_artists"] == ["Drake"]
        return result.result["tracks"]

    first = mix()
    assert len(first) == 5
    song = first[0]
    assert client.get("/api/feedback").json() == []
    change = dict(name=song["name"], artist=song["artist"], less=True)
    assert client.post("/api/feedback", json=change).json()[0]["key"] == song["feedback_key"]
    second = mix()
    assert len(second) == 5 and song["key"] not in {t["key"] for t in second}
    assert client.post("/api/feedback", json=dict(change, less=False)).json() == []
    assert mix() == first
    services.spotify.assert_not_called()
    services.save_taste.assert_not_called()


def test_recent_history_is_bounded_and_not_saved(setup):
    client, services = setup
    taste = TasteProfile()
    taste.add(Track("Passionfruit", "Drake"), 1)
    services.load_taste = lambda: taste
    assert client.post("/api/recommend", json={"recent_keys": ["x"] * 301}).status_code == 422
    job = client.post("/api/recommend", json={"n": 5, "current_keys": ["drake::hotline bling"]}).json()
    result = client.app.state.jobs.wait(job["job_id"])
    assert result.status == "done", result.error
    assert len(result.result["tracks"]) == 5
    assert client.get("/api/playlists").json() == []
    assert client.get("/api/feedback").json() == []


def test_search_picks_survive_generation_save_and_refresh(setup):
    client, services = setup
    picks = [
        {"name": "VOGUE (feat. Tame Impala & FKA Twigs)", "artist": "Don Toliver", "deezer_id": 123},
        {"name": "One Dance", "artist": "Drake", "deezer_id": 456},
        {"name": "NOKIA", "artist": "Drake", "deezer_id": 789},
    ]
    prompt = " and ".join(f"{t['name']} by {t['artist']}" for t in picks) + " vibes"
    body = dict(prompt=prompt, starter_tracks=picks, discovery=1, length=7)

    def run(path, payload):
        job = client.post(path, json=payload)
        assert job.status_code == 200, job.text
        result = client.app.state.jobs.wait(job.json()["job_id"])
        assert result.status == "done", result.error
        return result.result

    result = run("/api/playlist", body)
    assert result["intent"]["seed_artists"] == ["Don Toliver", "Drake"]
    assert result["intent"]["length"] == len(result["tracks"]) == 7
    assert [t["deezer_id"] for t in result["tracks"] if t.get("pinned")] == [123, 456, 789]
    assert len({t["key"] for t in result["tracks"]}) == 7
    row = client.get("/api/playlists").json()[0]
    assert row["starter_artists"] == ["Don Toliver", "Drake"]
    row.pop("starter_artists")
    saved = client.post("/api/playlists", json=dict(row, saved=True)).json()
    refreshed = run("/api/refresh", dict(prompt=prompt, tracks=saved["tracks"], discovery=1,
                                         starter_artists=saved["starter_artists"]))
    assert refreshed["tracks"][:3] == result["tracks"][:3]
    assert refreshed["tracks"][3:] != result["tracks"][3:]
    services.spotify.assert_not_called()
