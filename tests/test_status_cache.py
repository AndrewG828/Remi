from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from remi_music.config import Settings
from remi_music.history import TasteProfile
from remi_music.models import Track
from remi_music.web import create_app
from remi_music.web.services import default_services

from .test_web import FakeSpotify


@pytest.fixture
def services(tmp_path):
    settings = Settings("", "http://localhost", "", "", "", "", tmp_path)
    svc = default_services(settings)
    svc.spotify = FakeSpotify
    svc.logged_in = lambda: True
    svc.history_mtime = lambda: 10.0
    svc.load_taste = Mock(wraps=svc.load_taste)
    profile = TasteProfile()
    profile.add(Track("First", "One"), 1)
    svc.save_taste(profile)
    return svc


def test_status_shares_one_read_per_app_and_version(services):
    client = TestClient(create_app(services, static_dir=None))
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(client.get, ["/api/status"] * 8))
    expected = {"tracks": 1, "artists": 1, "synced_at": 10}
    assert all(r.json()["profile"] == expected for r in responses)
    assert services.load_taste.call_count == 1

    other = TestClient(create_app(services, static_dir=None))
    assert other.get("/api/status").json()["profile"] == expected
    assert services.load_taste.call_count == 2

    profile = TasteProfile()
    profile.add_artist("New", 1)
    services.save_taste(profile)
    services.history_mtime = lambda: 11.0
    for _ in range(2):
        assert client.get("/api/status").json()["profile"] == {"tracks": 0, "artists": 1, "synced_at": 11}
    assert services.load_taste.call_count == 3


def test_status_account_change_and_missing_history(services):
    client = TestClient(create_app(services, static_dir=None))
    assert client.get("/api/status").json()["profile"]["tracks"] == 1
    services.forget_me()
    services.spotify = lambda: Mock(me=lambda: {"id": "other"})
    services.save_taste(TasteProfile())
    status = client.get("/api/status").json()
    assert status["user"]["id"] == "other"
    assert status["profile"]["tracks"] == 0
    assert services.load_taste.call_count == 2

    services.history_mtime = lambda: None
    services.load_taste.side_effect = RuntimeError("missing")
    assert client.get("/api/status").json()["profile"] == {"tracks": 0, "artists": 0, "synced_at": None}
    services.load_taste.side_effect = None
    services.save_taste(TasteProfile(artist_weights={"New": 1}))
    assert client.get("/api/status").json()["profile"]["artists"] == 1
    assert services.load_taste.call_count == 4


def test_sync_invalidates_status_even_at_same_timestamp(services):
    app = create_app(services, static_dir=None)
    client = TestClient(app)
    assert client.get("/api/status").json()["profile"]["tracks"] == 1
    job_id = client.post("/api/sync", json={"mode": "full"}).json()["job_id"]
    job = app.state.jobs.wait(job_id)
    assert job.status == "done" and job.result["tracks"] > 1
    reads = services.load_taste.call_count
    for _ in range(2):
        assert client.get("/api/status").json()["profile"]["tracks"] == job.result["tracks"]
    assert services.load_taste.call_count == reads + 1
