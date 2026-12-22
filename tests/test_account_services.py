"""Independent account apps share only the Spotify request budget."""

from dataclasses import replace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from remi_music.config import Settings
from remi_music.spotify.usage import SpotifyUsage
from remi_music.web import create_app, engine
from remi_music.web.services import default_services

from .test_web import FakeSpotify


def test_provided_token_store_does_not_fall_back_to_disk(tmp_path):
    settings = Settings("client", "http://localhost", "", "", "", "", tmp_path)
    settings.token_path.write_text("{}")
    store = Mock()
    store.load.return_value = None
    services = default_services(settings, token_store=store)
    assert services.auth.store is store
    assert not services.logged_in()
    store.load.return_value = {"scope": "test"}
    assert services.logged_in()


def test_account_services(tmp_path, monkeypatch):
    monkeypatch.setenv("REMI_HOME", str(tmp_path))
    loaded = []
    monkeypatch.setattr(engine, "load_item_model", lambda home, name: loaded.append(home))
    shared = SpotifyUsage(tmp_path / "usage.sqlite3")
    settings = Settings("client", "http://localhost", "", "", "", "", tmp_path / "one")

    def account(config):
        services = default_services(config, usage=shared)
        assert services.spotify().usage is shared
        assert not config.usage_path.exists()
        services.spotify = FakeSpotify
        services.logged_in = lambda: True
        return TestClient(create_app(services, static_dir=None))

    other = replace(settings, home=tmp_path / "two")
    a, b = account(settings), account(other)
    assert a.get("/api/status").json()["profile"]["tracks"] == 0
    assert b.get("/api/status").json()["profile"]["tracks"] == 0
    assert loaded == [settings.home, other.home]
    shared.record("GET", "/me")
    assert b.get("/api/spotify-usage").json()["total"] == 1

    # Use the same fake Spotify identity to exercise the app boundary itself.
    job_id = a.post("/api/sync").json()["job_id"]
    assert a.app.state.jobs.wait(job_id).status == "done"
    assert b.get(f"/api/jobs/{job_id}").status_code == 404
    assert b.get("/api/status").json()["profile"]["tracks"] == 0
    data = dict(title="Private", description="", saved=True, tracks=[])
    row = a.post("/api/playlists", json=data).json()
    assert b.get("/api/playlists").json() == []
    assert b.post("/api/playlists", json=row).status_code == 404
    reopened = account(settings)
    assert reopened.get("/api/playlists").json() == [row]
    assert reopened.get("/api/status").json()["profile"]["tracks"] > 0
