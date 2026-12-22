"""Shared-server tests use synthetic identities, never Spotify or the owner's data."""

import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from remi_music.config import Settings
from remi_music.spotify import SpotifyAuth, SpotifyClient
from remi_music.web.multiuser import create_shared_app

ORIGIN = "https://music.example.test"


@pytest.fixture
def settings(tmp_path, monkeypatch):
    def exchange(self, code, verifier):
        assert verifier
        return self._store({"access_token": "synthetic:" + code, "scope": "user-modify-playback-state"})

    def profile(self):
        name = self._token().removeprefix("synthetic:")
        if name == "unavailable":
            raise RuntimeError("Not allowlisted")
        return {"id": name, "display_name": name}

    monkeypatch.setattr(SpotifyAuth, "exchange", exchange)
    monkeypatch.setattr(SpotifyClient, "me", profile)
    return Settings("demo", "", "", "", "", "", tmp_path)


def browser(app):
    return TestClient(app, base_url=ORIGIN, headers={"Origin": ORIGIN}, follow_redirects=False)


def begin(client):
    response = client.post("/api/login")
    params = parse_qs(urlsplit(response.json()["url"]).query)
    assert params["redirect_uri"] == [ORIGIN + "/callback"]
    assert params["code_challenge_method"] == ["S256"]
    return params["state"][0]


def sign_in(client, name):
    result = client.get("/callback", params={"state": begin(client), "code": name})
    assert result.headers["location"] == "/"
    cookie = result.headers["set-cookie"]
    assert "HttpOnly" in cookie and "Secure" in cookie and "synthetic:" not in cookie
    status = client.get("/api/status").json()
    assert status["multi_user"] and status["user"]["id"] == name
    client.headers["X-Music-Session"] = status["session_tag"]


def test_simultaneous_private_libraries_and_restart(settings):
    settings.token_path.write_text("untouched")
    settings.history_path.write_text("untouched")
    app = create_shared_app(settings, ORIGIN)
    a, b = browser(app), browser(app)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(sign_in, (a, b), ("Alice", "Bob")))
    path = "/api/playlists"
    row = a.post(path, json=dict(title="Private", description="", tracks=[], saved=True)).json()
    assert a.get(path).json() == [row]
    assert b.get(path).json() == []
    assert b.post(path, json=row).status_code == 404
    assert not b.get("/api/search?q=private").json()["playlists"]
    assert a.get("/api/search?q=private").json()["playlists"][0]["id"] == row["id"]
    assert a.post("/api/logout").is_success
    assert a.get(path).status_code == 401
    assert b.get("/api/status").json()["user"]["id"] == "Bob"
    assert settings.token_path.read_text() == settings.history_path.read_text() == "untouched"
    assert not list((settings.home / "accounts").rglob("spotify_token.json"))
    reopened = browser(create_shared_app(settings, ORIGIN))
    reopened.cookies.update(b.cookies)
    assert reopened.get(path).status_code == 401
    sign_in(reopened, "Alice")
    assert reopened.get(path).json() == [row]


def test_shared_login_bound_to_browser_and_one_time(settings):
    app = create_shared_app(settings, ORIGIN)
    a, b = browser(app), browser(app)
    assert a.get("/api/status").json()["logged_in"] is False
    assert a.get("/api/taste").status_code == 401
    assert a.post("/api/login", headers={"Origin": "https://other.example"}).status_code == 403
    state = begin(a)
    params = {"state": state, "code": "Alice"}
    assert "expired" in b.get("/callback", params=params).headers["location"]
    old = dict(a.cookies)
    assert a.get("/callback", params=params).headers["location"] == "/"
    b.cookies.update(old)
    assert "expired" in b.get("/callback", params=params).headers["location"]
    assert a.post("/api/sync").status_code == 401  # no page tag
    assert a.post("/api/logout", headers={"X-Music-Session": "stale"}).status_code == 401
    assert a.get("/api/status").json()["logged_in"]


def test_expiry_and_last_logout(settings):
    app = create_shared_app(settings, ORIGIN)
    a, b = browser(app), browser(app)
    sign_in(a, "Alice")
    sign_in(b, "Alice")
    registry = app.state.registry
    tokens = registry.accounts["Alice"].tokens
    assert a.post("/api/logout").status_code == 200
    assert tokens.load() is not None
    next(iter(registry.sessions.values())).expires = 0
    assert b.get("/api/playlists").status_code == 401
    assert tokens.load() is None


def test_callback_denial_cooldown_and_expired_flow(settings):
    app = create_shared_app(settings, ORIGIN)
    c = browser(app)
    registry = app.state.registry
    state = begin(c)
    next(iter(registry.flows.values())).expires = 0
    assert "expired" in c.get(f"/callback?state={state}&code=a").headers["location"]
    assert "denied" in c.get(f"/callback?state={begin(c)}&error=denied").headers["location"]
    assert "failed" in c.get(f"/callback?state={begin(c)}&code=unavailable").headers["location"]
    state = begin(c)
    registry.usage.block_until(time.time() + 60, "rate")
    assert "paused" in c.get(f"/callback?state={state}&code=a").headers["location"]
    assert not registry.accounts and not registry.sessions


def test_pause_before_login_avoids_unusable_redirect(settings):
    app = create_shared_app(settings, ORIGIN)
    c = browser(app)
    registry = app.state.registry
    retry = time.time() + 120
    registry.usage.block_until(retry, "quota")
    response = c.post("/api/login")
    assert response.status_code == 429
    assert int(response.headers["retry-after"]) in {119, 120}
    assert not registry.flows
    assert c.get("/api/status").json()["retry_at"] == retry


LOCAL = "http://127.0.0.1:8000"


def local_browser(app):
    return TestClient(app, base_url=LOCAL, headers={"Origin": LOCAL}, follow_redirects=False)


def enter_guest(client):
    assert client.get("/api/status").json()["guest_available"]
    response = client.post("/api/guest")
    assert response.is_success
    assert "HttpOnly" in response.headers["set-cookie"]
    status = client.get("/api/status").json()
    assert status["guest"] and not status["logged_in"] and not status["spotify_configured"]
    assert status["user"] is None and not status["llm_parser"]
    client.headers["X-Music-Session"] = status["session_tag"]


def test_guest_libraries_survive_restart_without_crossing_accounts(settings):
    app = create_shared_app(settings, LOCAL)
    a, b = local_browser(app), local_browser(app)
    enter_guest(a)
    enter_guest(b)
    path = "/api/playlists"
    row = a.post(path, json=dict(title="Moonlight", description="", tracks=[], saved=True)).json()
    assert a.get(path).json() == [row]
    assert b.get(path).json() == []
    assert b.post(path, json=row).status_code == 404
    assert not b.get("/api/search?q=moonlight").json()["playlists"]
    assert a.post("/api/guest").status_code == 409
    assert a.post("/api/login").status_code == 409
    assert a.post("/api/logout").is_success
    assert a.get(path).status_code == 401
    reopened = local_browser(create_shared_app(settings, LOCAL))
    reopened.cookies.update(a.cookies)
    enter_guest(reopened)
    assert reopened.get(path).json() == [row]
    assert reopened.get("/api/search?q=moonlight").json()["playlists"][0]["id"] == row["id"]
    assert reopened.post("/api/logout").is_success
    del reopened.headers["X-Music-Session"]
    state = parse_qs(urlsplit(reopened.post("/api/login").json()["url"]).query)["state"][0]
    assert reopened.get("/callback", params={"state": state, "code": "Alice"}).headers["location"] == "/"
    assert reopened.get(path).json() == []
    assert reopened.post("/api/guest").status_code == 409


def test_guest_create_during_cooldown_without_spotify(settings, monkeypatch):
    from remi_music.embed import HashingEmbedder
    from remi_music.intent import HeuristicIntentParser

    from .fakes import fake_catalog

    app = create_shared_app(settings, LOCAL)
    registry = app.state.registry
    client = local_browser(app)
    deadline = time.time() + 3600
    registry.usage.block_until(deadline, "rate")
    assert client.post("/api/login").status_code == 429
    assert client.post("/api/guest", headers={"Origin": ORIGIN}).status_code == 403
    enter_guest(client)
    account = next(iter(registry.sessions.values())).account
    services = account.app.state.services
    assert services.auth is None and account.tokens.load() is None
    monkeypatch.setattr(services, "spotify", lambda: pytest.fail("guest called Spotify"))
    services.catalog = fake_catalog()
    services.parser = HeuristicIntentParser(services.catalog.artist_exists)
    services._embedder = HashingEmbedder()
    for endpoint in ("save", "sync", "play", "recommend", "spotify-update"):
        assert client.post("/api/" + endpoint).status_code == 403
    for endpoint in ("spotify-usage", "taste", "library"):
        assert client.get("/api/" + endpoint).status_code == 403
    assert client.post("/api/playlist", headers={"X-Music-Session": "old"}).status_code == 401
    job = client.post("/api/playlist", json={"prompt": "Drake vibes", "length": 5, "discovery": 1})
    job_id = job.json()["job_id"]
    account.app.state.jobs.wait(job_id)
    result = client.get("/api/jobs/" + job_id).json()
    assert result["status"] == "done" and len(result["result"]["tracks"]) == 5
    assert registry.usage.summary()["retry_at"] == deadline
    assert not registry.accounts and not registry.flows


def test_hosted_origin_does_not_open_guest_access(settings):
    client = browser(create_shared_app(settings, ORIGIN))
    assert not client.get("/api/status").json()["guest_available"]
    assert client.post("/api/guest").status_code == 403
    assert client.get("/api/playlists").status_code == 401


def test_static_cache_does_not_cache_private_data(settings, tmp_path, monkeypatch):
    from remi_music.web import multiuser

    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/index-a12Bc345.js").write_text("void 0")
    (tmp_path / "index.html").write_text("app")
    mount = multiuser.mount_frontend
    monkeypatch.setattr(multiuser, "mount_frontend", lambda app: mount(app, tmp_path))
    c = browser(create_shared_app(settings, ORIGIN))
    assert "immutable" in c.get("/assets/index-a12Bc345.js").headers["cache-control"]
    for path in ("/", "/assets/missing.js", "/api/status", "/api/playlists"):
        assert "no-store" in c.get(path).headers["cache-control"]


def test_shared_text_encoder_loads_once(settings, monkeypatch):
    from remi_music.web import services

    loads = []

    class FakeEncoder:
        def encode(self, texts):
            return texts

    monkeypatch.setattr(services, "make_embedder", lambda name: loads.append(name) or FakeEncoder())
    app = create_shared_app(settings, ORIGIN)
    for name in ("Alice", "Bob"):
        sign_in(browser(app), name)
    assert not loads
    accounts = app.state.registry.accounts

    def encode(name):
        return accounts[name].app.state.services.embedder.encode([name])

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(encode, accounts)) == [["Alice"], ["Bob"]]
    assert len(loads) == 1


def test_shared_requires_secure_origin(settings):
    for origin in ["http://music.example.test", "https://music.example.test/path", "not-a-url"]:
        with pytest.raises(ValueError):
            create_shared_app(settings, origin)


def test_play_save_and_update_use_the_right_spotify_account(settings, monkeypatch):
    calls = []

    def fake_request(self, method, path, **kwargs):
        who = self._token().removeprefix("synthetic:")
        calls.append((who, method, path))
        if path == "/me/playlists":
            return {"id": who, "external_urls": {"spotify": f"https://open.spotify.com/playlist/{who}"}}
        return {"snapshot_id": "v1", "name": "Mix", "description": ""}

    monkeypatch.setattr(SpotifyClient, "_request", fake_request)
    app = create_shared_app(settings, ORIGIN)
    a, b = browser(app), browser(app)
    sign_in(a, "Alice")
    sign_in(b, "Bob")
    tracks = [dict(name="Song", artist="Artist", key="one", spotify_uri="spotify:track:abc")]
    row = a.post("/api/playlists", json=dict(title="Mix", description="", tracks=tracks, saved=True)).json()
    body = dict(id=row["id"], name="Mix", tracks=tracks)

    def run(client, owner, path):
        job_id = client.post(path, json=body).json()["job_id"]
        job = app.state.registry.accounts[owner].app.state.jobs.wait(job_id)
        assert job.status == "done", job.error
        other = b if client is a else a
        assert other.get("/api/jobs/" + job_id).status_code == 404

    run(a, "Alice", "/api/save")
    assert b.post("/api/spotify-update", json=body).status_code == 404
    run(b, "Bob", "/api/play")
    run(a, "Alice", "/api/spotify-update")
    assert calls == [
        ("Alice", "POST", "/me/playlists"),
        ("Alice", "POST", "/playlists/Alice/items"),
        ("Bob", "PUT", "/me/player/play"),
        ("Alice", "GET", "/playlists/Alice"),
        ("Alice", "PUT", "/playlists/Alice/items"),
    ]
