"""Hosted mode over a real, empty Postgres database. Set REMI_TEST_DATABASE_URL to run these."""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from remi_music.cache import SharedCache
from remi_music.history import TasteProfile
from remi_music.models import Track
from remi_music.spotify import SpotifyAuth, SpotifyClient
from remi_music.spotify.usage import SpotifyRateLimit, SpotifyUsage
from remi_music.storage import Postgres
from remi_music.web.evaluations import Evaluations, Vote
from remi_music.web.feedback import Feedback, FeedbackIn
from remi_music.web.hosted import JOB_LIMIT, History, Sealed, SessionTokens, StoredJobs, create_hosted_app
from remi_music.web.playlists import PlaylistStore

from .test_multiuser import ORIGIN, begin, browser, settings, sign_in  # noqa: F401

URL = os.environ.get("REMI_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="needs REMI_TEST_DATABASE_URL")


@pytest.fixture
def database():
    import psycopg

    with psycopg.connect(URL, autocommit=True) as admin:
        admin.execute("DROP SCHEMA public CASCADE")
        admin.execute("CREATE SCHEMA public")
    db = Postgres(URL)
    yield db
    db.close()


@pytest.fixture
def servers(settings, database, tmp_path):  # noqa: F811
    from dataclasses import replace

    other = Postgres(URL)
    yield [create_hosted_app(replace(settings, home=tmp_path / name), ORIGIN, db)
           for name, db in (("one", database), ("two", other))]
    other.close()


def test_one_sign_in_works_on_every_server_and_survives_restarts(servers, database):
    a, b = browser(servers[0]), browser(servers[1])
    state = begin(a)
    b.cookies.update(a.cookies)
    assert b.get("/callback", params={"state": state, "code": "Alice"}).headers["location"] == "/"
    old = dict(a.cookies)
    a.cookies.update(b.cookies)
    a.headers["X-Music-Session"] = a.get("/api/status").json()["session_tag"]
    b.headers["X-Music-Session"] = a.headers["X-Music-Session"]
    path = "/api/playlists"
    row = a.post(path, json=dict(title="Private", description="", tracks=[], saved=True)).json()
    assert b.get(path).json() == [row]
    assert b.get("/api/search?q=private").json()["playlists"][0]["id"] == row["id"]
    a.post(path, json={**row, "title": "Renamed"})
    assert b.get("/api/search?q=renamed").json()["playlists"][0]["id"] == row["id"]
    stranger = browser(servers[1])
    stranger.cookies.update(old)
    assert "expired" in stranger.get("/callback", params={"state": state, "code": "Eve"}).headers["location"]
    sign_in(stranger, "Bob")
    assert stranger.get(path).json() == []
    assert stranger.post(path, json=row).status_code == 404
    assert b.post("/api/logout").is_success
    assert a.get(path).status_code == 401
    assert stranger.get("/api/status").json()["user"]["id"] == "Bob"
    assert stranger.post("/api/guest").status_code == 403


def test_database_never_holds_a_readable_token_or_cookie(servers, database):
    a = browser(servers[0])
    begin(a)
    sign_in(a, "Alice")
    cookie = a.cookies["__Host-music_session"]
    with database.read() as db:
        rows = [str(tuple(r)) for t in ("sessions", "flows") for r in db.execute(f"SELECT * FROM {t}")]
    assert rows and not any("synthetic" in r or "Alice" in r or cookie in r for r in rows)


def test_expired_sessions_and_flows_are_refused(servers, database):
    a = browser(servers[0])
    state = begin(a)
    with database.read() as db:
        db.execute("UPDATE flows SET expires = 0")
    assert "expired" in a.get(f"/callback?state={state}&code=a").headers["location"]
    sign_in(a, "Alice")
    with database.read() as db:
        db.execute("UPDATE sessions SET expires = 0")
    assert a.get("/api/playlists").status_code == 401


def test_a_token_renewed_elsewhere_is_picked_up(database, servers, monkeypatch):
    sid = servers[0].state.registry.sign_in(
        {"id": "Alice"}, {"access_token": "old", "refresh_token": "r1", "expires_at": 0, "scope": ""})
    used = []

    def renew(url, data, timeout):
        used.append(data["refresh_token"])
        time.sleep(0.05)
        return httpx.Response(200, json={"access_token": "new", "refresh_token": "r2", "expires_in": 3600},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr("remi_music.spotify.auth.httpx.post", renew)
    for app in servers:
        app.state.registry.current(sid)

    def call(app):
        account = app.state.registry.current(sid).account
        client = SpotifyClient(account.app.state.services.auth.access_token, usage=app.state.registry.usage,
                               transport=httpx.MockTransport(lambda r: httpx.Response(
                                   200, json={"id": r.headers["authorization"]})))
        return client._request("GET", "/me")["id"]

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(call, servers)) == ["Bearer new"] * 2
    assert used == ["r1"]


def test_signing_out_is_not_undone_by_a_late_token(database, servers):
    registry = servers[0].state.registry
    sid = registry.sign_in({"id": "Alice"}, {"access_token": "a", "expires_at": 0})
    tokens = SessionTokens(database, Sealed(sid))
    registry.remove(sid)
    tokens.save({"access_token": "late", "expires_at": 0})
    assert tokens.load() is None and registry.current(sid) is None


def test_jobs_report_from_another_server(database):
    here, there = StoredJobs(database, "a"), StoredJobs(Postgres(URL), "a")
    step, go = threading.Event(), threading.Event()

    def work(job):
        job.update(0.4, "Halfway")
        step.set()
        assert go.wait(10)
        return {"n": 1}

    job = here.submit("sync", work)
    assert step.wait(10)
    assert there.get(job.id).to_json() | {"id": 0} == {
        "id": 0, "kind": "sync", "status": "running", "progress": 0.4, "message": "Halfway",
        "result": None, "error": None, "meta": {}}
    assert there.submit("sync", work).id == job.id
    assert StoredJobs(database, "b").get(job.id) is None
    go.set()
    here._sync.shutdown()
    done = there.get(job.id)
    assert (done.status, done.progress, done.result) == ("done", 1.0, {"n": 1})
    failed = here.submit("playlist", lambda job: 1 / 0)
    here._pool.shutdown()
    assert there.get(failed.id).status == "error" and "division" in there.get(failed.id).error
    assert there.submit("sync", lambda job: 1).id != job.id
    there._database.close()


def test_a_job_lost_with_its_server_ends_as_an_error(database):
    jobs = StoredJobs(database, "a")
    with database.read() as db:
        db.execute("INSERT INTO jobs VALUES ('x', 'a', 'sync', ?, 1, ?)",
                   (time.time() - JOB_LIMIT - 1, '{"id": "x", "kind": "sync", "status": "running"}'))
    assert jobs.get("x").status == "error"
    job = jobs.submit("sync", lambda job: 1)
    assert job.id != "x"
    jobs._sync.shutdown()


@pytest.fixture(autouse=True)
def _tables(database, settings):  # noqa: F811
    from remi_music.web.hosted import HostedRegistry

    HostedRegistry(settings, database)


def test_cooldown_and_counts_are_shared_by_every_server(database):
    one, two = SpotifyUsage(database=database), SpotifyUsage(database=database)
    with pytest.raises(ValueError), one.attempt():
        one.record("GET", "/me")
        one.block_until(time.time() + 60, "rate")
        raise ValueError
    with pytest.raises(SpotifyRateLimit), two.attempt():
        pytest.fail("ran during a cooldown")
    assert two.summary()["total"] == 1 and two.summary()["reason"] == "rate"
    one.block_until(time.time() + 5, "rate")
    assert two.summary()["retry_at"] > time.time() + 50
    two.pause_auto(100)
    two.pause_auto(1)
    assert one.auto_resume_at() > time.time() + 50


def test_only_one_spotify_request_runs_at_a_time(database):
    active, most = [], []

    def call(usage):
        with usage.attempt():
            active.append(1)
            most.append(len(active))
            time.sleep(0.03)
            active.pop()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(call, [SpotifyUsage(database=database) for _ in range(4)]))
    assert most == [1] * 4


def test_history_versions(database):
    one, two = History(database, "a"), History(database, "a")
    with pytest.raises(RuntimeError):
        one.load()
    taste = TasteProfile(spotify_owner="spotify:a")
    taste.add(Track("Fireworks", "Drake", "spotify:track:fw"), 2.0)
    one.save(taste)
    assert two.load().to_json() == taste.to_json()
    first = two.version()
    taste.add(Track("2AM", "Don Toliver"), 1.0)
    one.save(taste)
    assert two.version() > first and len(two.load().tracks) == 2
    assert History(database, "b").version() is None


def test_saved_mixes(database):
    store = PlaylistStore(database)
    track = {"key": "one", "name": "Song", "artist": "Artist"}
    kept = store.write("a", "Kept", "", [track], saved=True)
    rows = [store.write("a", f"Mix {n}", "", [track]) for n in range(52)]
    titles = [r["title"] for r in store.list_for("a")]
    assert len(titles) == 51 and titles[0] == "Mix 51" and titles[-1] == "Kept" and "Mix 1" not in titles
    assert store.list_for("b") == [] and store.list_for("a", kept["id"])[0]["title"] == "Kept"
    before = store.version("a")
    store.enrich("a", kept["id"], {"one": {"image_url": "cover"}})
    assert store.version("a") != before
    assert store.list_for("a", kept["id"])[0]["tracks"][0]["image_url"] == "cover"
    for snapshot in ("v1", "v2"):
        store.set_link("a", rows[-1]["id"], "sp", "url", snapshot)
    assert store.get_link("a", rows[-1]["id"]) == {"spotify_id": "sp", "url": "url", "snapshot": "v2"}
    assert store.get_link("b", rows[-1]["id"]) is None
    with pytest.raises(ValueError):
        store.set_link("b", rows[-1]["id"], "sp", "url", "v3")
    assert store.write("b", "Stolen", "", [], playlist_id=kept["id"]) is None


def test_preferences_comparisons_and_cache(database):
    feedback = Feedback(database)
    for name in ("One", "Two", "One"):
        feedback.choices("a", FeedbackIn(name=name, artist="Artist", less=True))
    assert [r["name"] for r in feedback.choices("a")] == ["Two", "One"]
    assert len(feedback.keys("a")) == 2 and not feedback.keys("b")
    assert len(feedback.choices("a", FeedbackIn(name="One", artist="Artist", less=False))) == 1

    evaluations = Evaluations(database)
    run = evaluations.create("a", {"prompt": "calm"}, "atlas", [{"key": "x"}], [{"key": "y"}])
    assert evaluations.replay("a", run["id"]) == {"prompt": "calm"}
    result = evaluations.vote("a", Vote(id=run["id"], winner="a", keep_a=[0], keep_b=[]))
    summary = evaluations.history("a")["summary"]
    assert result["summary"] == summary and summary["total"] == 1
    assert summary["baseline_wins"] + summary["variant_wins"] == 1 and summary["ties"] == 0
    assert evaluations.history("b")["summary"]["total"] == 0

    cache = SharedCache(database)
    for value in ([1], {"a": "50% \x00 ?"}):
        cache.set("k", value)
        assert SharedCache(database).get("k") == value
    assert cache.get("k", ttl=-1) is None and cache.get("missing") is None
    cache.set("none", None)
    assert cache.get_many(["k", "none", "missing"], ttl=60) == {"k": value, "none": None}
    assert cache.get_many([], ttl=60) == {} and cache.get_many(["k"], ttl=-1) == {}


def test_the_request_stays_open_until_its_job_is_done(servers, monkeypatch):
    def exchange(self, code, verifier):
        return self._store({"access_token": "synthetic:" + code, "scope": ""})

    monkeypatch.setattr(SpotifyAuth, "exchange", exchange)
    a, b = browser(servers[0]), browser(servers[1])
    sign_in(a, "Alice")
    b.cookies.update(a.cookies)
    body = {"tracks": [{"name": "Song", "artist": "Artist", "spotify_uri": "spotify:track:abc"}]}
    response = a.post("/api/play", json=body)
    assert response.is_success, response.text
    job_id = response.json()["job_id"]
    job = b.get("/api/jobs/" + job_id).json()
    assert job["status"] == "error" and "playback permission" in job["error"]
