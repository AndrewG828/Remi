import httpx
import pytest
from fastapi.testclient import TestClient

from remi_music.deezer import Deezer
from remi_music.embed import HashingEmbedder
from remi_music.history import TasteProfile
from remi_music.intent import HeuristicIntentParser
from remi_music.models import Track
from remi_music.web import create_app
from remi_music.web.jobs import JobManager
from remi_music.web.services import Services

from .test_deezer import handler as deezer_handler


def _with_art(row: dict) -> dict:
    title = row["title"]
    return {**row, "id": abs(hash(title)) % 10**6, "preview": f"https://cdn.test/{title}.mp3",
            "album": {"cover_big": f"https://img.test/{title}.jpg"}}


def handler(req: httpx.Request) -> httpx.Response:
    path = req.url.path
    if path == "/search/track":
        q = req.url.params["q"].lower()
        if "fireworks" in q:
            return httpx.Response(200, json={"data": [_with_art(
                {"title": "Fireworks", "title_short": "Fireworks", "rank": 1, "artist": {"name": "Drake"}})]})
        return httpx.Response(200, json={"data": []})
    if path.startswith("/track/"):
        return httpx.Response(200, json={"id": 1, "preview": "https://cdn.test/fresh.mp3?exp=1"})
    resp = deezer_handler(req)
    data = resp.json()
    if isinstance(data, dict) and isinstance(data.get("data"), list) and path.endswith(("/top", "/tracks")):
        data["data"] = [_with_art(r) for r in data["data"]]
        return httpx.Response(200, json=data)
    return resp


class FakeSpotify:
    def cover_art(self, name, artist):
        return "https://img.test/spotify.jpg"

    def __init__(self):
        self.created = []

    def me(self):
        return {"id": "andrew", "display_name": "Andrew", "images": []}

    def find_track(self, name, artist):
        return None if name == "Nope" else f"spotify:track:{name}"

    def find_tracks(self, songs):
        return (self.find_track(*song) for song in songs)

    def create_playlist(self, name, description="", public=False):
        self.created.append((name, public))
        return {"id": "p1", "external_urls": {"spotify": "https://open.spotify.com/playlist/p1"}}

    def add_items(self, playlist_id, uris):
        self.added = uris

    def top_tracks(self, r):
        return [Track("Passionfruit", "Drake", "spotify:track:pf")]

    def top_artists(self, r):
        return ["Drake", "Don Toliver"]

    def recently_played(self):
        return [(Track("2AM", "Don Toliver"), "2026-12-01T00:00:00Z")]

    def saved_tracks(self):
        return []

    def saved_pages(self):
        yield self.saved_tracks()


@pytest.fixture(autouse=True)
def _no_trained_models(tmp_path, monkeypatch):
    """Keep tests off the real ~/.remi models: an empty home means the heuristic engine."""
    monkeypatch.setenv("REMI_HOME", str(tmp_path))
    monkeypatch.delenv("REMI_ENGINE", raising=False)


@pytest.fixture
def env():
    catalog = Deezer(transport=httpx.MockTransport(handler), min_interval=0)
    taste = TasteProfile(spotify_owner="spotify:andrew")
    taste.add(Track("Fireworks", "Drake", "spotify:track:fw"), 2.0)
    taste.add(Track("2AM", "Don Toliver"), 1.0)
    store = {"taste": taste}
    sp = FakeSpotify()
    services = Services(
        catalog=catalog,
        load_taste=lambda: store["taste"],
        save_taste=lambda p: store.update(taste=p),
        spotify=lambda: sp,
        parser=HeuristicIntentParser(catalog.artist_exists),
        embedder_factory=HashingEmbedder,
        logged_in=lambda: True,
    )
    jobs = JobManager()
    client = TestClient(create_app(services, jobs, static_dir=None))
    return client, jobs, sp, store


def _run(env, path, body):
    client, jobs, *_ = env
    r = client.post(path, json=body)
    assert r.status_code == 200, r.text
    jobs.wait(r.json()["job_id"])
    job = client.get(f"/api/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "done", job
    return job["result"]


def test_auto_sync_due_once_across_tabs_and_manual_still_available(env, monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace

    from remi_music.web import sync_routes

    client, jobs, sp, _ = env
    services = client.app.state.services
    now = datetime(2026, 12, 21, 23, 59).timestamp()
    monkeypatch.setattr(sync_routes, "time", SimpleNamespace(time=lambda: now))
    services.history_mtime = lambda: datetime(2026, 12, 21, 7).timestamp()
    monkeypatch.setattr(sp, "me", lambda: pytest.fail("unexpected account request"))
    assert 59 < client.post("/api/sync/auto").json()["wait"] <= 60
    services._me = {"id": "andrew"}
    services.history_mtime = lambda: datetime(2026, 12, 21, 23, 59).timestamp()
    now = datetime(2026, 12, 22, 0, 1).timestamp()
    job = client.post("/api/sync/auto").json()["job_id"]
    assert jobs.wait(job).result["mode"] == "quick"
    assert client.post("/api/sync/auto").json()["wait"] == 23 * 3600 + 59 * 60
    now = datetime(2026, 12, 22, 19, 0).timestamp()
    assert client.post("/api/sync/auto").json() == {"wait": 5 * 3600}
    assert _run(env, "/api/sync", {"mode": "quick"})["mode"] == "quick"
    now = datetime(2026, 12, 29, 10).timestamp()
    catchup = client.post("/api/sync/auto").json()["job_id"]
    assert jobs.wait(catchup).result["mode"] == "quick"
    assert client.post("/api/sync/auto").json() == {"wait": 14 * 3600}


def test_auto_sync_never_bootstraps_or_crosses_accounts(env):
    client, _, _, store = env
    services = client.app.state.services
    services.history_mtime = lambda: 1
    assert "job_id" not in client.post("/api/sync/auto").json()
    assert services.cached_account() is None
    services._me = {"id": "andrew"}
    store["taste"].spotify_owner = "spotify:other"
    assert "job_id" not in client.post("/api/sync/auto").json()
    store["taste"] = TasteProfile()
    assert "job_id" not in client.post("/api/sync/auto").json()
    services.logged_in = lambda: False
    assert "job_id" not in client.post("/api/sync/auto").json()


def test_auto_sync_respects_cooldown_before_account_lookup(env, monkeypatch):
    import time

    from remi_music.spotify.usage import SpotifyUsage

    client, jobs, sp, _ = env
    services = client.app.state.services
    services.history_mtime = lambda: 1
    services.usage = SpotifyUsage()
    services.usage.block_until(time.time() + 3600, "quota")
    monkeypatch.setattr(sp, "me", lambda: pytest.fail("unexpected account request"))
    guarded = TestClient(create_app(services, jobs, static_dir=None))
    assert 3590 < guarded.post("/api/sync/auto").json()["wait"] <= 3600
    services._me = {"id": "andrew"}
    services.usage.pause_auto(7200)
    assert 7190 < guarded.post("/api/sync/auto").json()["wait"] <= 7200


def test_status_reports_engine_user_and_profile(env):
    s = env[0].get("/api/status").json()
    assert s["engine"] == "heuristic"
    assert s["user"]["name"] == "Andrew"
    assert s["profile"]["tracks"] == 2 and s["logged_in"] is True


def test_intent_echo_with_overrides(env):
    i = env[0].post("/api/intent", json={"prompt": "drake late night", "length": 12,
                                         "discovery": 0.9}).json()
    assert i["seed_artists"] == ["Drake"] and "late night" in i["moods"]
    assert i["length"] == 12 and i["discovery"] == 0.9


def test_playlist_job_returns_tracks_with_art_and_breakdown(env):
    res = _run(env, "/api/playlist", {"prompt": "Don Toliver late night", "length": 5})
    assert res["intent"]["seed_artists"] == ["Don Toliver"]
    tracks = res["tracks"]
    assert tracks and all(t["image_url"] for t in tracks)
    fw = next(t for t in tracks if t["name"] == "Fireworks")
    assert fw["known"] is True and fw["has_preview"]
    assert abs(sum(fw["contributions"].values()) - fw["score"]) < 0.01


def test_a_playlist_is_named_after_the_whole_first_request(env):
    second_thought = "Drake, no wait, SZA"
    for prompt, title in [(second_thought, second_thought), ("Drake vibes → more upbeat", "Drake vibes")]:
        key = _run(env, "/api/playlist", {"prompt": prompt, "length": 5})["playlist_id"]
        assert next(p["title"] for p in env[0].get("/api/playlists").json() if p["id"] == key) == title


def test_recommend_job(env):
    client = env[0]
    _run(env, "/api/playlist", {"prompt": "Drake vibes"})
    before = client.get("/api/playlists").json()
    res = _run(env, "/api/recommend", {"n": 5})
    assert res["tracks"] and "playlist_id" not in res
    _run(env, "/api/recommend", {"n": 5})
    assert client.get("/api/playlists").json() == before


def test_sync_does_not_block_generation_or_start_twice(env, monkeypatch):
    from threading import Event

    client, jobs, sp, _ = env
    started, release = Event(), Event()

    def slow_saved():
        started.set()
        assert release.wait(8)
        return []

    monkeypatch.setattr(sp, "saved_tracks", slow_saved)
    sync_id = client.post("/api/sync").json()["job_id"]
    try:
        assert started.wait(3)
        assert client.post("/api/sync").json()["job_id"] == sync_id
        mix = client.post("/api/playlist", json={"prompt": "Drake vibes"}).json()
        assert jobs.wait(mix["job_id"], timeout=3).status == "done"
        assert jobs.get(sync_id).status == "running"
    finally:
        release.set()
    assert jobs.wait(sync_id).status == "done"


def test_artwork_does_not_delay_or_overwrite_edits(env, monkeypatch):
    from remi_music.models import Candidate

    engine = env[0].app.state.ranking

    client = env[0]
    calls = []
    catalog = client.app.state.services.catalog
    monkeypatch.setattr(catalog, "find_track", lambda *args: calls.append(args))
    monkeypatch.setattr(engine, "recommend", lambda *args, **kwargs: [Candidate(Track("First", "Artist")),
                                                           Candidate(Track("Second", "Artist"))])
    mix = _run(env, "/api/recommend", {"n": 5})
    assert not calls
    assert client.get("/api/playlists").json() == []
    row = client.post("/api/playlists", json=dict(title="For You", description="Discovery mix",
                      tracks=mix["tracks"], saved=True)).json()
    row["tracks"].reverse()
    row["tracks"][0]["pinned"] = True
    row.update(title="Renamed", saved=True)
    saved = client.post("/api/playlists", json=row).json()
    assert client.post("/api/artwork", json={"id": row["id"], "tracks": mix["tracks"]}).is_success
    updated = client.get("/api/playlists").json()[0]
    assert updated["updated"] == saved["updated"]
    assert updated["tracks"][0]["name"] == "Second" and updated["tracks"][0]["pinned"]
    assert updated["tracks"][0]["image_url"] and updated["title"] == "Renamed"


def test_refresh_reserves_the_pinned_slot(env, monkeypatch):
    from remi_music.models import Candidate

    engine = env[0].app.state.ranking

    def picks(cat, embedder, taste, intent, seeds, contains, *, pinned, exclude_keys, pool_key, less_keys,
              library):
        assert not less_keys
        assert len(pinned) == 1 and pinned[0].name == "Fireworks"
        assert len(exclude_keys) == 2 and pool_key == "spotify:andrew"
        assert intent.length == 2 and intent.discovery == 1
        return [Candidate(Track("A", "Drake")), Candidate(Track("B", "Drake"))]

    monkeypatch.setattr(engine, "playlist", picks)
    songs = [dict(key=t.key, name=t.name, artist=t.artist, pinned=t.name == "Fireworks")
             for t in [Track("Old", "Drake"), Track("Fireworks", "Drake"), Track("Old2", "Drake")]]
    result = _run(env, "/api/refresh", {"tracks": songs, "prompt": "Drake", "discovery": 0.67})
    assert [t["name"] for t in result["tracks"]] == ["A", "Fireworks", "B"]
    assert result["tracks"][1] == songs[1]


def test_local_playlists_round_trip(env, tmp_path):
    client, _, sp, _ = env
    mix = _run(env, "/api/playlist", {"prompt": "Don Toliver late night", "length": 5})
    picks = _run(env, "/api/playlist", {"prompt": "Drake vibes", "length": 5})
    assert (tmp_path / "playlists.sqlite3").is_file()
    response = client.get("/api/playlists")
    assert "no-store" in response.headers["cache-control"]
    newest, older = response.json()
    assert client.get("/api/playlists", params={"playlist_id": older["id"]}).json() == [older]
    for item, job in [(newest, picks), (older, mix)]:
        assert item["id"] == job["playlist_id"] and not item["saved"]
        assert item["tracks"] == job["tracks"]
    edited = dict(older, saved=True, title="Renamed", description="Edited",
                  tracks=older["tracks"][::-1])
    saved = client.post("/api/playlists", json=edited).json()
    assert saved == dict(edited, updated=saved["updated"])
    assert saved["updated"] >= newest["updated"]
    reopened = TestClient(create_app(client.app.state.services, static_dir=None))
    assert reopened.get("/api/playlists").json() == [saved, newest]
    assert not sp.created


def test_local_playlists_isolate_accounts_and_fail_closed(env):
    client, _, sp, _ = env
    services = client.app.state.services
    path = "/api/playlists"
    body = {"title": "A", "description": "", "tracks": [], "saved": True}
    first = client.post(path, json=body).json()
    services._me = {"id": "guest"}
    assert client.get(path).json() == []
    assert client.post(path, json=first).status_code == 404
    second = client.post(path, json=body).json()
    services.logged_in = lambda: False
    assert client.get(path).json() == []
    guest = client.post(path, json=body).json()
    services.logged_in = lambda: True
    assert client.get(path).json() == [second]
    services.forget_me()

    def offline():
        raise RuntimeError("unavailable")

    sp.me = offline
    assert client.get(path).status_code == 503
    assert client.post(path, json=guest).status_code == 503
    services._me = {"id": "andrew"}
    assert client.get(path).json() == [first]


@pytest.mark.parametrize("brand", ["The Music", "Remi"])
def test_legacy_automatic_for_you_is_hidden_but_saves_are_kept(env, brand):
    client = env[0]
    path = "/api/playlists"
    old = client.post(path, json=dict(title="For You", saved=False, tracks=[],
                      description=f"Picked from your listening history by {brand}")).json()
    assert client.get(path).json() == []
    saved = client.post(path, json=dict(old, saved=True)).json()
    assert client.get(path).json() == [saved]
    moved = client.post(path, json=dict(saved, saved=False)).json()
    assert client.get(path).json() == [moved]


def test_only_recent_playlists_expire(env):
    client = env[0]
    path = "/api/playlists"
    body = {"title": "Keep", "description": "", "tracks": [], "saved": True}
    saved = client.post(path, json=body).json()
    for n in range(51):
        client.post(path, json=dict(body, title=str(n), saved=False)).raise_for_status()
    items = client.get(path).json()
    assert items[-1] == saved
    assert [item["title"] for item in items[:-1]] == [str(n) for n in range(50, 0, -1)]
    moved = client.post(path, json=dict(saved, saved=False)).json()
    assert not moved["saved"] and moved["id"] == saved["id"]
    assert client.get(path).json() == [moved, *items[:49]]


def test_library_is_account_bound_and_filters_discovery(env, tmp_path):
    import json

    from remi_music.web.library import account_path

    client = env[0]
    services = client.app.state.services
    services.library_home = tmp_path
    folder = account_path(tmp_path, "andrew")
    folder.mkdir(parents=True)
    record = {"uri": "spotify:track:" + "a" * 22, "title": "Passionfruit", "artists": ["Drake"]}
    for file in ["saved.json", "tracks-long_term.json"]:
        (folder / file).write_text(json.dumps({"items": [record], "retrieved_at": "2026-12-21"}))
    rows = client.get("/api/library").json()["rows"]
    assert len(rows) == 1 and rows[0]["ranks"] == {"saved": 1, "tracks-long_term": 1}
    normal = _run(env, "/api/playlist", {"prompt": "Drake vibes"})
    assert next(t for t in normal["tracks"] if t["name"] == "Passionfruit")["known"]
    job = client.post("/api/playlist", json={"prompt": "Drake vibes", "discovery": 1}).json()
    assert "No matches" in env[1].wait(job["job_id"]).error
    services._me = {"id": "someone-else"}
    assert client.get("/api/library").json() is None
    services.logged_in = lambda: False
    assert client.get("/api/library").json() is None


def test_recommend_without_history_errors(env):
    client, jobs, _, store = env
    store["taste"] = TasteProfile()
    job_id = client.post("/api/recommend", json={"n": 5}).json()["job_id"]
    assert jobs.wait(job_id).status == "error"
    assert client.get("/api/playlists").json() == []


def test_save_matches_and_reports_missing(env):
    res = _run(env, "/api/save", {"name": "Late", "public": False, "tracks": [
        {"name": "Fireworks", "artist": "Drake", "spotify_uri": "spotify:track:fw"},
        {"name": "Nope", "artist": "Nobody"}]})
    assert res["url"].endswith("/p1") and res["saved"] == 1 and res["missing"] == ["Nope - Nobody"]
    assert env[2].added == ["spotify:track:fw"] and env[2].created == [("Late", False)]


def test_sync_updates_profile(env):
    res = _run(env, "/api/sync", {})
    assert res["mode"] == "quick"
    assert res["artists"] >= 2 and env[3]["taste"].knows(Track("2AM", "Don Toliver"))


def test_sync_modes_owner_and_empty_profile(env):
    client, _, _, store = env
    store["taste"] = TasteProfile()
    assert _run(env, "/api/sync", {})["mode"] == "full"
    assert store["taste"].spotify_owner == "spotify:andrew"
    assert _run(env, "/api/sync", {"mode": "quick"})["mode"] == "quick"
    assert _run(env, "/api/sync", {"mode": "full"})["mode"] == "full"
    store["taste"].spotify_owner = "spotify:other"
    assert _run(env, "/api/sync", {"mode": "quick"})["mode"] == "full"
    assert client.post("/api/sync", json={"mode": "typo"}).status_code == 422


def test_local_usage_panel_does_not_request_spotify(env, monkeypatch):
    client, _, sp, _ = env
    monkeypatch.setattr(sp, "me", lambda: pytest.fail("Local stats must not call Spotify"))
    response = client.get("/api/spotify-usage")
    assert response.json()["total"] == 0 and response.json()["retry_at"] is None
    assert "no-store" in response.headers["cache-control"]


def test_cached_account_quick_sync_two_requests_vs_full_pagination(env):
    """Deterministic end-to-end comparison, not a live Spotify quota estimate."""
    from remi_music.spotify import SpotifyClient
    from remi_music.spotify.usage import SpotifyUsage

    client, jobs, _, store = env
    services = client.app.state.services
    services._me = {"id": "andrew"}
    usage = SpotifyUsage()

    def respond(request):
        path = request.url.path
        if path.endswith("/me/tracks"):
            offset = int(request.url.params.get("offset", 0))
            rows = [{"track": {"name": f"Saved {i}", "uri": f"spotify:track:{i:022}",
                               "artists": [{"name": "Artist"}]}} for i in range(offset, offset + 50)]
            url = f"https://api.spotify.com/v1/me/tracks?offset={offset + 50}"
            return httpx.Response(200, json={"items": rows, "next": url if offset < 2450 else None})
        assert path.endswith(("/top/artists", "/top/tracks", "/recently-played"))
        return httpx.Response(200, json={"items": []})

    services.spotify = lambda: SpotifyClient(lambda: "test", usage=usage,
                                              transport=httpx.MockTransport(respond))
    services.usage = usage
    ctx = (TestClient(create_app(services, jobs, static_dir=None)), jobs)
    assert _run(ctx, "/api/sync", {"mode": "full"})["tracks"] == 2500
    assert ctx[0].get("/api/spotify-usage").json()["total"] == 57
    before = store["taste"].to_json()
    assert _run(ctx, "/api/sync", {})["mode"] == "quick"
    assert ctx[0].get("/api/spotify-usage").json()["total"] == 59
    assert store["taste"].to_json() == before


def test_exact_library_and_synced_matches_avoid_search(env, tmp_path, monkeypatch):
    import json

    from remi_music.web.library import account_path

    client, _, sp, store = env
    services = client.app.state.services
    services.library_home = tmp_path
    folder = account_path(tmp_path, "andrew")
    folder.mkdir(parents=True)
    a, b = ["spotify:track:" + ch * 22 for ch in "ab"]
    row = {"uri": a, "title": "Midnight", "artists": ["Example"]}
    (folder / "saved.json").write_text(json.dumps({"items": [row], "retrieved_at": "2026-12-21"}))
    store["taste"].spotify_owner = "spotify:andrew"
    store["taste"].add(Track("Night", "Example", b), 1)
    calls = []
    monkeypatch.setattr(sp, "find_track", lambda name, artist: calls.append(name))
    body = {"name": "Test", "tracks": [{"name": n, "artist": "Example"}
            for n in ["MIDNIGHT", "Night", "Midnight (Remix)", "Midnight (Remix)"]]}
    _run(env, "/api/save", body)
    assert calls == ["Midnight (Remix)"] and sp.added == [a, b]


def test_taste_view(env):
    t = env[0].get("/api/taste").json()
    assert t["artists"][0]["name"] == "Drake" and t["artists"][0]["weight"] == 1.0
    assert t["tracks"][0]["name"] == "Fireworks" and t["tracks"][0]["image_url"]
    assert t["genres"][0]["genre"] == "rap/hip hop"
    assert t["tracks"][0]["image_url"] == "https://img.test/Fireworks.jpg"
    assert t["tracks"][1]["image_url"] == "https://img.test/spotify.jpg"
    assert not t["tracks"][1]["has_preview"]


def test_artwork_failure_keeps_tracks(env, monkeypatch):
    def offline(*args):
        raise RuntimeError("offline")

    monkeypatch.setattr(env[2], "cover_art", offline)
    tracks = env[0].get("/api/taste").json()["tracks"]
    assert tracks[1]["name"] == "2AM" and not tracks[1]["image_url"]


def test_preview_redirects_to_fresh_url(env):
    r = env[0].get("/api/preview/123", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"].startswith("https://cdn.test/fresh")


def test_validation_and_unknown_job(env):
    assert env[0].post("/api/playlist", json={"prompt": ""}).status_code == 422
    assert env[0].get("/api/jobs/nope").status_code == 404


def test_status_caches_spotify_profile_errors_briefly(env):
    client, _, sp, _ = env
    services = client.app.state.services
    calls = []

    def broken_me():
        calls.append(1)
        raise RuntimeError("token revoked")

    sp.me = broken_me
    for _ in range(3):
        s = client.get("/api/status").json()
        assert s["user"] is None and s["user_error"] == "token revoked"
    assert len(calls) == 1
    services.forget_me()
    client.get("/api/status")
    assert len(calls) == 2


def test_taste_view_is_memoized_until_the_profile_changes(env):
    client, _, _, store = env
    services = client.app.state.services
    calls = []
    real = services.catalog.artist_tags
    services.catalog.artist_tags = lambda *a, **k: calls.append(a) or real(*a, **k)
    first = client.get("/api/taste").json()
    n = len(calls)
    assert n > 0 and client.get("/api/taste").json() == first and len(calls) == n
    store["taste"].add(Track("Wish", "Trippie Redd"), 1.0)
    assert client.get("/api/taste").json()["stats"]["tracks"] == 3 and len(calls) > n


def test_taste_view_is_ready_before_its_artwork(env):
    client, _, _, store = env
    catalog = client.app.state.services.catalog
    calls = []
    for name in ("artist_info", "artist_tags", "find_track"):
        real = getattr(catalog, name, None)
        if real:
            setattr(catalog, name, lambda *a, real=real, **k: calls.append(a) or real(*a, **k))
    ready = client.get("/api/taste?ready=true").json()
    assert not ready["complete"] and not calls
    full = client.get("/api/taste").json()
    assert full["complete"] and calls
    assert [t["key"] for t in ready["tracks"]] == [t["key"] for t in full["tracks"]]
    assert [a["name"] for a in ready["artists"]] == [a["name"] for a in full["artists"]]
    n = len(calls)
    store["taste"].add(Track("Fireworks", "Drake"), 1.0)
    again = client.get("/api/taste?ready=true&artists=23").json()
    assert again["complete"] and again["tracks"][0]["image_url"] and len(calls) == n


def test_taste_view_looks_up_only_what_failed(env, monkeypatch):
    client, _, spotify, _ = env
    real = spotify.cover_art

    def offline(*args):
        raise RuntimeError("offline")

    monkeypatch.setattr(spotify, "cover_art", offline)
    assert not client.get("/api/taste").json()["complete"]
    monkeypatch.setattr(spotify, "cover_art", real)
    monkeypatch.setattr(client.app.state.services.catalog, "artist_tags", offline)
    view = client.get("/api/taste").json()
    assert view["complete"] and view["genres"] and view["tracks"][1]["image_url"]


def test_contributions_include_learned_embedding():
    from remi_music.models import Candidate
    from remi_music.recommender import Weights
    from remi_music.web import engine

    c = Candidate(Track("No Pole", "Don Toliver"))
    c.features = {"vibe": 0.5, "seed": 1.0, "emb": 0.8, "taste": 0.2, "tag_hit": 0.0,
                  "pop": 0.0, "known": 0.0}
    w = Weights.with_model()
    c.score = w.vibe * 0.5 + w.seed + w.emb * 0.8 + w.taste * 0.2
    parts = engine.contributions(c, 0.5, True, w)
    assert parts["emb"] == round(w.emb * 0.8, 3)
    assert abs(parts["adjust"]) < 1e-6
