import threading
import time
from concurrent.futures import ThreadPoolExecutor
from email.utils import formatdate

import httpx
import pytest

from remi_music.spotify.client import SpotifyClient
from remi_music.spotify.usage import SpotifyRateLimit, SpotifyUsage


def _client(usage, handler, provider=lambda: "fake"):
    return SpotifyClient(provider, transport=httpx.MockTransport(handler), usage=usage)


def test_schema_reopen_preserves_counts_and_both_deadlines(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000)
    path = tmp_path / "usage.db"
    original = SpotifyUsage(path)
    original.record("GET", "/me")
    original.block_until(time.time() + 600, "rate")
    original.pause_auto(900)
    snapshot = original.summary()
    reopened = SpotifyUsage(path)
    assert reopened.summary() == snapshot
    assert reopened.auto_resume_at() == time.time() + 900
    with pytest.raises(SpotifyRateLimit), reopened.attempt():
        pytest.fail("cooldown was lost")


@pytest.mark.parametrize("status", [401, 403, 408, 500, 503, None])
def test_outage_stops_background_before_token_across_restart(tmp_path, status):
    path = tmp_path / "usage.db"

    def fail(request):
        if status is None:
            raise httpx.ConnectError("offline")
        return httpx.Response(status, headers={"Retry-After": "3600"})

    with pytest.raises((httpx.HTTPError, RuntimeError)):
        _client(SpotifyUsage(path), fail).me()
    usage = SpotifyUsage(path)
    assert usage.auto_resume_at() > time.time() + (899 if status is None else 3599)
    client = _client(usage, fail, lambda: pytest.fail("unexpected token request"))
    client.automatic = True
    with pytest.raises(RuntimeError, match="Automatic sync paused"):
        client.recently_played()
    assert usage.summary()["total"] == 1


def test_auto_sync_never_retries_short_rate_limit(monkeypatch):
    usage = SpotifyUsage()
    client = _client(usage, lambda _: httpx.Response(429, headers={"Retry-After": "2"}))
    client.automatic = True
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("unexpected retry"))
    with pytest.raises(SpotifyRateLimit):
        client.recently_played()
    assert usage.summary()["total"] == 1
    assert usage.auto_resume_at() > time.time() + 21599


@pytest.mark.parametrize("body", [
    {"reason": "QUOTA_EXCEEDED"},
    {"error": {"reason": "QUOTA_EXCEEDED", "status": 429}},
])
def test_quota_survives_restart_and_blocks_before_token(tmp_path, monkeypatch, body):
    path = tmp_path / "usage.sqlite3"
    now = 1_700_000_000
    monkeypatch.setattr(time, "time", lambda: now)
    client = _client(SpotifyUsage(path), lambda _: httpx.Response(
        429, headers={"Retry-After": "86321"}, json=body,
    ))
    with pytest.raises(SpotifyRateLimit, match="quota") as error:
        client.me()
    assert error.value.retry_at == now + 86321
    usage = SpotifyUsage(path)
    usage.block_until(now + 60, "unknown")  # a shorter seed can't replace a server deadline
    assert usage.summary() == {
        "day": "2023-11-14", "total": 1, "endpoints": [{"endpoint": "GET /me", "count": 1}],
        "retry_at": now + 86321, "reason": "quota",
    }
    now += 86320
    blocked = _client(usage, lambda _: pytest.fail("network"), lambda: pytest.fail("token"))
    with pytest.raises(SpotifyRateLimit, match="quota"):
        blocked.create_playlist("private")
    assert usage.summary()["total"] == 0  # counters reset at UTC midnight, not the cooldown
    now += 1
    assert usage.summary()["retry_at"] is usage.summary()["reason"] is None
    assert _client(usage, lambda _: httpx.Response(200, json={})).me() == {}


def test_daily_counts_include_retries_not_cache_hits_or_sensitive_fields(tmp_path, monkeypatch):
    path = tmp_path / "usage.sqlite3"
    usage = SpotifyUsage(path)
    now = 1_700_000_000
    monkeypatch.setattr(time, "time", lambda: now)

    def sleep(delay):
        nonlocal now
        assert delay == 3
        assert SpotifyUsage(path).summary()["retry_at"] == now + 3
        now += delay

    monkeypatch.setattr(time, "sleep", sleep)
    responses = iter([
        httpx.Response(429, headers={"Retry-After": "3"}),
        httpx.Response(200, json={"tracks": {"items": []}}),
        httpx.Response(200, json={"items": [], "next":
                                 "https://api.spotify.com/v1/playlists/private-id/items?offset=87654"}),
        httpx.Response(200, json={"items": []}),
        httpx.Response(200, json={"snapshot_id": "private-snapshot"}),
    ])
    client = _client(usage, lambda _: next(responses))
    for _ in range(2):
        assert client.find_track("private-title", "private-artist") is None
    assert list(client.playlist_items("private-id")) == []
    client.add_items("private-id", ["private-uri"])
    assert usage.summary() == {
        "day": "2023-11-14", "total": 5, "retry_at": None, "reason": None,
        "endpoints": [
            {"endpoint": "GET /playlists/{id}/items", "count": 2},
            {"endpoint": "GET /search", "count": 2},
            {"endpoint": "POST /playlists/{id}/items", "count": 1},
        ],
    }
    assert b"private" not in path.read_bytes() and b"offset" not in path.read_bytes()


def test_early_wakeup_does_not_skip_or_clear_deadline(monkeypatch):
    usage = SpotifyUsage()
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    client = _client(usage, lambda _: httpx.Response(429, headers={"Retry-After": "5"}))
    with pytest.raises(SpotifyRateLimit, match="rate limit"):
        client.me()
    assert usage.summary()["retry_at"] == 1_700_000_005
    assert usage.summary()["total"] == 1


def test_http_date_cooldown_does_not_replay_write(monkeypatch):
    usage = SpotifyUsage()
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000)
    header = formatdate(1_700_000_004, usegmt=True)
    client = _client(usage, lambda _: httpx.Response(429, headers={"Retry-After": header}))
    with pytest.raises(SpotifyRateLimit, match="4 seconds"):
        client.replace_items("private-id", ["private-uri"])
    assert usage.summary()["retry_at"] == 1_700_000_004
    assert usage.summary()["total"] == 1


def test_unclassified_429_uses_local_pause_without_retries(monkeypatch):
    usage = SpotifyUsage()
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000)
    client = _client(usage, lambda _: httpx.Response(429, headers={"Retry-After": "invalid"}))
    with pytest.raises(SpotifyRateLimit, match="requests paused"):
        client.me()
    assert usage.summary()["retry_at"] == 1_700_000_060
    assert usage.summary()["reason"] == "unknown"
    assert usage.summary()["total"] == 1


def test_failed_auth_does_not_count_as_web_api_call():
    usage = SpotifyUsage()

    def unavailable():
        raise RuntimeError("offline")

    with pytest.raises(RuntimeError, match="offline"):
        _client(usage, lambda _: pytest.fail("network"), unavailable).me()
    assert usage.summary()["total"] == 0


def test_simultaneous_clients_send_one_request_on_429(tmp_path):
    path = tmp_path / "usage.sqlite3"
    stores = [SpotifyUsage(path) for _ in range(2)]
    start = threading.Barrier(4)
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(429, headers={"Retry-After": "86400"})

    def run(i):
        client = _client(stores[i % 2], handler)
        start.wait(timeout=5)
        with pytest.raises(SpotifyRateLimit):
            client.me()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))
    assert calls == ["/v1/me"]
    assert stores[0].summary()["total"] == 1


def test_saved_pages_are_lazy_and_keep_page_order():
    calls = []

    def page(request):
        assert request.url.params["limit"] == "50"
        offset = int(request.url.params.get("offset", 0))
        calls.append(offset)
        return httpx.Response(200, json={
            "items": [{"track": {"name": str(i)}} for i in range(offset, offset + 50)],
            "next": None if offset else "https://api.spotify.com/v1/me/tracks?offset=50&limit=50",
            "total": 100,
        })

    client = _client(SpotifyUsage(), page)
    iterator = client.saved_pages()
    assert not calls
    assert [t.name for t in next(iterator)] == [str(i) for i in range(50)]
    assert calls == [0]
    assert [t.name for t in next(iterator)] == [str(i) for i in range(50, 100)]
    assert calls == [0, 50]
    assert len(client.saved_tracks(max_items=11)) == 11
    assert calls == [0, 50, 0]
