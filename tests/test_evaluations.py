from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from remi_music.embed import HashingEmbedder
from remi_music.intent import HeuristicIntentParser
from remi_music.web.app import create_app
from remi_music.web.evaluations import Evaluations, Vote
from remi_music.web.multiuser import create_shared_app

from .fakes import fake_catalog
from .test_feedback import setup  # noqa: F401
from .test_multiuser import LOCAL, enter_guest, local_browser, settings  # noqa: F401


def submit(client, body):
    response = client.post("/api/evals", json=body)
    assert response.status_code == 200, response.text
    job = client.app.state.jobs.wait(response.json()["job_id"])
    assert job.status == "done", job.error
    assert not job.meta
    return job.result


def test_blind_replay_after_restart_without_playlist_or_feedback_writes(setup):  # noqa: F811
    client, services = setup
    body = dict(prompt="late night", has_direction=True, discovery=1,
                starter_tracks=[{"artist": "Drake", "name": "Passionfruit"}])
    trial = submit(client, body)
    assert set(trial) == {"id", "a", "b", "prompt", "identical"}
    assert 0 < len(trial["a"]) == len(trial["b"]) <= 10
    for track in trial["a"] + trial["b"]:
        assert track["name"] != "Passionfruit"
        assert not {"score", "features", "sources", "contributions"} & track.keys()
    assert not client.get("/api/playlists").json()
    assert not client.get("/api/feedback").json()
    reopened = TestClient(create_app(services, static_dir=None))
    history = reopened.get("/api/evals").json()
    assert history["summary"]["total"] == 0
    assert history["recent"] == [dict(id=trial["id"], prompt="late night", winner=None)]
    rerun = submit(reopened, {"replay_id": trial["id"]})
    assert rerun["id"] != trial["id"]
    assert rerun["a"] in [trial["a"], trial["b"]]
    assert rerun["b"] in [trial["a"], trial["b"]]
    services.spotify.assert_not_called()


@pytest.mark.parametrize("swap", [0, 1])
def test_randomization_keep_counts_and_single_vote(tmp_path, monkeypatch, swap):
    monkeypatch.setattr("remi_music.web.evaluations.secrets.randbelow", lambda _: swap)
    store = Evaluations(tmp_path)
    a, b = [{"key": "x"}, {"key": "z"}], [{"key": "z"}, {"key": "y"}]
    trial = store.create("me", {"prompt": "mellow"}, "test", a, b)
    vote = Vote(id=trial["id"], winner="b" if swap else "a",
                keep_a=[0] if swap else [0, 1], keep_b=[0, 1] if swap else [0])
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(lambda _: store.vote("me", vote), range(2))
    assert first == second
    assert first["a_label"] == ("Song & mood" if swap else "Current")
    assert first["summary"] == dict(total=1, baseline_wins=1, variant_wins=0, ties=0,
                                    baseline_kept=2, variant_kept=1, tracks_per_side=2)
    assert store.history("me")["recent"][0]["winner"] == "Current"
    assert not store.history("other")["recent"]
    with pytest.raises(HTTPException) as error:
        store.vote("me", vote.model_copy(update={"winner": "tie"}))
    assert error.value.status_code == 409


def test_reject_inconsistent_or_invalid_ballots(setup):  # noqa: F811
    client, services = setup
    store = Evaluations(services.library_home)
    side = [{"key": "one"}]
    trial = store.create("spotify:one", {"prompt": "example"}, "test", side, side)
    vote = dict(id=trial["id"], winner="tie", keep_a=[0], keep_b=[0])
    for patch in [dict(keep_a=[1]), dict(keep_b=[]), dict(keep_a=[0, 0]), dict(keep_a=[-1]),
                  dict(winner="a"), dict(winner="baseline"), dict(keep_b=[True])]:
        assert client.post("/api/evals/vote", json=vote | patch).status_code == 422
    assert client.get("/api/evals").json()["summary"]["total"] == 0
    assert client.post("/api/evals/vote", json=vote).json()["summary"]["ties"] == 1
    services._me = {"id": "two"}
    assert client.post("/api/evals/vote", json=vote).status_code == 404
    assert client.post("/api/evals", json={"replay_id": trial["id"]}).status_code == 404


def test_guest_comparisons_private_during_cooldown(settings):  # noqa: F811
    app = create_shared_app(settings, LOCAL)
    a, b = local_browser(app), local_browser(app)
    registry = app.state.registry
    registry.usage.block_until(4_000_000_000, "rate")
    enter_guest(a)
    account = next(iter(registry.sessions.values())).account
    enter_guest(b)
    services = account.app.state.services
    services.catalog = fake_catalog()
    services.parser = HeuristicIntentParser(services.catalog.artist_exists)
    services._embedder = HashingEmbedder()
    body = dict(prompt="Drake vibes", discovery=1)
    job_id = a.post("/api/evals", json=body).json()["job_id"]
    trial = account.app.state.jobs.wait(job_id).result
    assert trial["a"] and trial["b"]
    assert b.get("/api/jobs/" + job_id).status_code == 404
    assert not b.get("/api/evals").json()["recent"]
    vote = dict(id=trial["id"], winner="tie", keep_a=[], keep_b=[])
    assert b.post("/api/evals/vote", json=vote).status_code == 404
    assert a.post("/api/evals/vote", json=vote).json()["summary"]["total"] == 1
    assert registry.usage.summary()["retry_at"] == 4_000_000_000
