from unittest.mock import Mock

import pytest

from remi_music.models import Intent, Track
from remi_music.web import scenes

from .test_feedback import setup  # noqa: F401


def test_search_direction_survives_store_and_does_not_leak_into_next_request(setup):  # noqa: F811
    client, services = setup
    pick = dict(name="One Dance", artist="Drake", deezer_id=10)
    body = dict(prompt="more mellow dancehall with Don Toliver, no Future", length=6,
                starter_tracks=[pick], has_direction=True, discovery=1)
    services.catalog.reference_neighbors = Mock(return_value=[Track("Island", "Outside")])
    submitted = client.post("/api/playlist", json=body)
    job = client.app.state.jobs.wait(submitted.json()["job_id"])
    assert job.status == "done", job.error
    intent = job.result["intent"]
    assert intent["reference_tracks"] == [{"name": "One Dance", "artist": "Drake"}]
    assert intent["seed_artists"] == ["Drake", "Don Toliver"]
    assert intent["genres"] == ["dancehall"] and "mellow" in intent["moods"]
    assert intent["exclude_artists"] == ["Future"]
    assert job.result["tracks"][0]["pinned"]
    assert any("reference" in t["sources"] for t in job.result["tracks"])
    row = client.get("/api/playlists").json()[0]
    saved = client.post("/api/playlists", json=dict(row, saved=True)).json()
    assert saved["has_direction"] and saved["starter_tracks"][0]["deezer_id"] == 10
    other = client.post("/api/intent", json={"prompt": body["prompt"]}).json()
    assert other["seed_artists"] == ["Don Toliver"] and not other["reference_tracks"]
    services.spotify.assert_not_called()


def test_typed_reference_is_not_a_pin(setup):  # noqa: F811
    client, services = setup
    services.catalog.search = Mock(return_value=([Track("One Dance", "Drake")], []))
    body = dict(prompt='like "One Dance" by Drake but more mellow', length=5, discovery=1)
    submitted = client.post("/api/playlist", json=body)
    job = client.app.state.jobs.wait(submitted.json()["job_id"])
    assert job.status == "done", job.error
    assert job.result["intent"]["reference_tracks"][0]["name"] == "One Dance"
    assert all(not t.get("pinned") and t["name"] != "One Dance" for t in job.result["tracks"])


@pytest.mark.parametrize(("top", "second", "expected"), [
    (0.45, 0.12, ["focus"]), (0.45, 0.44, []), (0.09, -0.2, []),
])
def test_semantic_match_requires_clear_evidence(monkeypatch, top, second, expected):
    scores = [top, top, second, second] + [-0.3] * (2 * len(scenes.SCENES) - 4)
    predict = Mock(return_value=scores)
    monkeypatch.setattr(scenes, "_scores", predict)
    intent = Intent(raw_prompt="Drake while finishing my assignment", seed_artists=["Drake"])
    scenes.enrich(intent)
    assert intent.moods == expected
    predict.assert_called_once_with("while finishing my assignment")
    for i in [Intent(raw_prompt="not for the library"), Intent(raw_prompt="Drake", seed_artists=["Drake"]),
              Intent(raw_prompt="something for the library", moods=["sad"])]:
        scenes.enrich(i)
    assert predict.call_count == 1
