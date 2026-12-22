from unittest.mock import Mock

import httpx
import pytest

from remi_music.intent import LLMIntentParser
from remi_music.models import Intent, Track
from remi_music.web.prompt_match import recover

from .test_web import _no_trained_models, env  # noqa: F401


@pytest.mark.parametrize("prompt", [
    "Passionfruit", "make me a playlist like Passionfruit", "Drake - Passionfruit",
    "Passionfruit by Drake", "“Passionfruit” vibes", "Passionfruit Drake",
])
def test_song_lookup_uses_exact_title_or_credit(prompt):
    catalog = Mock()
    song = Track("Passionfruit", "Drake")
    catalog.search.return_value = ([Track("Unrelated", "Other"), song], [])
    intent = Intent(raw_prompt=prompt)
    assert recover(intent, catalog) == [song]
    assert intent.seed_artists == ["Drake"]
    catalog.search.assert_called_once()


def test_ambiguous_covers_do_not_become_a_guess():
    catalog = Mock()
    catalog.search.return_value = ([Track("Stay", "A"), Track("Stay", "B")], [])
    intent = Intent(raw_prompt="Stay")
    assert not recover(intent, catalog) and not intent.seed_artists
    catalog.match_theme.assert_not_called()


def test_one_typo_and_theme_confirmation():
    catalog = Mock()
    catalog.search.return_value = ([], [{"name": "Drake"}, {"name": "The Weeknd"}])
    typo = Intent(raw_prompt="Drkae vibes")
    recover(typo, catalog)
    assert typo.seed_artists == ["Drake"]
    scene = Intent(raw_prompt="make a playlist for rooftop sunsets")
    catalog.match_theme.return_value = "rooftop sunsets"
    recover(scene, catalog)
    assert scene.moods == ["rooftop sunsets"]
    catalog.match_theme.assert_called_once_with("rooftop sunsets")


def test_no_evidence_asks_instead_of_filling_from_history(env):  # noqa: F811
    client, jobs, *_ = env
    response = client.post("/api/playlist", json={"prompt": "qzzzfxxxx"})
    job = jobs.wait(response.json()["job_id"])
    assert job.status == "error" and job.meta["needs_match"]
    assert client.get("/api/playlists").json() == []


def test_parser_outage_keeps_artist_prompt_usable(env):  # noqa: F811
    client, jobs, *_ = env
    client.app.state.services.parser = LLMIntentParser(
        "synthetic", "https://mock.test", "fake", transport=httpx.MockTransport(
            lambda _: httpx.Response(503)))
    response = client.post("/api/playlist", json={"prompt": "Drake vibes"})
    job = jobs.wait(response.json()["job_id"])
    assert job.status == "done" and job.result["intent"]["seed_artists"] == ["Drake"]
