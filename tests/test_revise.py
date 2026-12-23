"""The web flow for changing a mix, and what the page is told about a request and its songs."""

from datetime import date

import httpx
import pytest
from fastapi.testclient import TestClient

from remi_music.atlas import Atlas
from remi_music.deezer import Deezer
from remi_music.embed import HashingEmbedder
from remi_music.explain import fits, genre, heard, years
from remi_music.history import TasteProfile
from remi_music.intent import HeuristicIntentParser
from remi_music.match import Matcher
from remi_music.mix import build
from remi_music.web.app import create_app
from remi_music.web.jobs import JobManager
from remi_music.web.services import Services

from .sample import artist, sample_matcher, song

NOW = date.today().year


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("REMI_HOME", str(tmp_path))
    monkeypatch.delenv("REMI_ENGINE", raising=False)
    monkeypatch.delenv("REMI_ATLAS", raising=False)
    calls = []

    def catalog(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json={"data": []})

    def spotify():
        raise AssertionError("Making or changing a mix never needs Spotify")

    deezer = Deezer(transport=httpx.MockTransport(catalog), min_interval=0)
    services = Services(
        catalog=deezer, load_taste=TasteProfile, save_taste=lambda p: None, spotify=spotify,
        parser=HeuristicIntentParser(deezer.artist_exists), embedder_factory=HashingEmbedder,
        logged_in=lambda: False, matcher=sample_matcher,
    )
    jobs = JobManager()
    client = TestClient(create_app(services, jobs, static_dir=None))

    def run(path, body, status="done"):
        job_id = client.post(path, json=body).json()["job_id"]
        jobs.wait(job_id)
        job = client.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == status, job
        return job["result"] if status == "done" else job["error"]

    run.catalog_calls = calls
    return run


PROMPT = "pop songs for a rainy day"


def test_a_change_keeps_pins_and_what_still_fits(app):
    mix = app("/api/playlist", {"prompt": PROMPT, "length": 10, "discovery": 1})
    songs = mix["tracks"]
    songs[2]["pinned"] = True
    artist = next(t["artist"] for t in songs if t["artist"] != songs[2]["artist"])
    out = app("/api/refresh", {"tracks": songs, "prompt": PROMPT, "change": f"no {artist}", "discovery": 1})
    assert out["prompt"] == f"{PROMPT} → no {artist}"
    assert {"kind": "skip", "label": "Skip", "value": artist} in out["intent"]["heard"]
    assert len(out["tracks"]) == 10 and out["tracks"][2]["key"] == songs[2]["key"]
    assert out["tracks"][2]["pinned"] and artist not in {t["artist"] for t in out["tracks"]}
    before = {t["key"] for t in songs if t["artist"] != artist}
    assert len(before & {t["key"] for t in out["tracks"]}) >= 0.6 * len(before)

    again = app("/api/refresh", {"tracks": out["tracks"], "prompt": out["prompt"], "change": "make it longer",
                                 "discovery": 1})
    assert len(again["tracks"]) > 10 and again["prompt"].count("→") == 2
    assert artist not in {t["artist"] for t in again["tracks"]}


@pytest.mark.parametrize(("change", "message"), [
    ("blorp", "couldn't tell what to change"),
    ("songs from 1823", "Nothing matches|couldn't tell"),
    ("x" * 199, "couldn't tell"),
])
def test_a_change_that_cannot_be_made_says_so(app, change, message):
    songs = app("/api/playlist", {"prompt": PROMPT, "length": 5, "discovery": 1})["tracks"]
    error = app("/api/refresh", {"tracks": songs, "prompt": PROMPT, "change": change}, "error")
    assert any(part in error for part in message.split("|"))


def test_a_change_that_every_song_fits_is_remembered(app):
    mix = app("/api/playlist", {"prompt": PROMPT, "length": 10, "discovery": 1})["tracks"]
    assert "Metallica" not in {t["artist"] for t in mix}
    kept = app("/api/refresh", {"prompt": PROMPT, "change": "no Metallica", "tracks": mix, "discovery": 1})
    same = [new["key"] == old["key"] for new, old in zip(kept["tracks"], mix, strict=True)]
    assert sum(same) >= 9
    assert {"kind": "skip", "label": "Skip", "value": "Metallica"} in kept["intent"]["heard"]


def test_other_songs_for_the_same_request(app):
    mix = app("/api/playlist", {"prompt": PROMPT, "length": 8, "discovery": 1})["tracks"]
    mix[0]["pinned"] = True
    out = app("/api/refresh", {"tracks": mix, "prompt": PROMPT, "change": "surprise me", "discovery": 1})
    assert "prompt" not in out and out["tracks"][0]["key"] == mix[0]["key"]
    assert not {t["key"] for t in mix[1:]} & {t["key"] for t in out["tracks"][1:]}


def test_too_many_changes(app):
    songs = app("/api/playlist", {"prompt": PROMPT, "length": 5, "discovery": 1})["tracks"]
    error = app("/api/refresh", {"tracks": songs, "prompt": "pop " * 125, "change": "more upbeat"}, "error")
    assert "Start a new one" in error


def test_the_title_is_the_request_without_its_changes(app):
    mix = app("/api/playlist", {"prompt": f"{PROMPT} → more upbeat", "length": 5, "discovery": 1})
    assert mix["intent"]["raw_prompt"].endswith("more upbeat")
    assert mix["playlist_id"]


def test_songs_say_why_they_fit(app):
    mix = app("/api/playlist", {"prompt": PROMPT, "length": 8, "discovery": 1})
    assert all(t["fits"] for t in mix["tracks"])
    labels = [h["label"] for h in mix["intent"]["heard"]]
    assert labels[0] == "Genre" and "For" in labels


def test_heard_covers_every_kind_of_detail():
    matcher = sample_matcher()
    i = matcher.read("90s hip hop and modern pop like Adele for a road trip, no explicit songs, 2 hours, "
                     "songs under 4 minutes, builds up, no ballads, nothing by Drake")
    said = {(h["label"], h["value"]) for h in heard(i)}
    assert {("Like", "Adele"), ("For", "road trip"), ("Skip", "explicit songs"), ("Lasts", "2 h"),
            ("Each song", "under 4 min"), ("Order", "builds up"), ("Skip", "ballads"),
            ("Skip", "Drake")} <= said
    assert {("Genre", "90s hip hop"), ("Genre", f"pop, {NOW - 11} to now")} <= said
    i = matcher.read("covers of Queen, but not Bohemian Rhapsody")
    said = {(h["label"], h["value"]) for h in heard(i)}
    assert {("Only", "Covers of Queen"), ("Skip", "Bohemian Rhapsody")} <= said
    for tempo, text in (((165, 175), "around 170 bpm"), ((120, 128), "120–128 bpm"),
                        ((0, 80), "under 80 bpm"), ((140, 400), "over 140 bpm")):
        i.facets.tempo = tempo
        assert ("Tempo", text) in {(h["label"], h["value"]) for h in heard(i)}


@pytest.mark.parametrize(("era", "text"), [
    ((1980, 1989), "1980s"), ((1900, 1999), "up to 1999"), ((2015, 2099), "2015 to now"),
    ((1995, 2004), "1995 to 2004"), ((1984, 1984), "1984"),
])
def test_years(era, text):
    assert years(era) == text


def test_fits_compares_to_the_artist_named():
    matcher = sample_matcher()
    r = matcher.request(matcher.read("songs like Phoebe Bridgers"))
    others = [c for c in build(matcher, r, 10) if c.track.artist != "Phoebe Bridgers"]
    assert any("close to Phoebe Bridgers" in fits(matcher, r, c.track) for c in others)


def test_a_listed_song_says_which_subject_it_is_for():
    rows = [artist(1, "Ann"), song(1, "Umbrella", about="devotion"), song(2, "Sun", about="devotion")]
    matcher = Matcher(Atlas(rows), ["about\train\t1\n"])
    r = matcher.request(matcher.read("songs about rain"))
    assert [fits(matcher, r, matcher.atlas.track(k)) for k in (0, 1)] == [["about rain"], []]


def test_a_mix_of_picked_artists_can_be_changed(app):
    starters = {"starter_artists": ["Billie Eilish", "Clairo"], "has_direction": False}
    body = {"prompt": "Billie Eilish and Clairo vibes", "length": 6, "discovery": 1, **starters}
    mix = app("/api/playlist", body)
    assert {t["artist"] for t in mix["tracks"]} <= {"Billie Eilish", "Clairo"}
    out = app("/api/refresh", {"tracks": mix["tracks"], "prompt": body["prompt"], "change": "no Clairo",
                               "discovery": 1, **starters})
    assert out["tracks"] and "Clairo" not in {t["artist"] for t in out["tracks"]}
    assert out["intent"]["seed_artists"] == ["Billie Eilish"]


def test_labels_are_written_the_way_people_write_them():
    names = [genre(x) for x in ("90s rnb", "k-pop ballads", "k-rnb", "uk garage", "indie rock", "trip hop")]
    assert names == ["90s R&B", "K-pop ballads", "K-R&B", "UK garage", "indie rock", "trip hop"]
    m = sample_matcher()
    asked = m.request(m.read("rainy day r&b"))
    reasons = {reason for k in range(len(m.atlas)) for reason in fits(m, asked, m.atlas.track(k))}
    assert "good for rainy days" in reasons and not any("rnb" in r for r in reasons)
