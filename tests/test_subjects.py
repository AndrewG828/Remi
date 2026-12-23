"""What songs are about: lists of subjects, two sides of one subject, and names for a subject."""

from collections import Counter

import pytest

from remi_music.atlas import Atlas
from remi_music.facets import read
from remi_music.match import Matcher
from remi_music.mix import Taste, build

from .sample import artist, song


def table(songs):
    """One song per artist, all alike except for what they're about."""
    rows = []
    for k, about in enumerate(songs, 1):
        rows += [artist(k, f"Artist {k}"), song(f"{k}0", f"Song {k}", about=about)]
    return Matcher(Atlas(rows))


def subjects(prompt, matcher, n):
    found = build(matcher, matcher.request(matcher.read(prompt)), n, 1.0, Taste(), catalog=None)
    return Counter(",".join(matcher.atlas.about[matcher.atlas.find(c.track)]) for c in found)


@pytest.mark.parametrize(("prompt", "asked", "apart"), [
    ("songs about love and war", {"love", "war"}, True),
    ("songs about rain, summer or winter", {"rain", "summer", "winter"}, True),
    ("songs about friendship, upbeat and fun", {"friendship"}, False),
    ("songs about dancing in the snow", {"dancing", "snow"}, False),
    ("songs about dancing in the rain", {"dancing in the rain"}, False),
    ("songs about leaving a small town", {"getting out of this town"}, False),
    ("songs about family", {"family"}, False),
])
def test_which_subjects_are_named(prompt, asked, apart):
    facets = read(prompt)[0]
    assert set(facets.topics) == asked and facets.apart == apart


def test_separate_subjects_share_the_mix():
    songs = table(["love"] * 40 + ["war"] * 20)
    assert subjects("songs about love and war", songs, 10) == {"love": 5, "war": 5}


def test_a_song_about_both_sides_of_a_subject_comes_first():
    songs = table(["dancing"] * 20 + ["snow"] * 20 + ["dancing,snow"] * 4)
    assert subjects("songs about dancing in the snow", songs, 4) == {"dancing,snow": 4}
    more = subjects("songs about dancing in the snow", songs, 20)
    assert more["dancing,snow"] == 4 and sum(more.values()) == 20


def test_any_name_for_a_subject_counts_as_that_subject():
    songs = table(["moving away"] * 6 + ["dancing"] * 20)
    assert subjects("songs about leaving", songs, 6) == {"moving away": 6}


def bands():
    rows = []
    for k, name in enumerate(("The Doors", "Boston", "Queen"), 1):
        rows += [artist(k, name, 5_000_000, common="w"), song(f"{k}0", f"Song {k}")]
    return Matcher(Atlas(rows))


@pytest.mark.parametrize(("prompt", "subject", "band"), [
    ("songs about doors", "doors", None), ("the doors songs", None, "The Doors"),
    ("songs about boston", "boston", None), ("boston songs", None, "Boston"),
    ("songs about queens", "being a queen", None), ("every queen song", None, "Queen"),
])
def test_some_names_are_a_subject_only_after_about(prompt, subject, band):
    found = bands().read(prompt)
    assert list(found.facets.topics) == [subject] * bool(subject)
    assert found.seed_artists == [band] * bool(band)


@pytest.mark.parametrize(("prompt", "subject"), [
    ("songs about caring", "cars"), ("songs about rating", "rats"),
    ("songs about staring", "the stars"), ("songs about being hated", "hats"),
])
def test_a_verb_is_no_subject_that_only_looks_alike(prompt, subject):
    assert subject in read(f"songs about {subject}")[0].topics
    assert subject not in read(prompt)[0].topics


@pytest.mark.parametrize("prompt", [
    "old school acid house from the 80s and 90s", "best old school metal 70s 80s 90s",
])
def test_old_school_is_no_school(prompt):
    facets = read(prompt)[0]
    assert not facets.topics and not facets.words and facets.era[1] == 1999
