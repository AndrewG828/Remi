"""What songs are about: lists of subjects, two sides of one subject, and names for a subject."""

from collections import Counter

import pytest

from remi_music.atlas import Atlas
from remi_music.facets import read
from remi_music.match import Matcher
from remi_music.mix import Taste, build


def table(songs):
    """One song per artist, all alike except for what they're about."""
    rows = []
    for k, about in enumerate(songs, 1):
        rows.append(f"@{k}\tArtist {k}\t9000\ten\tm\tpop\t\t\t")
        rows.append(f"{k}0\tSong {k}\t2010\t80\tpop\t555\tcalm\t\t{about}\t3\t200\t{k}\t")
    return Matcher(Atlas(rows))


def subjects(prompt, matcher, n):
    found = build(matcher, matcher.request(matcher.read(prompt)), n, 1.0, Taste(), catalog=None)
    return Counter(",".join(matcher.atlas.about[matcher.atlas.find(c.track)]) for c in found)


@pytest.mark.parametrize(("prompt", "asked", "apart"), [
    ("songs about love and war", {"love", "protest"}, True),
    ("songs about rain, summer or winter", {"rain", "summer", "winter"}, True),
    ("songs about friendship, upbeat and fun", {"friendship"}, False),  # the rest is how they should sound
    ("songs about leaving a small town", {"leaving", "hometown"}, False),
    ("songs about family", {"family"}, False),
])
def test_which_subjects_are_named(prompt, asked, apart):
    facets = read(prompt)[0]
    assert set(facets.topics) == asked and facets.apart == apart


def test_separate_subjects_share_the_mix():
    songs = table(["love"] * 40 + ["war"] * 20)  # twice as many love songs
    assert subjects("songs about love and war", songs, 10) == {"love": 5, "war": 5}


def test_a_song_about_both_sides_of_a_subject_comes_first():
    songs = table(["leaving"] * 20 + ["small town"] * 20 + ["leaving,small town"] * 4)
    assert subjects("songs about leaving a small town", songs, 4) == {"leaving,small town": 4}
    more = subjects("songs about leaving a small town", songs, 20)
    assert more["leaving,small town"] == 4 and sum(more.values()) == 20


def test_any_name_for_a_subject_counts_as_that_subject():
    songs = table(["moving away"] * 6 + ["dancing"] * 20)
    assert subjects("songs about leaving", songs, 6) == {"moving away": 6}
