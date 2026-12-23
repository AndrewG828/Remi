"""Requests that name an artist and more: next to a sound, songs of one kind, or just the name."""

from collections import Counter

import pytest

from remi_music.atlas import Atlas
from remi_music.match import Matcher
from remi_music.mix import build

from .sample import artist, sample_matcher, song

MATCHER = sample_matcher()
TABLE = MATCHER.atlas


def facets(prompt):
    return MATCHER.read(prompt).facets


def mix(prompt, n=8, matcher=MATCHER):
    return [c.track for c in build(matcher, matcher.request(matcher.read(prompt)), n, 1.0)]


def table(*rows):
    return Matcher(Atlas(rows))


@pytest.mark.parametrize("prompt", [
    "some Drake and 90s r&b", "90s r&b and some Drake", "k-pop with Drake and Adele",
    "Billie Eilish plus some jazz",
    "Beatles songs and 90s hits", "techno and Adele", "songs by Drake and k-pop", "Adele and other sad songs",
])
def test_an_artist_next_to_a_sound(prompt):
    assert facets(prompt).beside == 1 and MATCHER.request(MATCHER.read(prompt)).halves


@pytest.mark.parametrize("prompt", [
    "Drake r&b songs", "r&b by Drake", "Metallica with a disco feel", "sad Adele songs", "Drake and Adele",
    "music like Drake and 90s r&b", "k-pop but no Drake", "Drake",
])
def test_an_artist_and_what_kind_of_their_songs(prompt):
    assert not facets(prompt).beside


@pytest.mark.parametrize(("prompt", "least", "most"), [
    ("some Drake and k-pop", 3, 5), ("k-pop and some Drake", 3, 5),
    ("k-pop → add some Drake", 1, 3), ("Drake → add some k-pop", 5, 7),
])
def test_both_halves_are_in_the_mix(prompt, least, most):
    songs = mix(prompt)
    theirs = sum(t.artist == "Drake" for t in songs)
    assert len(songs) == 8 and least <= theirs <= most
    assert {t.artist for t in songs} - {"Drake"} <= {"BTS", "IU"}


def test_each_side_of_a_blend_has_its_own_limits():
    within = MATCHER.within(MATCHER.request(MATCHER.read("some Drake and 90s hits")))
    theirs = TABLE.owner == TABLE.artist("Drake")
    assert within[theirs].any() and not (TABLE.years[theirs] < 2000).any()
    assert {*(TABLE.years[within & ~theirs] // 10)} == {199}


@pytest.mark.parametrize(("prompt", "beside"), [
    ("k-pop → add some Drake", True), ("Drake → add some k-pop", True), ("k-pop → Drake", False),
    ("k-pop → more like Drake", False), ("k-pop → only Drake", False), ("Drake → k-pop instead", False),
])
def test_what_a_change_adds_comes_next_to_the_rest(prompt, beside):
    assert bool(facets(prompt).beside) == beside


def test_half_of_a_blend_can_be_left_out_again():
    songs = mix("some Drake and k-pop → no Drake")
    assert songs and "Drake" not in {t.artist for t in songs}


@pytest.mark.parametrize(("prompt", "named"), [
    ("80s rock", []), ("80s rock and pop", []), ("rock hits", []), ("songs by Rock", ["Rock"]),
    ("the band Rock", ["Rock"]), ("I love Rock", ["Rock"]),
])
def test_an_artist_named_like_a_style(prompt, named):
    rows = [artist(1, "Rock", genres="rock"), song(1, "One", 1985, "rock 9"),
            artist(2, "Pop Act"), song(2, "Two")]
    assert table(*rows).read(prompt).seed_artists == named


def ballads():
    """A metal band with three ballads, the songs least like their others."""
    return table(
        artist(1, "Iron Oxide", genres="metal"), artist(2, "Rust", genres="metal"),
        *(song(k, f"Loud {k}", 1990, "metal 9", "972", "angry,hype", "war", pop=90) for k in range(10, 40)),
        *(song(k, f"Quiet {k}", 1990, "metal 7,pop ballad 6", "232", "gentle,sad", "love", pop=30)
          for k in range(40, 43)),
        artist(3, "Soft Voice", genres="pop ballad"),
        *(song(k, f"Slow {k}", 1990, "pop ballad 9", "222", "gentle,sad", "love", pop=80)
          for k in range(50, 60)))


def test_an_artists_ballads_are_songs_of_theirs_that_fit():
    rows = ballads()
    owners = Counter(t.artist for t in mix("sad Rust songs", 3, rows))
    assert owners == {"Rust": 3}
    assert all(t.name.startswith("Quiet") for t in mix("slow sad Rust songs", 3, rows))


def test_a_style_asked_of_an_artist_keeps_to_their_songs_of_it():
    rows = table(
        artist(1, "Robots", genres="house"),
        *(song(k, f"House {k}", 1999, "house 9", "768", pop=90) for k in range(10, 40)),
        *(song(k, f"Disco {k}", 1999, "disco 9,house 5", "768", pop=20) for k in range(40, 46)))
    assert {t.name[:5] for t in mix("Robots disco songs", 5, rows)} == {"Disco"}


@pytest.mark.parametrize("prompt", ["Loud Act", "songs by Loud Act", "loud act playlist"])
def test_just_a_name_asks_for_their_best_known_songs(prompt):
    known = [(k, 99 - k, "rock 9", "855") for k in range(6)]
    odd = [(k, 50 - k, "folk 9", "222") for k in range(6, 40)]
    rows = table(artist(1, "Loud Act", genres="rock"),
                 *(song(k + 10, f"Song {k}", 1990, genre, sound, pop=pop)
                   for k, pop, genre, sound in known + odd))
    assert {t.name for t in mix(prompt, 6, rows)} == {f"Song {k}" for k in range(6)}
