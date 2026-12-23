"""Songs an expert would pick: reading the lists, which lists speak for a request, and what they change."""

import numpy as np
import pytest

from remi_music import picks, vocab
from remi_music.atlas import Atlas, load_atlas
from remi_music.facets import read
from remi_music.match import Matcher
from remi_music.mix import build
from remi_music.picks import ABOUT, ANY, MOMENT, SITUATIONS, Picks, near_styles
from remi_music.wording import moments, styles, topics

from .sample import artist, song

LISTS = ["# a note\n", "house\tdancing\t3,1,999\n", "house\tessentials\t2\n", "any\tworkout\t4\n",
         "pop\tworkout\t2,3\n", "1\t\t2,3\n", "4\t\t2,1\n", "@9\t\t3\n"]
ROWS = {1: 0, 2: 1, 3: 2, 4: 3}  # song id -> row in the atlas


def best(worth):
    """Rows that any list speaks for, best first."""
    return [int(i) for i in np.argsort(-worth, kind="stable") if worth[i] > 0]


@pytest.fixture
def lists():
    return Picks(LISTS, ROWS)


def test_lists_keep_their_order_and_skip_songs_the_table_lacks(lists):
    assert lists.songs("house", "dancing").tolist() == [2, 0] and [*lists.styles] == ["house", "pop"]
    assert not len(lists.songs("house", "wedding")) and not len(lists.songs("jazz"))
    dancing = lists.worth([("house", "dancing", 1.0)])
    assert best(dancing) == [2, 0] and dancing.max() == 1 and dancing[0] >= 0.7  # the last is a pick too
    both = lists.worth([("house", "dancing", 0.5), ("any", "workout", 1.0)])
    assert best(both) == [3, 2, 0]


def test_songs_that_only_come_close_are_worth_less():
    lists = Picks(["house\tdancing\t3,1|4,2\n", "1\t\t2|3,4\n", "house\tparty\t|4\n"], ROWS)
    assert lists.songs("house", "dancing").tolist() == [2, 0, 3, 1]
    dancing = lists.worth([("house", "dancing", 1.0)])
    assert best(dancing) == [2, 0, 3, 1] and dancing[0] >= 0.8 > 0.5 >= dancing[3]
    assert lists.beside(0, 1)[1] == 1 and lists.beside(0, 1)[2] <= 0.5
    assert best(lists.worth([("house", "party", 1.0)])) == [3]


@pytest.mark.parametrize(("prompt", "expected"), [
    ("house music", [1]),  # nothing about when, so its essentials
    ("house for dancing", [2, 0]),
    ("pop for the gym", [1, 2]),
    ("workout music", [3]),
    ("house for a funeral", []), ("jazz", []),
])
def test_the_lists_for_a_style_and_a_situation_answer_a_request(lists, prompt, expected):
    facets = read(prompt)[0]
    assert best(lists.suited(facets, near_styles(lists, facets))) == expected


def test_songs_like_a_song_are_on_its_list_or_share_one_with_it(lists):
    assert best(lists.beside(0, 1)) == [1, 2, 3]  # its own list, then the song that has it on its list
    assert sorted(best(lists.beside(2, 3))) == [0, 1]  # no list, but it's on that of song 1, next to song 2
    assert not lists.beside(3, 4)[3] and sorted(best(lists.beside(3, 4))) == [0, 1]
    assert lists.beside(0, 1)[1] > lists.beside(3, 4)[0]  # its own list says more than those of others
    assert lists.listed(1) and not lists.listed(3)


def test_a_wider_style_counts_less_and_an_era_adds_its_lists():
    lists = Picks([f"{style}\tessentials\t1\n" for style in ("pop", "dance pop", "90s", "80s")], ROWS)
    near = near_styles(lists, read("dance pop from the 90s")[0])
    assert near["dance pop"] == 1 and 0 < near["pop"] < 0.5 and 0 < near["90s"] < 0.5 and "80s" not in near
    assert near_styles(lists, read("songs from 1994 to 2003")[0])["90s"] == 1
    assert near_styles(lists, read("sad songs")[0]) == {ANY: 1.0}


def test_a_style_of_some_years_has_its_own_lists():
    styles = "rock", "80s rock", "80s pop", "yacht rock"
    lists = Picks([f"{style}\tessentials\t1\n" for style in styles], ROWS)
    near = near_styles(lists, read("80s rock")[0])
    assert near["80s rock"] == 1 and "80s pop" not in near and "yacht rock" not in near
    assert near_styles(lists, read("rock from 1984")[0])["80s rock"] == 1
    near = near_styles(lists, read("yacht rock")[0])
    assert near["yacht rock"] == 1 and near.get("rock", 0) < 0.5  # not any rock is yacht rock
    lists = Picks([f"{style}\tessentials\t1\n" for style in ("90s grunge", "90s rock", "90s metal")], ROWS)
    near = near_styles(lists, read("90s alternative")[0])  # alternative rock, grunge and post-grunge
    assert near["90s grunge"] == 1 and near["90s rock"] >= 0.8 and "90s metal" not in near


def table(*lists):
    """Pop songs that are all alike, and one jazz song."""
    rows = [row for k in range(1, 40) for row in (artist(k, f"Artist {k}"), song(k, f"Song {k}", 1980 + k))]
    rows += [artist(99, "Trio", genres="jazz"), song(99, "Jazz", genres="jazz 9")]
    return Matcher(Atlas(rows), lists)


def mix(matcher, prompt, n=10):
    return [c.track.name for c in build(matcher, matcher.request(matcher.read(prompt)), n)]


def test_picks_come_first_but_never_break_a_limit():
    matcher = table("pop\tessentials\t7,99,11,8\n", "any\tparty\t11,99\n", "5\t\t9,99\n", "@6\t\t11\n")
    assert {*mix(matcher, "pop", 3)} == {"Song 7", "Song 8", "Song 11"}
    assert "Jazz" not in mix(matcher, "pop", 40) and "Song 11" not in mix(matcher, "80s pop", 40)
    assert {"Song 7", "Song 8"} <= {*mix(matcher, "80s pop", 5)}
    assert "Song 11" in mix(matcher, "party music", 3)
    assert "Song 9" in mix(matcher, "songs like Song 5 by Artist 5", 3)
    assert "Song 11" in mix(matcher, "artists like Artist 6", 4)
    assert len(mix(table(), "pop", 10)) == 10  # without lists


def test_the_hits_dont_push_in_next_to_a_song():
    rows = [row for k in range(1, 40) for row in (
        artist(k, f"Artist {k}", fans=10 ** (k % 7)), song(k, f"Song {k}", 1990, pop=k % 7 * 14))]
    matcher = Matcher(Atlas(rows))
    fame = {f"Song {k}": k % 7 for k in range(1, 40)}
    average = sum(fame.values()) / len(fame)
    alike = mix(matcher, "songs like Song 5 by Artist 5", 8)
    assert sum(fame[name] for name in alike) / 8 < average
    assert sum(fame[name] for name in mix(matcher, "pop hits", 8)) / 8 > average


def test_songs_listed_for_a_subject_are_about_it():
    matcher = table("about\train\t7,30\n", "about\tdrinking\t8\n")
    assert not matcher.picks.styles  # a subject isn't a style
    assert {"Song 7", "Song 30"} <= {*mix(matcher, "songs about rain", 5)}
    assert "Song 8" not in mix(matcher, "pop, no songs about drinking", 40)
    assert "Song 8" in mix(matcher, "pop", 40)


def test_shipped_lists_are_for_styles_and_situations_a_request_can_have():
    atlas = load_atlas()
    songs, artists = {*map(str, atlas.ids.tolist())}, {f"@{a.id}" for a in atlas.artists}
    used = {name for weights in SITUATIONS.values() for name in weights}
    keys, rows = set(), [line.split("\t") for line in picks.lines() if not line.startswith("#")]
    for key, situation, listed in rows:
        found = [x for part in listed.split("|") for x in part.split(",") if x]
        assert found and len(found) == len({*found}) and {*found} <= songs, (key, situation)
        assert (key, situation) not in keys, (key, situation)
        keys.add((key, situation))
        if not situation:
            assert key in songs or key in artists, key
        elif key == ANY:
            assert situation in vocab.CUES or situation == "essentials", situation
        elif key == ABOUT:
            assert situation in topics(), situation
        elif key == MOMENT:
            assert situation in moments(), situation
        else:
            assert situation in used or situation == "essentials", situation
            decade, _, style = key.partition(" ")
            assert key in vocab.GENRES or key in styles().names or (
                decade[:-1].isdigit() and (not style or style in vocab.GENRES)), key
    assert len(rows) > 5000 and set(SITUATIONS) <= set(vocab.CUES)
