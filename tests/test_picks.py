"""Songs an expert would pick: reading the lists, which lists speak for a request, and what they change."""

import numpy as np
import pytest

from remi_music import picks, vocab
from remi_music.atlas import Atlas, load_atlas
from remi_music.facets import read
from remi_music.match import WEIGHTS, Matcher
from remi_music.mix import build
from remi_music.picks import ABOUT, ANY, MOMENT, SITUATIONS, Picks, near_styles
from remi_music.wording import moments, styles, topics

from .sample import artist, song

LISTS = ["# a note\n", "house\tdancing\t3,1,999\n", "house\tessentials\t2\n", "any\tworkout\t4\n",
         "pop\tworkout\t2,3\n", "1\t\t2,3\n", "4\t\t2,1\n", "@9\t\t3\n"]
ROWS = {1: 0, 2: 1, 3: 2, 4: 3}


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
    assert best(dancing) == [2, 0] and dancing.max() == 1 and dancing[0] >= 0.7
    both = lists.worth([("house", "dancing", 0.5), ("any", "workout", 1.0)])
    assert best(both) == [3, 2, 0]


def test_how_many_lists_a_song_is_on(lists):
    assert lists.times.tolist() == [2, 4, 4, 1]


def test_songs_that_only_come_close_are_worth_less():
    lists = Picks(["house\tdancing\t3,1|4,2\n", "1\t\t2|3,4\n", "house\tparty\t|4\n"], ROWS)
    assert lists.songs("house", "dancing").tolist() == [2, 0, 3, 1]
    dancing = lists.worth([("house", "dancing", 1.0)])
    assert best(dancing) == [2, 0, 3, 1] and dancing[0] >= 0.8 > 0.5 >= dancing[3]
    assert lists.beside(0, 1)[1] == 1 and lists.beside(0, 1)[2] <= 0.5
    assert best(lists.worth([("house", "party", 1.0)])) == [3]


@pytest.mark.parametrize(("prompt", "expected"), [
    ("house music", [1]),
    ("house for dancing", [2, 0]),
    ("pop for the gym", [1, 2]),
    ("workout music", [3]),
    ("house for a funeral", []), ("jazz", []),
])
def test_the_lists_for_a_style_and_a_situation_answer_a_request(lists, prompt, expected):
    facets = read(prompt)[0]
    assert best(lists.suited(facets, near_styles(lists, facets))) == expected


def test_songs_like_a_song_are_on_its_list_or_share_one_with_it(lists):
    assert best(lists.beside(0, 1)) == [1, 2, 3]
    assert sorted(best(lists.beside(2, 3))) == [0, 1]
    assert not lists.beside(3, 4)[3] and sorted(best(lists.beside(3, 4))) == [0, 1]
    assert lists.beside(0, 1)[1] > lists.beside(3, 4)[0]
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
    assert near["yacht rock"] == 1 and near.get("rock", 0) < 0.5
    lists = Picks([f"{style}\tessentials\t1\n" for style in ("90s grunge", "90s rock", "90s metal")], ROWS)
    near = near_styles(lists, read("90s alternative")[0])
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
    assert "Jazz" not in mix(matcher, "pop for a party", 40) and "Song 11" not in mix(matcher, "80s pop", 40)
    assert {"Song 7", "Song 8"} <= {*mix(matcher, "80s pop", 5)}
    assert "Song 11" in mix(matcher, "party music", 3)
    assert "Song 9" in mix(matcher, "songs like Song 5 by Artist 5", 3)
    assert "Song 11" in mix(matcher, "artists like Artist 6", 4)
    assert len(mix(table(), "pop", 10)) == 10


def test_a_list_vouches_for_the_style_of_a_song_whatever_its_labels():
    matcher = table("pop\tessentials\t7,99\n", "pop\tfalling asleep\t99\n", "any\tparty\t99\n")
    assert "Jazz" in mix(matcher, "pop", 40) and "Jazz" in mix(matcher, "pop to fall asleep to", 40)
    assert "Jazz" not in mix(matcher, "pop for a party", 40) and "Jazz" not in mix(matcher, "80s pop", 40)
    assert "Jazz" not in mix(matcher, "pop with a rock edge", 40)


def genre(matcher, prompt):
    """How much the style asked for adds to the score of each song, by title."""
    parts, _, _ = matcher.score(matcher.request(matcher.read(prompt)))
    return dict(zip(matcher.atlas.titles, parts["genre"].tolist(), strict=True))


def test_only_a_list_calling_it_the_style_counts_for_less_than_the_label():
    worth = genre(table("pop\tessentials\t99,7\n"), "pop")
    assert worth["Jazz"] == pytest.approx(0.7 * WEIGHTS["genre"]) and worth["Jazz"] < worth["Song 7"]


def test_a_dance_single_does_not_make_a_pop_star_a_house_act():
    rows = [artist(1, "Star"), song(1, "Club", genres="house 9"), *(song(k, f"Pop {k}") for k in range(2, 9)),
            artist(9, "Act", genres="house"), song(9, "Deep", genres="house 9")]
    worth = genre(Matcher(Atlas(rows)), "house")
    assert worth["Deep"] > worth["Club"] > worth["Pop 2"]


def test_an_everyday_situation_has_a_list_of_its_own():
    matcher = table("moment\tlong run\t7,30\n", "moment\tpainting the walls\t8,31\n")
    assert {"Song 7", "Song 30"} <= {*mix(matcher, "music for a long run", 4)}
    assert {"Song 8", "Song 31"} <= {*mix(matcher, "songs for painting my room", 4)}


def test_an_artists_songs_are_chosen_for_what_suits_the_occasion():
    letters = {situation: letter for letter, situation in picks.LETTERS.items()}
    rows = [artist(1, "Star"), *(song(k, f"Pop {k}", suits=letters["party"].upper() if k in (5, 6) else
                                      letters["sad"].upper() if k in (7, 8) else "") for k in range(1, 20))]
    matcher = Matcher(Atlas(rows))
    assert {*mix(matcher, "Star for a party", 2)} == {"Pop 5", "Pop 6"}
    assert {*mix(matcher, "sad Star songs", 2)} == {"Pop 7", "Pop 8"}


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
    assert not matcher.picks.styles
    assert {"Song 7", "Song 30"} <= {*mix(matcher, "songs about rain", 5)}
    assert "Song 8" not in mix(matcher, "pop, no songs about drinking", 40)
    assert "Song 8" in mix(matcher, "pop", 40)


def test_a_listed_song_comes_before_one_that_is_only_labelled():
    rows = [row for k in range(1, 40) for row in (
        artist(k, f"Artist {k}"), song(k, f"Song {k}", about="rain" if k > 8 else "love"))]
    matcher = Matcher(Atlas(rows), ["about\train\t1,2,3,4,5,6\n"])
    listed = {f"Song {k}" for k in range(1, 7)}
    assert {*mix(matcher, "songs about rain", 6)} == listed
    assert listed < {*mix(matcher, "songs about rain", 10)}


def test_with_two_subjects_a_listed_song_should_fit_the_other_too():
    rows = [row for k in range(1, 80) for row in (
        artist(k, f"Artist {k}"), song(k, f"Song {k}", about="loneliness" if k > 40 else "rain"))]
    matcher = Matcher(Atlas(rows), ["about\train\t1,2,3,4,50,51,52,53\n"])
    assert {*mix(matcher, "songs about loneliness in the rain", 4)} == {f"Song {k}" for k in range(50, 54)}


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
