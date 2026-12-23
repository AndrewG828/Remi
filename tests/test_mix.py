"""Playlists from the song table: limits, named artists, variety, Discovery, catalog calls, running order."""

import zlib
from collections import Counter
from dataclasses import replace
from itertools import pairwise
from math import ceil, floor

import httpx
import numpy as np
import pytest

from remi_music.atlas import Atlas
from remi_music.match import Matcher, Request
from remi_music.mix import Taste, _stages, build, in_place, pool
from remi_music.models import Ask, Facets, Track, norm

from .sample import artist, sample_matcher, song

MATCHER = sample_matcher()
TABLE = MATCHER.atlas
OPEN = ["sad songs", "workout music", "love songs", "songs for a road trip", ""]
GRUNGE_90S = {"Heart-Shaped Box", "Rape Me", "Dumb"}
UNKNOWN = {"Vela Quist": "Vela Quist"}.get
HALF = Taste(known=lambda t: zlib.crc32(t.key.encode()) % 2 == 0)


class Catalog:
    """Answers like the Deezer client and remembers what it was asked."""

    def __init__(self, songs=None, close=(), error=None):
        self.songs, self.close, self.error, self.calls = songs or {}, close, error, []

    def answer(self, call, rows):
        self.calls.append(call)
        if self.error:
            raise self.error
        return list(rows)

    def related(self, artist, limit=20):
        return self.answer(("related", artist), [(x, 900 + k) for k, x in enumerate(self.close[:limit])])

    similar_artists = related

    def artist_songs(self, artist, artist_id=None, *, clean=False, seasonal=False):
        return self.answer(("songs", artist, artist_id, clean, seasonal), self.songs.get(artist, []))


def mix(prompt, n=10, discovery=1.0, taste=None, *, matcher=MATCHER, find=None, catalog=None, **options):
    request = matcher.request(matcher.read(prompt, find), catalog)
    return build(matcher, request, n, discovery, taste, catalog=catalog, **options)


def names(songs):
    return {c.track.name for c in songs}


def artists(songs):
    return [c.track.artist for c in songs]


def tiny(**songs):
    """A table of 90s grunge: each artist's titles, with a featured artist after "|"."""
    rows = []
    for k, (name, titles) in enumerate(songs.items(), 1):
        rows.append(artist(k, name, genres="grunge"))
        rows += [song(f"{k}{x}", title, 1990 + x, "grunge 9", "644", "dark", "", guests=guest)
                 for x, (title, _, guest) in enumerate(t.partition("|") for t in titles)]
    return Matcher(Atlas(rows))


@pytest.mark.parametrize(("prompt", "fits", "wanted"), [
    ("songs from the 90s", lambda i: 1990 <= TABLE.years[i] <= 1999, {"Enter Sandman", *GRUNGE_90S}),
    ("Spanish songs", lambda i: TABLE.language[i] == "es", {"DtMF", "NUEVAYoL"}),
    ("party music, nothing in Spanish", lambda i: TABLE.language[i] != "es", {"Dynamite", "September"}),
    ("instrumental music", lambda i: TABLE.instrumental[i], {"Nocturne Op.9 - No.2", "A Love International"}),
    ("female vocals only", lambda i: TABLE.vocal[i] == "f", {"Skyfall", "Bags", "LILAC"}),
    ("songs with male vocals", lambda i: TABLE.vocal[i] == "m", {"Hurt", "Dumb", "One Dance"}),
    ("songs without swearing", lambda i: not TABLE.explicit[i], {"One Dance", "NUEVAYoL"}),
    ("songs under 3 minutes", lambda i: TABLE.seconds[i] <= 180, {"One Dance", "Kill Bill"}),
    ("songs over 5 minutes", lambda i: TABLE.seconds[i] >= 300, {"Let It Happen", "Bohemian Rhapsody"}),
    ("workout music, no metal", lambda i: "metal" not in str(TABLE.genre_names(i)), {"Don't Stop Me Now"}),
    ("chill music but no jazz", lambda i: not TABLE.has_genre("jazz")[i], {"Slow Burn"}),
    ("love songs, nothing sad", lambda i: TABLE.rated("sad")[i] < 6, {"Juna", "Snooze"}),
    ("songs like Bohemian Rhapsody", lambda i: "Bohemian" not in TABLE.titles[i], {"Don't Stop Me Now"}),
    ("family dinner on a winter night", lambda i: not TABLE.explicit[i], {"September"}),
    ("christmas songs", lambda i: TABLE.holiday[i], {"All I Want for Christmas Is You"}),
    *((nothing, lambda i: False, set()) for nothing in (
        "k-pop from the 80s", "instrumental reggaeton", "songs under 1 minute")),
])
def test_a_mix_only_has_what_was_asked_for(prompt, fits, wanted):
    """Asked for more songs than there are, it returns those that fit and doesn't pad them out."""
    everything = mix(prompt, 100)
    assert wanted <= names(everything)
    for songs in (everything, mix(prompt, 10, 0, HALF), mix(prompt, 25, 0.5, HALF)):
        rows = [TABLE.find(c.track) for c in songs]
        assert all(fits(i) and TABLE.holiday[i] == ("christmas" in prompt) for i in rows)


@pytest.mark.parametrize(("tempo", "fits"), [
    ((165, 175), {"Fast", "Half"}), ((0, 80), {"Slow", "Double", "Trap"}),
    ((160, 400), {"Fast", "Half"}), ((145, 155), {"Loud", "Double", "Trap"}),
])
def test_a_tempo_may_be_listed_at_half_or_twice_its_speed(tempo, fits):
    rows = [("Fast", 170, "pop 9", "855"), ("Half", 85, "pop 9", "855"), ("Calm", 85, "pop 9", "355"),
            ("Slow", 75, "pop 9", "355"), ("Double", 150, "pop 9", "355"), ("Loud", 150, "pop 9", "955"),
            ("Trap", 150, "trap 9,hip-hop 9", "655"), ("Unknown", "", "pop 9", "855")]
    table = Matcher(Atlas([row for k, (title, bpm, genres, sound) in enumerate(rows, 1) for row in (
        artist(k, f"Artist {k}"), song(k, title, genres=genres, sound=sound, tempo=bpm))]))
    request = table.request(replace(table.read("music"), facets=Facets(tempo=tempo)))
    assert {c.track.name for c in build(table, request, 9)} == fits


@pytest.mark.parametrize("prompt", ["rap but no Drake", "songs like Future but not Drake", "NO DRAKE PLEASE"])
def test_an_artist_left_out_is_gone_everywhere(prompt):
    songs = mix(prompt, 100)
    assert songs and "Drake" not in artists(songs) and "Life Is Good (feat. Drake)" not in names(songs)
    table = tiny(Drake=["Own Song"], Ann=["Drake Said", "Our Duet|Drake"], Bob=["Mandrake Root", "Hi"])
    assert names(mix("grunge but no Drake", matcher=table)) == {"Mandrake Root", "Hi"}


def test_a_singer_left_out_is_not_heard_with_their_group():
    table = Matcher(Atlas([
        artist(1, "Genesis", aka="+Phil Collins"), song(1, "Mama"), song(2, "Land of Confusion"),
        artist(2, "Phil Collins"), song(3, "Sussudio"), artist(3, "Ann"), song(4, "Hello")]))
    assert table.artist("Phil Collins") == 1
    assert names(mix("pop but no Phil Collins", matcher=table)) == {"Hello"}
    assert names(mix("pop but no Genesis", matcher=table)) == {"Hello", "Sussudio"}
    assert names(mix("Genesis but no Phil Collins", matcher=table)) == {"Mama", "Land of Confusion", "Hello"}


@pytest.mark.parametrize(("prompt", "play", "like", "songs", "banned"), [
    ("songs like Clairo", [], ["Clairo"], [], set()),
    ("songs like Skyfall by Adele", [], [], ["Skyfall"], set()),
    ("Queen and Adele but no Drake", ["Queen", "Adele"], [], [], {"drake"}),
])
def test_names_are_placed_in_the_table(prompt, play, like, songs, banned):
    r = MATCHER.request(MATCHER.read(prompt))
    assert [TABLE.artists[j].name for j in r.artists] == play and [TABLE.titles[i] for i in r.songs] == songs
    assert [TABLE.artists[j].name for j in r.like] == like and r.banned == banned and not r.guests


@pytest.mark.parametrize(("prompt", "better", "worse"), [
    ("sad songs", "when the party's over", "Let's Groove"), ("workout music", "Enter Sandman", "Slow Burn"),
    ("music to fall asleep to", "It Never Entered My Mind", "Victory Lap"), ("country", "Dry Spell", "Solo"),
    ("songs like Clairo", "Scott Street", "Am I Evil?"), ("songs like Enter Sandman", "Am I Evil?", "Bags"),
])
def test_a_better_fit_scores_higher(prompt, better, worse):
    score = pool(MATCHER, MATCHER.request(MATCHER.read(prompt)), Taste()).total
    assert score[TABLE.titles.index(better)] > score[TABLE.titles.index(worse)]


def test_a_christmas_song_everyone_knows_does_not_need_a_famous_singer():
    table = Matcher(Atlas([
        artist(1, "Star", 9_000_000), song(10, "Lesser", 1994, "holiday 9", marks="H3", pop=75),
        artist(2, "Ann", 900), song(20, "Carol", 1957, "holiday 9", marks="H3", pop=90)]))
    ranked = mix("christmas songs", matcher=table, loose=10)
    assert [c.track.name for c in ranked] == ["Carol", "Lesser"]


@pytest.mark.parametrize("prompt", ["sad songs", "Adele and Drake for a party", "like Clairo but no jazz"])
def test_the_parts_of_a_score_explain_all_of_it(prompt):
    taste = Taste(affinity=lambda artist: len(artist) / 20, songs=[Track("New", "Adele", listeners=9000)])
    for c in mix(prompt, 25, taste=taste):
        assert c.features and sum(c.features.values()) == pytest.approx(c.score, abs=1e-3)


def club(*others):
    """Twelve gentle folk songs by as many artists, and others: (title, year, genres, sound, feel, pop)."""
    rows = [row for k in range(1, 13) for row in (
        artist(k, f"Folk {k}", genres="folk"),
        song(k, f"Gentle {k}", 2010, "folk 6", "244", "calm", pop=50 + k))]
    for k, (title, *facts, pop) in enumerate(others, 20):
        rows += [artist(k, f"Other {k}", genres=facts[1].split()[0]), song(k, title, *facts, pop=pop)]
    return Matcher(Atlas(rows))


LOUD = ("Loud", 1979, "folk 9,metal 8", "965", "angry", 99)


def test_an_odd_song_loses_its_place_to_one_like_the_rest():
    table = club(LOUD)
    alone = pool(table, table.request(table.read("folk")), Taste()).total
    assert np.argmax(alone) == 12
    songs = mix("folk", 8, matcher=table)
    assert "Loud" not in names(songs) and all(c.features["together"] > 0 for c in songs)
    assert "Loud" in names(mix("folk", 13, matcher=table))


def test_both_halves_of_a_blend_keep_their_own_sound():
    loud = [(f"Loud {k}", 2010, "metal 9", "965", "angry", 50 + k) for k in range(8)]
    songs = mix("half folk and half metal", 8, matcher=club(*loud))
    assert Counter(c.track.name.split()[0] for c in songs) == {"Gentle": 4, "Loud": 4}
    assert all(c.features["together"] > 0 for c in songs)


def test_pinned_songs_set_the_tone():
    old = [(f"Old {k}", 1965, "folk 9", "644", "nostalgic", 55 + k) for k in range(8)]
    table = club(*old)
    pinned = [table.atlas.track(i) for i in range(12, 16)]
    before, after = (mix("folk", 6, matcher=table, pinned=pins) for pins in ((), pinned))
    count = [sum(n.startswith("Old") for n in names(songs)) for songs in (before, after)]
    assert count[1] > count[0] or count[1] == 4


def test_songs_the_table_lacks_are_as_welcome_as_their_artists_others():
    mine = Taste(songs=[Track("Unheard", name, listeners=900_000) for name in ("Folk 12", "Other 20")])
    songs = {c.track.artist: c.features["together"] for c in mix("folk", 15, taste=mine, matcher=club(LOUD))
             if c.track.name == "Unheard"}
    assert songs["Folk 12"] > 0 > songs["Other 20"]


def test_a_shortlist_is_not_narrowed_down():
    assert not any("together" in c.features for c in mix("folk", 13, matcher=club(LOUD), loose=5))


@pytest.mark.parametrize(("prompt", "asked"), [
    ("Drake for a run", {"Drake"}), ("some adele and sza", {"Adele", "SZA"}),
    ("Metallica and Nirvana to work out to", {"Metallica", "Nirvana"}),
    ("Adele, SZA and Drake", {"Adele", "SZA", "Drake"}),
])
def test_named_artists_open_the_mix_and_share_it(prompt, asked):
    by = artists(mix(prompt, 6))
    assert Counter(by) == dict.fromkeys(asked, 6 // len(asked))
    assert len(asked) == 1 or all(a != b for a, b in pairwise(by))
    longer = artists(mix(prompt, 25))
    assert len(longer) == 25 and longer[0] in asked and asked < set(longer)


@pytest.mark.parametrize("n", [6, 10, 25])
@pytest.mark.parametrize(("prompt", "artist", "close"), [
    ("songs like Clairo", "Clairo", {"Billie Eilish", "Phoebe Bridgers", "Frank Ocean"}),
    ("similar to Metallica", "Metallica", {"Nirvana"}), ("songs like Skyfall by Adele", "Adele", set()),
])
def test_like_an_artist_is_mostly_other_artists(prompt, artist, close, n):
    by = Counter(artists(mix(prompt, n)))
    assert by.total() == n and by[artist] < n / 2 and close <= set(by)


@pytest.mark.parametrize("n", [1, 5, 10, 25])
@pytest.mark.parametrize("prompt", OPEN)
def test_an_open_request_gets_its_length_from_many_artists(prompt, n):
    by = artists(songs := mix(prompt, n))
    assert len(by) == len(names(songs)) == n and max(Counter(by).values()) <= ceil(n / 5)
    assert all(a != b for a, b in pairwise(by))


def test_both_halves_of_a_blend_get_their_share():
    assert Counter(artists(mix("jazz and metal", 6))) == {"Miles Davis": 3, "Metallica": 3}
    loud = {"Metallica", "Nirvana", "Queen", "The Beatles"}
    assert 4 <= sum(artist in loud for artist in artists(mix("songs like Clairo and Metallica"))) <= 6


def test_the_same_song_is_only_there_once():
    table = tiny(Ann=["Our Duet|Bob", "Old Hit", "Old Hit (Remastered)"], Bob=["Our Duet|Ann", "New"])
    library = [Track("Old Hit [Deluxe Edition]", "Ann"), Track("Our Duet (feat. Bob)", "Ann")]
    for prompt, extra in (("90s grunge", ["old hit"]), ("songs like Old Hit by Ann", [])):
        for taste in (Taste(), Taste(songs=library)):
            titles = [c.track.key.split("::")[1] for c in mix(prompt, matcher=table, taste=taste)]
            assert sorted(titles) == ["new", *extra, "our duet"]


@pytest.mark.parametrize("title", ["LK (Carol Carolina Bela)", "LK [Edit]", "LK"])
def test_a_song_is_the_same_under_a_part_of_the_name(title):
    table = tiny(**{"DJ Ann & Bob": ["LK"], "DJ Ann": [title], "Cleo": ["LK (Blue)", "Other"]})
    songs = names(mix("90s grunge", matcher=table))
    assert sum(name in ("LK", title) for name in songs) == 1 and {"LK (Blue)", "Other"} <= {*songs}


def test_two_songs_at_most_share_a_title():
    rows = []
    for k in range(20):
        rows += [artist(k, f"Artist {k}"), song(k, "Photograph" if k % 4 else f"Song {k}", 1980 + 2 * k)]
    titles = Counter(c.track.name for c in mix("pop", 10, matcher=Matcher(Atlas(rows))))
    assert titles.total() == 7 and titles["Photograph"] == 2


@pytest.mark.parametrize("n", [5, 10, 25])
@pytest.mark.parametrize("discovery", [0, 0.25, 0.5, 0.8, 1])
def test_discovery_sets_how_many_songs_are_new(discovery, n):
    songs = mix("feel good songs", n, discovery, HALF)
    assert len(songs) == n and sum(not HALF.known(c.track) for c in songs) == floor(n * discovery + 0.5)


@pytest.mark.parametrize("rare", [True, False])
def test_only_a_mix_of_both_fills_a_shortage_from_the_other_side(rare):
    few = {"Dynamite", "Skyfall"}
    taste = Taste(known=lambda t: (t.name in few) == rare)
    assert names(mix("songs", 10, 0 if rare else 1, taste)) == few
    for discovery in (0.3, 0.5, 0.7):
        songs = names(mix("songs", 10, discovery, taste))
        assert few < songs and len(songs) == 10


def test_pinned_songs_count_and_are_not_repeated():
    pinned = [Track("Easy On Me", "Adele"), Track("I Drink Wine", "Adele")]
    songs = mix("sad songs", 8, pinned=pinned)
    assert len(songs) == 8 and "Adele" not in artists(songs) and "Adele" in artists(mix("sad songs", 8))
    assert not {t.name for t in pinned} & names(mix("Adele", 10, pinned=pinned))


def test_refreshed_songs_return_only_when_nothing_else_is_left():
    first = mix("sad songs", 10)
    second = mix("sad songs", 10, exclude=[c.track.key for c in first])
    assert len(second) == 10 and not names(first) & names(second)
    assert names(mix("90s grunge", 2, exclude=["nirvana::dumb"])) == GRUNGE_90S - {"Dumb"}
    assert names(mix("90s grunge", 3, exclude=["nirvana::dumb"])) == GRUNGE_90S
    less = Taste(less=frozenset({Track("Dumb", "Nirvana").feedback_key}))
    assert names(mix("90s grunge", 3, taste=less, exclude=["nirvana::dumb"])) == GRUNGE_90S - {"Dumb"}


def test_library_songs_the_table_lacks_are_used_when_their_artist_is_known():
    versions = " (Live)", " - Live at Wembley", " (Remix)", " [Karaoke Version]", " - Sped Up"
    library = [Track("New", "Adele"), *(Track(f"Other {k}{v}", "Adele") for k, v in enumerate(versions))]
    songs = mix("Adele for a run", 25, taste=Taste(songs=[*library, Track("Stray", "Someone Unknown")]))
    assert artists(songs).count("Adele") == 6 and "New" in names(songs) and "Stray" not in names(songs)


@pytest.mark.parametrize("prompt", [*OPEN, "rock", "happy rock songs", "songs in Korean", "no lyrics"])
def test_moods_and_genres_need_no_catalog(prompt):
    catalog = Catalog()
    assert mix(prompt, 25, catalog=catalog) and not catalog.calls


@pytest.mark.parametrize(("prompt", "clean", "seasonal"), [
    ("Adele", False, False), ("Adele without swearing", True, False), ("Adele for christmas", True, True),
])
def test_a_named_artist_with_too_few_songs_is_looked_up_once(prompt, clean, seasonal):
    catalog = Catalog({"Adele": [Track(f"Looked Up {k}", "Adele", listeners=900_000) for k in range(12)]})
    assert mix(prompt, 2, catalog=catalog) and not catalog.calls
    assert artists(mix(prompt, 12, catalog=catalog)) == ["Adele"] * 12
    assert catalog.calls == [("songs", "Adele", 75798, clean, seasonal)]


def test_like_a_small_artist_asks_for_up_to_twelve_related_ones():
    close = [f"Friend {k}" for k in range(20)]
    catalog = Catalog({name: [Track("Theirs", name, listeners=900_000)] for name in close}, close)
    assert mix("songs like Clairo", 2, catalog=catalog) and not catalog.calls
    assert set(close) & set(artists(mix("songs like Clairo", 25, catalog=catalog)))
    assert Counter(call[0] for call in catalog.calls) == {"related": 1, "songs": 12}
    assert {call[1:3] for call in catalog.calls[1:]} == {(x, 900 + k) for k, x in enumerate(close[:12])}


def test_an_artist_the_table_lacks_is_placed_by_the_catalog():
    catalog = Catalog({"Vela Quist": [Track("Hey", "Vela Quist")]}, ["Clairo", "Phoebe Bridgers", "Lacking"])
    guest, = MATCHER.request(MATCHER.read("songs like Vela Quist", UNKNOWN), catalog).guests
    close = {TABLE.artists[j].name for j in guest.near}
    assert guest.like and close == {"Clairo", "Phoebe Bridgers"}
    assert close <= set(artists(mix("songs like Vela Quist", find=UNKNOWN, catalog=catalog)))
    assert "Hey" in names(mix("Vela Quist for a walk", find=UNKNOWN, catalog=catalog))


@pytest.mark.parametrize("prompt", ["Adele for a run", "songs like Clairo", "songs like Vela Quist"])
def test_a_failing_catalog_does_not_change_the_mix(prompt):
    plain = [c.track for c in mix(prompt, 25, find=UNKNOWN)]
    for error in (httpx.ConnectError("offline"), RuntimeError("slow down")):
        catalog = Catalog(error=error)
        assert [c.track for c in mix(prompt, 25, find=UNKNOWN, catalog=catalog)] == plain and catalog.calls


@pytest.mark.parametrize(("prompt", "sign"), [("start slow and build up", 1), ("start hype, wind down", -1)])
def test_energy_rises_or_falls_when_asked(prompt, sign):
    energy = [sign * int(TABLE.sound[TABLE.find(c.track)][0]) for c in mix(prompt, 24)]
    start, middle, end = sum(energy[:8]), sum(energy[8:16]), sum(energy[16:])
    assert start < end and start <= middle <= end


@pytest.mark.parametrize(("cues", "arc", "first", "last"), [
    ({}, "build", "calm", "energetic"),
    ({}, "fade", "energetic", "calm"),
    ({"sleep": 1.0, "hype": 0.9}, "fade", "hype", "sleep"),
    ({"workout": 1.0}, "build", "workout", "workout"),
    ({"sleep": 1.0, "nostalgic": 0.3}, "fade", "sleep", "sleep"),
])
def test_each_part_of_an_arc_has_its_own_mood_and_energy(cues, arc, first, last):
    start, middle, end = parts = _stages(Facets(cues=cues, arc=arc))
    assert [*start.cues] == [first] and [*end.cues] == [last]
    low, high = (start, end) if arc == "build" else (end, start)
    assert 1 <= low.energy[0] < low.energy[1] <= middle.energy[0] < middle.energy[1] <= high.energy[0]
    assert high.energy[1] <= 9 and all(part.arc == arc for part in parts)


@pytest.mark.parametrize("discovery", [0, 0.3, 0.5, 1])
def test_an_arc_keeps_the_split_and_never_plays_an_artist_twice_in_a_row(discovery):
    heard = set(range(0, len(TABLE), 2))
    taste = Taste(known=lambda t: TABLE.find(t) in heard)
    picks = mix("start slow and build up", 20, discovery, taste)
    assert len(picks) == len(names(picks)) == 20
    assert sum(not taste.known(c.track) for c in picks) == floor(20 * discovery + 0.5)
    assert all(one != other for one, other in pairwise(artists(picks)))


@pytest.mark.parametrize("prompt", [
    " \n\t", "?!", "\U0001f525\U0001f389", "SAD SONGS", "sad sad sad sad", "happy sad slow loud",
    "Adele but no Adele", "no", "like like like", "x" * 5000, "Adele " * 900,
])
def test_odd_requests_still_get_a_mix(prompt):
    songs = mix(prompt, 10, 0.5, HALF, catalog=Catalog())
    assert len(songs) == len(names(songs)) == 10 and mix(prompt, 0) == mix(prompt, -1) == []


@pytest.mark.parametrize(("ask", "order"), [
    (Ask(["country"], also=["trap"]), ["Both", "Tinge", "Country"]),
    (Ask(["trap"], also=["country"]), ["Both", "Tinge", "Trap"]),
    (Ask(["country"]), ["Country", "Tinge", "Both"]),
])
def test_two_sounds_at_once_are_songs_with_both_not_some_of_each(ask, order):
    genres = {"Country": "country 9", "Trap": "trap 9", "Both": "country 8,trap 8",
              "Tinge": "country 8,trap 4"}
    rows = [row for k, (title, labels) in enumerate(genres.items(), 1)
            for row in (artist(k, title, genres=labels.split()[0]), song(k, title, genres=labels))]
    matcher = Matcher(Atlas(rows))
    fit = matcher.score(Request(Facets(asks=[ask], genres=ask.genres)))[0]["genre"]
    assert sorted(genres, key=lambda title: -fit[[*genres].index(title)])[:3] == order


def test_a_rare_sound_is_filled_with_songs_that_are_partly_it():
    rows = [artist(1, "Regular", genres="rnb"), *(song(k, f"One {k}", genres="rnb 9") for k in range(1, 4))]
    for k in range(2, 14):
        rows += [artist(k, f"Now and then {k}", genres="latin"),
                 song(10 * k, f"Partly {k}", genres="latin 8,rnb 4"),
                 song(10 * k + 1, f"Not at all {k}", genres="reggaeton 9")]
    facets = Facets(asks=[Ask(["rnb"])], genres=["rnb"])
    picks = names(build(Matcher(Atlas(rows)), Request(facets), 10))
    assert len(picks) == 10 and not any(name.startswith("Not") for name in picks)


def test_an_artist_mix_is_more_than_the_latest_album():
    rows = [artist(1, "Singer"), *(song(k, f"New {k}", album=1, pop=90) for k in range(1, 13)),
            *(song(20 + k, f"Old {k}", album=2 + k % 3, pop=40) for k in range(9))]
    facets = Facets()
    both, only = (Matcher(Atlas(rows[:n])) for n in (22, 13))
    picks = names(build(both, Request(facets, artists=[0]), 10))
    assert len(picks) == 10 and sum(name.startswith("New") for name in picks) == 3
    assert len(build(only, Request(facets, artists=[0]), 10)) == 10


def test_a_leader_and_the_band_named_after_them_are_one_act():
    rows = [artist(1, "Tom Petty", fans=100_000),
            *(song(f"1{k}", f"Solo {k}", album=k, pop=90) for k in range(6)),
            artist(2, "Tom Petty and the Heartbreakers", fans=200_000, aka="=Tom Petty"),
            *(song(f"2{k}", f"Band {k}", album=k) for k in range(30)),
            *(row for k in range(3, 40) for row in (artist(k, f"Other {k}"), song(k * 100, f"Else {k}")))]
    matcher = Matcher(Atlas(rows))
    both = names(build(matcher, matcher.request(matcher.read("songs by Tom Petty")), 10))
    assert len(both) == 10 and {name.split()[0] for name in both} == {"Solo", "Band"}
    band = matcher.request(matcher.read("songs by Tom Petty and the Heartbreakers"))
    assert {name.split()[0] for name in names(build(matcher, band, 10))} == {"Band"}
    alike = matcher.request(matcher.read("songs like Tom Petty")).like
    assert [matcher.atlas.artists[j].id for j in alike] == [2]
    left = names(build(matcher, matcher.request(matcher.read("pop without Tom Petty")), 20))
    assert left and all(name.startswith("Else") for name in left)


@pytest.fixture(scope="module")
def shelf():
    """304 pop songs of every energy, mood and popularity. The ones for parties are loud and happy."""
    rows, sounds = [], [(e, v, p) for e in (2, 4, 6, 8) for v in (2, 4, 6, 8) for p in range(5, 100, 5)]
    for k, (energy, mood, pop) in enumerate(sounds, 1):
        feel = "party,celebration" if energy + mood > 12 else "gentle,cozy" if energy < 5 else ""
        rows += [artist(k, f"Artist {k}", fans=pop * 10_000),
                 song(k, f"Song {k}", sound=f"{energy}{mood}{energy}", feel=feel, pop=pop)]
    return Matcher(Atlas(rows))


def average(matcher, prompt):
    """Energy, mood and popularity of a mix."""
    a, songs = matcher.atlas, build(matcher, matcher.request(matcher.read(prompt)), 15)
    rows = [a.find(c.track) for c in songs]
    return np.array([*a.sound[rows, :2].mean(axis=0), 10 * a.pop[rows].mean()])


@pytest.mark.parametrize(("prompt", "most"), [
    ("hip hop, one song per artist", 1), ("sad songs, no artist twice", 1),
    ("pop, max 2 songs per artist", 2), ("songs like Drake, every song by a different artist", 1),
])
def test_the_number_of_songs_by_one_artist_can_be_limited(prompt, most):
    matcher = sample_matcher()
    mix = build(matcher, matcher.request(matcher.read(prompt)), 20)
    assert len(mix) >= 5
    assert max(Counter(norm(c.track.artist) for c in mix).values()) == most


@pytest.mark.parametrize(("prompt", "change", "column", "least"), [
    ("pop", "more upbeat", 1, 1), ("gentle pop", "happier", 1, 1), ("gentle pop", "more energetic", 0, 1),
    ("party pop", "calmer", 0, -1), ("pop", "sadder", 1, -1),
    ("pop", "bigger hits", 2, 0.5), ("party pop", "deeper cuts", 2, -2), ("pop", "deeper cuts", 2, -2),
])
def test_a_change_moves_the_whole_mix(shelf, prompt, change, column, least):
    moved = average(shelf, f"{prompt} → {change}")[column] - average(shelf, prompt)[column]
    assert moved * np.sign(least) >= abs(least)


def test_hits_are_as_big_as_they_get():
    """Most songs about trains are little known here, so one that is a bit better known isn't a hit yet."""
    rows = []
    for k in range(1, 151):
        pop = 90 if k > 100 else 40 if k > 50 else 10
        rows += [artist(k, f"Artist {k}", fans=pop * 50_000), song(k, f"Song {k}", about="trains", pop=pop)]
    trains = Matcher(Atlas(rows))
    worth = trains.score(trains.request(trains.read("songs about trains → bigger hits")))[0]["popularity"]
    obscure, better, hit = (worth[trains.atlas.find(Track(f"Song {k}", f"Artist {k}"))] for k in (1, 51, 101))
    assert hit > better + 1 and better >= obscure


def test_changes_are_measured_from_the_request_before_them(shelf):
    prompts = ("party pop", "party pop → calmer", "party pop → calmer → calmer")
    levels = [average(shelf, p)[0] for p in prompts]
    assert levels[0] > levels[1] > levels[2]


def test_songs_that_still_fit_stay_where_they_are(shelf):
    one = [c.track for c in build(shelf, shelf.request(shelf.read("pop")), 15)]
    gone = one[4].artist
    asked = shelf.request(shelf.read(f"pop → no {gone}"))
    two = [c.track for c in in_place(build(shelf, asked, 15, stay=one), one)]
    assert [t.key for t in two[:4] + two[5:]] == [t.key for t in one[:4] + one[5:]]
    assert two[4].artist != gone
    longer = [c.track for c in in_place(build(shelf, asked, 20, stay=two), two)]
    assert [t.key for t in longer[:15]] == [t.key for t in two] and len(longer) == 20


def test_a_mix_that_mostly_changed_has_its_own_order(shelf):
    one, two = (build(shelf, shelf.request(shelf.read(p)), 15) for p in ("party pop", "sad pop"))
    assert in_place(two, [c.track for c in one]) == two
