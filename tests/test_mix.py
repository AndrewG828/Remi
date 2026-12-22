"""Playlists from the song table: limits, named artists, variety, Discovery, catalog calls, running order."""

import zlib
from collections import Counter
from itertools import pairwise
from math import ceil, floor

import httpx
import pytest

from remi_music.atlas import Atlas
from remi_music.match import Matcher
from remi_music.mix import Taste, build, pool
from remi_music.models import Track

from .sample import sample_matcher

MATCHER = sample_matcher()
TABLE = MATCHER.atlas
OPEN = ["sad songs", "workout music", "love songs", "songs for a road trip", ""]  # plenty of music fits these
GRUNGE_90S = {"Heart-Shaped Box", "Rape Me", "Dumb"}  # all there is in the sample
UNKNOWN = {"Vela Quist": "Vela Quist"}.get  # an artist only the catalog has
HALF = Taste(known=lambda t: zlib.crc32(t.key.encode()) % 2 == 0)  # knows half of all songs, always the same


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
    for k, (artist, titles) in enumerate(songs.items(), 1):
        rows.append(f"@{k}\t{artist}\t9000\ten\tm\tgrunge\t\t\t")
        for x, (title, _, guest) in enumerate(t.partition("|") for t in titles):
            rows.append(f"{k}{x}\t{title}\t{1990 + x}\t80\tgrunge\t644\tdark\t\t\t3\t200\t{k}\t{guest}")
    return Matcher(Atlas(rows))


# ---- limits --------------------------------------------------------------------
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
    ("chill music but no jazz", lambda i: "jazz" not in str(TABLE.genre_names(i)), {"Slow Burn"}),
    ("love songs, nothing sad", lambda i: not {"sad", "heartbroken"} & {*TABLE.tags(i)}, {"Juna", "Snooze"}),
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


@pytest.mark.parametrize("prompt", ["rap but no Drake", "songs like Future but not Drake", "NO DRAKE PLEASE"])
def test_an_artist_left_out_is_gone_everywhere(prompt):
    songs = mix(prompt, 100)
    assert songs and "Drake" not in artists(songs) and "Life Is Good (feat. Drake)" not in names(songs)
    table = tiny(Drake=["Own Song"], Ann=["Drake Said", "Our Duet|Drake"], Bob=["Mandrake Root", "Hi"])
    assert names(mix("grunge but no Drake", matcher=table)) == {"Mandrake Root", "Hi"}


# ---- requests and scores -------------------------------------------------------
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


@pytest.mark.parametrize("prompt", ["sad songs", "Adele and Drake for a party", "like Clairo but no jazz"])
def test_the_parts_of_a_score_explain_all_of_it(prompt):
    taste = Taste(affinity=lambda artist: len(artist) / 20, songs=[Track("New", "Adele", listeners=9000)])
    for c in mix(prompt, 25, taste=taste):
        assert c.features and sum(c.features.values()) == pytest.approx(c.score, abs=1e-3)


# ---- named artists and variety -------------------------------------------------
@pytest.mark.parametrize(("prompt", "asked"), [
    ("Drake for a run", {"Drake"}), ("some adele and sza", {"Adele", "SZA"}),
    ("Metallica and Nirvana to work out to", {"Metallica", "Nirvana"}),
    ("Adele, SZA and Drake", {"Adele", "SZA", "Drake"}),
])
def test_named_artists_open_the_mix_and_share_it(prompt, asked):
    by = artists(mix(prompt, 6))
    assert Counter(by) == dict.fromkeys(asked, 6 // len(asked))
    assert len(asked) == 1 or all(a != b for a, b in pairwise(by))
    longer = artists(mix(prompt, 25))  # more songs than they have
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
    loud = {"Metallica", "Nirvana", "Queen", "The Beatles"}  # far more of the sample is close to Clairo
    assert 4 <= sum(artist in loud for artist in artists(mix("songs like Clairo and Metallica"))) <= 6


def test_the_same_song_is_only_there_once():
    table = tiny(Ann=["Our Duet|Bob", "Old Hit", "Old Hit (Remastered)"], Bob=["Our Duet|Ann", "New"])
    library = [Track("Old Hit [Deluxe Edition]", "Ann"), Track("Our Duet (feat. Bob)", "Ann")]
    for prompt, extra in (("90s grunge", ["old hit"]), ("songs like Old Hit by Ann", [])):
        for taste in (Taste(), Taste(songs=library)):
            titles = [c.track.key.split("::")[1] for c in mix(prompt, matcher=table, taste=taste)]
            assert sorted(titles) == ["new", *extra, "our duet"]


# ---- the listener --------------------------------------------------------------
@pytest.mark.parametrize("n", [5, 10, 25])
@pytest.mark.parametrize("discovery", [0, 0.25, 0.5, 0.8, 1])
def test_discovery_sets_how_many_songs_are_new(discovery, n):
    songs = mix("feel good songs", n, discovery, HALF)
    assert len(songs) == n and sum(not HALF.known(c.track) for c in songs) == floor(n * discovery + 0.5)


@pytest.mark.parametrize("rare", [True, False])
def test_only_a_mix_of_both_fills_a_shortage_from_the_other_side(rare):
    few = {"Dynamite", "Skyfall"}  # all the listener knows, or all they don't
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
    less = Taste(less=frozenset({Track("Dumb", "Nirvana").feedback_key}))  # these don't return at all
    assert names(mix("90s grunge", 3, taste=less, exclude=["nirvana::dumb"])) == GRUNGE_90S - {"Dumb"}


def test_library_songs_the_table_lacks_are_used_when_their_artist_is_known():
    versions = " (Live)", " - Live at Wembley", " (Remix)", " [Karaoke Version]", " - Sped Up"
    library = [Track("New", "Adele"), *(Track(f"Other {k}{v}", "Adele") for k, v in enumerate(versions))]
    songs = mix("Adele for a run", 25, taste=Taste(songs=[*library, Track("Stray", "Someone Unknown")]))
    assert artists(songs).count("Adele") == 6 and "New" in names(songs) and "Stray" not in names(songs)


# ---- the catalog ---------------------------------------------------------------
@pytest.mark.parametrize("prompt", [*OPEN, "rock", "happy country songs", "songs in Korean", "no lyrics"])
def test_moods_and_genres_need_no_catalog(prompt):
    catalog = Catalog()
    assert mix(prompt, 25, catalog=catalog) and not catalog.calls


@pytest.mark.parametrize(("prompt", "clean", "seasonal"), [
    ("Adele", False, False), ("Adele without swearing", True, False), ("Adele for christmas", False, True),
])
def test_a_named_artist_with_too_few_songs_is_looked_up_once(prompt, clean, seasonal):
    catalog = Catalog({"Adele": [Track(f"Looked Up {k}", "Adele", listeners=900_000) for k in range(12)]})
    assert mix(prompt, 2, catalog=catalog) and not catalog.calls  # the table has enough
    assert artists(mix(prompt, 12, catalog=catalog)) == ["Adele"] * 12
    assert catalog.calls == [("songs", "Adele", 75798, clean, seasonal)]


def test_like_a_small_artist_asks_for_up_to_twelve_related_ones():
    close = [f"Friend {k}" for k in range(20)]
    catalog = Catalog({name: [Track("Theirs", name, listeners=900_000)] for name in close}, close)
    assert mix("songs like Clairo", 2, catalog=catalog) and not catalog.calls  # the table knows enough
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


# ---- running order and odd requests --------------------------------------------
@pytest.mark.parametrize(("prompt", "sign"), [("start slow and build up", 1), ("start hype, wind down", -1)])
def test_energy_rises_or_falls_when_asked(prompt, sign):
    energy = [sign * int(TABLE.sound[TABLE.find(c.track)][0]) for c in mix(prompt, 24)]
    start, middle, end = sum(energy[:8]), sum(energy[8:16]), sum(energy[16:])
    assert start < end and start <= middle <= end


@pytest.mark.parametrize("prompt", [
    " \n\t", "?!", "\U0001f525\U0001f389", "SAD SONGS", "sad sad sad sad", "happy sad slow loud", "悲しい曲",
    "грустные", "أغاني حزينة", "Adele but no Adele", "no", "like like like", "x" * 5000, "Adele " * 900,
])
def test_odd_requests_still_get_a_mix(prompt):
    songs = mix(prompt, 10, 0.5, HALF, catalog=Catalog())
    assert len(songs) == len(names(songs)) == 10 and mix(prompt, 0) == mix(prompt, -1) == []
