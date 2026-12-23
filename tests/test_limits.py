"""Limits hold for every song in a mix, wherever it came from, and the artists a listener names share it."""

from collections import Counter
from dataclasses import replace
from itertools import pairwise

import pytest

from remi_music import vocab
from remi_music.atlas import Atlas
from remi_music.match import Matcher
from remi_music.mix import Taste, separate
from remi_music.models import Track
from remi_music.wording import schools

from .sample import artist, song
from .test_mix import TABLE, UNKNOWN, Catalog, artists, mix, names, tiny

# One song of every genre, named after it.
EVERY_GENRE = Matcher(Atlas([row for k, genre in enumerate(vocab.GENRES, 1) for row in (
    artist(k, f"Band {k}", genres=genre), song(f"{k}0", genre, 2010, f"{genre} 9", about=""))]))


def by(artist, *titles):
    return [Track(title, artist, listeners=900_000) for title in titles]


def twelve_by(artist):
    return Catalog({artist: by(artist, *(f"Looked Up {k}" for k in range(12)))}, ["Adele"])


# ---- songs the table doesn't have ----------------------------------------------
@pytest.mark.parametrize(("prompt", "used", "unused"), [
    ("Spanish songs", {"Bad Bunny"}, {"Adele", "BTS"}),
    ("female vocals only", {"Adele", "Clairo", "SZA"}, {"Queen", "Miles Davis"}),
    ("instrumental music", {"Miles Davis", "Frédéric Chopin"}, {"Adele", "Khruangbin"}),
    ("songs without swearing", {"Adele", "Queen"}, {"Drake", "Clairo"}),  # she swears in one of five
    ("songs over 3 minutes", {"Metallica", "Queen"}, {"Nirvana", "SZA"}),
    ("songs from the 90s", set(), {"Nirvana"}),  # nobody can tell what year it is from
    ("music but no rap", {"Adele", "Queen"}, {"Future"}),
])
def test_a_new_song_is_used_when_what_we_know_of_its_artist_meets_the_limits(prompt, used, unused):
    library = [Track("New", a.name, listeners=900_000) for a in TABLE.artists]
    new = {c.track.artist for c in mix(prompt, 150, taste=Taste(songs=library)) if c.track.name == "New"}
    assert used <= new and not unused & new


@pytest.mark.parametrize(("prompt", "artist"), [
    ("Mariah Carey", "Mariah Carey"),  # the table only has her Christmas songs
    ("Future without swearing", "Future"),  # and only songs with swearing by him
    ("Vela Quist for a run", "Vela Quist"),  # and none by her
])
def test_table_songs_that_break_a_limit_do_not_count_against_an_artists_other_songs(prompt, artist):
    assert artists(mix(prompt, find=UNKNOWN, catalog=twelve_by(artist))) == [artist] * 10


def test_one_childrens_song_does_not_count_against_an_artists_new_ones():
    table = tiny(Ann=["Lullaby", "One", "Two"])
    table.atlas.kids[0] = True
    assert names(mix("grunge", matcher=table, taste=Taste(songs=by("Ann", "New")))) == {"One", "Two", "New"}


@pytest.mark.parametrize("wish", ["for a wedding", "for a dinner party", "without swearing"])
def test_clean_songs_are_looked_up_for_a_setting_that_asks_for_them(wish):
    mix(f"Adele {wish}", 12, catalog=(catalog := twelve_by("Adele")))
    assert catalog.calls == [("songs", "Adele", 75798, True, False)]


@pytest.mark.parametrize(("style", "prompt", "others"), [
    ("grunge", "grunge", 12), ("grunge", "grunge from the 90s", 12),
    ("grunge", "acoustic grunge", 12),  # the table can't tell whether a style is acoustic
    ("soviet pop", "old russian songs", 12),  # nor does it have any of these, but the name is clear
    ("doo-wop", "doo-wop from the 50s", 12), ("doo-wop", "doo-wop from the 60s", 0),  # 1950 to 1964
    ("grunge", "grunge covers", 0),  # the catalog only gives studio recordings
    *(("grunge", f"grunge {x}", 0) for x in ("in Spanish", "by women", "from the 2020s", "instrumental")),
])
def test_artists_who_define_a_style_are_looked_up_when_their_songs_can_meet_the_limits(style, prompt, others):
    catalog = Catalog({name: by(name, "Hey", "You") for name in schools()[style].artists})
    found = {*artists(mix(prompt, 25, catalog=catalog))} - {"Nirvana"}
    assert len(found) == len(catalog.calls) == others


@pytest.mark.parametrize("prompt", ["grunge", "songs like Clairo"])
def test_a_listener_may_have_songs_by_an_artist_who_is_looked_up(prompt):
    catalog = Catalog({"Pearl Jam": by("Pearl Jam", "Hey", "You")}, ["Pearl Jam"])
    songs = mix(prompt, 25, pinned=by("Pearl Jam", "Hey"), taste=Taste(songs=by("Pearl Jam", "Mine")),
                catalog=catalog)
    assert "Mine" in names(songs) and "Hey" not in names(songs)


@pytest.mark.parametrize(("title", "used"), [
    *((title, True) for title in ("New", "Live Forever", "Cover Me Up", "Santa Monica", "Holiday")),
    *((title, False) for title in ("New (En Vivo)", "New (Ao Vivo)", "New (MTV Unplugged)", "New (Bootleg)",
                                   "New (Mashup)", "New (8-Bit Version)", "New - Live", "Santa Is Late")),
])
def test_a_version_shows_in_brackets_and_not_in_words_of_the_title(title, used):
    table = tiny(Ann=["Old"], Bob=["Santa Monica", "Holiday"])  # so these aren't about Christmas
    songs = mix("Ann", matcher=table, taste=Taste(songs=by("Ann", title)))
    assert ((title, "Ann") in {(c.track.name, c.track.artist) for c in songs}) == used


@pytest.mark.parametrize(("wish", "title"), [
    ("no duets", "New (feat. Bob)"), ("no acoustic versions", "New - Acoustic"),
])
def test_versions_left_out_are_left_out_of_new_songs_too(wish, title):
    library = by("Ann", "New Song", title)
    songs = mix(f"grunge but {wish}", matcher=tiny(Ann=["Old"]), taste=Taste(songs=library))
    assert names(songs) == {"Old", "New Song"}


@pytest.mark.parametrize(("title", "artist"), [("Kiwi", "Vela Quist"), ("Rolling in the Deep", "Adele")])
def test_a_song_to_compare_to_is_not_offered_back(title, artist):
    for theirs in (by(artist, title), by(artist, title, *(f"Other {k}" for k in range(9)))):
        songs = mix(f"songs like {title} by {artist}", 25, find=UNKNOWN, taste=Taste(songs=theirs),
                    catalog=Catalog({artist: theirs}, ["Clairo"]))
        assert len(songs) == 25 and artists(songs).count(artist) < 12 and title not in names(songs)


# ---- leaving out ---------------------------------------------------------------
@pytest.mark.parametrize(("artist", "common", "gone", "kept"), [
    ("Drake", "", ["One (feat. Drake)", "Two (with Bob & Drake)", "Three (Prod. Drake)", "Drake Diss"],
     ["Mandrake Root", "Four (feat. Nick Drake)"]),
    ("Heart", "w", ["One (feat. Heart)", "Two (with Heart)"], ["Shape of My Heart", "Heart of Gold"]),
])
def test_leaving_out_an_artist_means_them_and_not_the_word(artist, common, gone, kept):
    for there, new in (([*gone, *kept], []), (["Old"], [*gone, *kept])):
        table = tiny(**{artist: ["Own Song"], f"{artist} White": ["Namesake"], "Ann": there})
        table.atlas.artists[0] = replace(table.atlas.artists[0], common=common)
        songs = mix(f"grunge but no {artist}", 25, matcher=table, taste=Taste(songs=by("Ann", *new)))
        assert names(songs) - {"Old"} == {"Namesake", *kept}


def test_a_song_left_out_stays_out_in_every_version():
    table = tiny(Ann=["Slow River", "Slow River (Acoustic)", "River"], Bob=["Slow River - Remaster", "Other"])
    looked_up = Taste(songs=by("Ann", "Slow River (Deluxe)", "New"))
    songs = mix("Ann and Bob but not Slow River", 25, matcher=table, taste=looked_up)
    assert names(songs) == {"River", "Other", "New"}


def test_a_song_left_out_by_its_artist_leaves_others_of_that_name():
    table = tiny(Ann=["Slow River", "Low Moon"], Bob=["Slow River", "Other"],
                 Cat=["Slow River (Ann Cover)", "Own"])
    looked_up = Taste(songs=[*by("Ann", "Slow River (Live)"), *by("Bob", "Slow River (Demo)")])
    songs = mix("grunge but no Slow River by Ann", 25, matcher=table, taste=looked_up)
    assert {(c.track.artist, c.track.name) for c in songs if "Slow River" in c.track.name} <= {
        ("Bob", "Slow River"), ("Bob", "Slow River (Demo)")}
    assert ("Bob", "Slow River") in {(c.track.artist, c.track.name) for c in songs}


def test_covers_are_songs_of_theirs_by_others():
    table = tiny(Ann=["Slow River", "River", "Low Moon", "Old Hymn"],
                 Bob=["Old Hymn", "Slow River", "River (Cover)"],
                 Cat=["A", "B", "Low Moon (Live)", "Slow River (Ann Cover)", "Old Hymn (Cover)"])
    theirs = by("Bob", "Low Moon (Cover)", "Low Moon", "New (Cover)")
    looked_up = Taste(songs=[*by("Ann", "Low Moon"), *theirs])
    songs = mix("covers of Ann", 25, matcher=table, taste=looked_up)
    assert {(c.track.artist, c.track.name) for c in songs} == {  # Bob had "Old Hymn" before her
        ("Bob", "River (Cover)"), ("Bob", "Low Moon (Cover)"), ("Cat", "Slow River (Ann Cover)")}


@pytest.mark.parametrize("prompt", ["songs like Clairo but no Vela Quist", "grunge but no Vela Quist"])
def test_an_artist_left_out_is_not_looked_up(prompt, monkeypatch):
    school = schools()["grunge"]
    monkeypatch.setitem(schools(), "grunge", replace(school, artists=("Vela Quist", "Pearl Jam")))
    close = ["Vela Quist", "Pearl Jam"]
    catalog = Catalog({name: by(name, "Hey", "You") for name in close}, close)
    songs = artists(mix(prompt, 25, find=UNKNOWN, catalog=catalog))
    assert "Pearl Jam" in songs and "Vela Quist" not in {*songs, *(call[1] for call in catalog.calls)}


@pytest.mark.parametrize(("prompt", "gone", "kept"), [
    ("music but no rap", {"hip-hop", "french rap", "german rap", "latin trap", "k-hip-hop"}, {"reggaeton"}),
    ("music but no k-pop", {"k-pop", "k-hip-hop", "k-rnb", "k-rock", "k-indie"}, {"pop", "j-pop"}),
    ("music but no country", {"country", "country rap", "alternative country"}, {"folk", "southern rock"}),
    ("rap but no trap", {"trap"}, {"hip-hop", "french rap"}),
    ("country rap but no country", {"country", "classic country"}, {"country rap"}),  # what they asked for
    ("indie pop but not bedroom pop", {"bedroom pop"}, {"indie pop"}),  # close, but they want one of them
    ("bedroom pop but not indie pop", {"indie pop"}, {"bedroom pop"}),
    ("sad songs but no bedroom pop", {"bedroom pop", "indie pop"}, {"pop"}),
])
def test_leaving_out_a_genre_leaves_out_its_kinds(prompt, gone, kept):
    r = EVERY_GENRE.request(EVERY_GENRE.read(prompt))
    allowed = {genre for genre, ok in zip(vocab.GENRES, EVERY_GENRE.limits(r), strict=True) if ok}
    assert kept <= allowed and not gone & allowed


@pytest.mark.parametrize(("prompt", "used", "unused"), [  # nearly all trip hop is electronic too
    ("trip hop, not too electronic", ["trip hop 8,electronic 5", "trip hop 7,electronic 7"],
     ["electronic 9,trip hop 6"]),
    ("trip hop, no rap", ["trip hop 8,electronic 5", "electronic 9,trip hop 6"], ["trip hop 6,hip-hop 5"]),
])
def test_a_wider_style_is_left_out_where_it_is_most_of_the_song(prompt, used, unused):
    rows = [song(k, genres, genres=genres) for k, genres in enumerate(used + unused, 1)]
    table = Matcher(Atlas([artist(1, "Ann"), *rows]))
    allowed = table.limits(table.request(table.read(prompt)))
    assert allowed.tolist() == [True] * len(used) + [False] * len(unused)


@pytest.mark.parametrize(("marks", "ok"), [("I3", True), ("3", False)])
def test_no_rap_still_allows_beats(marks, ok):
    table = Matcher(Atlas([artist(1, "Ann"), song(1, "Beats", genres="lo-fi 8,hip-hop 6", marks=marks)]))
    assert table.limits(table.request(table.read("lo-fi, no rap"))).tolist() == [ok]


# ---- named artists -------------------------------------------------------------
@pytest.mark.parametrize("n", [3, 4, 5, 10])
@pytest.mark.parametrize("asked", [("Adele", "SZA", "Drake"), ("Tame Impala", "Clairo", "Frank Ocean")])
def test_named_artists_get_equal_shares(asked, n):
    share = Counter(artists(mix("{}, {} and {}".format(*asked), n)))
    assert set(share) == set(asked) and max(share.values()) - min(share.values()) <= 1


@pytest.mark.parametrize("pins", [1, 2, 4])
def test_pinned_songs_do_not_use_up_a_named_artists_share(pins):
    pinned = [TABLE.track(i) for i in TABLE.artist_songs(TABLE.artist("Adele"))[:pins]]
    songs = mix("Adele", 5 - pins, pinned=pinned)
    assert artists(songs) == ["Adele"] * (5 - pins) and not names(songs) & {t.name for t in pinned}


@pytest.mark.parametrize("n", [10, 25])
@pytest.mark.parametrize(("prompt", "like"), [
    ("songs like Clairo, Billie Eilish, SZA and Phoebe Bridgers",
     ["Clairo", "Billie Eilish", "SZA", "Phoebe Bridgers"]),
    ("Adele, but also songs like SZA", ["SZA"]),  # who shares what is left beside Adele
])
def test_like_an_artist_is_mostly_others_beside_and_among_more_names(prompt, like, n):
    share = Counter(artists(mix(prompt, n, catalog=twelve_by("Adele"))))
    assert share.total() == n
    assert len(like) <= sum(share[x] for x in like) < (n - share["Adele"]) / 2


def test_a_mix_opens_with_the_named_artist_and_mixes_the_rest():
    catalog = Catalog({"Vela Quist": by("Vela Quist", *"ABCDE")}, ["Adele"])
    assert artists(mix("Vela Quist for a run", find=UNKNOWN, catalog=catalog))[0] == "Vela Quist"
    for given, best in (("ABABB", "BABAB"), ("AAB", "ABA"), ("AABBCC", None), ("AAAB", None)):
        order = [given[i] for i in separate(given, list(range(len(given))))]
        repeats = sum(a == b for a, b in pairwise(order))
        assert Counter(order) == Counter(given) and repeats == (given == "AAAB")
        assert best is None or "".join(order) == best


# ---- versions, holidays and shortages ------------------------------------------
@pytest.mark.parametrize(("prompt", "real", "others"), [
    ("live recordings of grunge", {"One (Live)", "Two - Live in Paris", "Three (En Vivo)", "Live at Leeds"},
     ["Live And Let Die", "Who Wants to Live Forever"]),
    ("grunge duets", {"One (feat. Bob)", "Two (with Bob)", "Three - Duet with Bob"},
     ["Dance with Somebody", "Four (Prod. Bob)"]),
])
def test_live_recordings_and_duets_are_marked_as_such(prompt, real, others):
    assert names(mix(prompt, 25, matcher=tiny(Ann=[*real, *others]))) == real


def test_a_duet_does_not_come_back_through_the_other_artist():
    table = tiny(Ann=["Our Song", "Hit"], Bob=["Our Song (feat. Ann)", "New"])
    assert names(mix("grunge", matcher=table, pinned=by("Ann", "Our Song"))) == {"Hit", "New"}
    assert names(mix("songs like Our Song by Ann", matcher=table)) == {"Hit", "New"}


def test_every_christmas_song_can_be_in_a_christmas_mix():
    christmas = {TABLE.titles[i] for i in TABLE.holiday.nonzero()[0]}
    assert names(mix("christmas songs", 100)) == christmas and "Thank God It's Christmas" in christmas
    catalog = Catalog({"Mariah Carey": by("Mariah Carey", "Santa Is Late", "Ordinary Song")})
    songs = mix("Mariah Carey christmas songs", 5, catalog=catalog)
    assert artists(songs) == ["Mariah Carey"] * 5 and "Santa Is Late" in names(songs)


@pytest.mark.parametrize("discovery", [0.5, 1])
def test_a_shortage_is_filled_before_songs_come_back(discovery):
    table = tiny(Ann=[f"Song {k}" for k in range(8)], Bob=["Seen", "Also Seen"])
    assert len(mix("grunge", 10, discovery, matcher=table)) == 10
    seen = [track.key for track in by("Bob", "Seen", "Also Seen")]
    assert artists(mix("grunge", 8, discovery, matcher=table, exclude=seen)) == ["Ann"] * 8


def test_a_named_artist_without_songs_is_treated_as_unknown():
    table = tiny(Ann=["Glow"], Bob=[])
    assert names(mix("Bob", matcher=table)) == {"Glow"}
