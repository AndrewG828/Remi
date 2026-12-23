"""Requests for songs by where they're from: films, producers, instruments, lists, title words."""

import pytest

from remi_music import songsets
from remi_music.atlas import Atlas
from remi_music.match import Matcher
from remi_music.mix import build
from remi_music.models import Facets, Intent

from .sample import artist, sample_matcher
from .sample import song as songs_row

SETS = """@night drive movie|the night drive	film
Dreams	Tame Impala
@rocky	film
Eye of the Tiger	Survivor
@heat	film
Heat Song	Somebody
@star wars	film
The Imperial March	John Williams
@the hunger games|hunger games	film
Safe & Sound	Taylor Swift
@the bear	show
New Noise	Refused
@friends	show
I'll Be There for You	The Rembrandts
@cars	film
Life Is a Highway	Rascal Flatts
@prom|prom songs	event
Time After Time	Cyndi Lauper
@father daughter dance|father daughter	event
My Girl	The Temptations
@queen covers|queen	producer
Dreams	Tame Impala
@a cappella|vocals only	sound
Hello	Adele
@songs everybody knows	list
Dancing Queen	ABBA
@max martin|songs by max martin	producer
Blank Space	Taylor Swift
@metro boomin|metro	producer
Mask Off	Future
@saxophone|sax|sax solo	sound
Careless Whisper	George Michael
@piano	sound
Hello	Adele
@a trumpet	sound
Hello	Adele
@string section|rock with strings|songs with strings	sound
Hello	Adele
@shrek	film
Hello	Adele
@top gun	film
Hello	Adele
@home alone	film
Hello	Adele
@just dance	game
Hello	Adele
@scarface|scarface movie	film
Hello	Adele
@cats the musical	film
Memory	Elaine Paige
@scream movie	film
Red Right Hand	Nick Cave
@one hit wonders|one-hit wonders	list
Come On Eileen	Dexys Midnight Runners
"""


@pytest.fixture
def sets(tmp_path, monkeypatch):
    """Swap the shipped collections for a few whose songs the sample has."""
    a = sample_matcher().atlas
    rows = SETS.splitlines()
    queen = [a.titles[i] for i in a.artist_songs(sample_matcher().names.find("Queen"))][:4]
    rows += ["@big queen movie	film", *(f"{t}\tQueen" for t in queen)]
    (tmp_path / "resources").mkdir()
    (tmp_path / "resources" / "collections.tsv").write_text("\n".join(rows), encoding="utf-8")
    monkeypatch.setattr(songsets, "files", lambda package: tmp_path)
    songsets.song_sets.cache_clear()
    songsets.by_name.cache_clear()
    songsets._table.cache_clear()
    yield Matcher(a)
    songsets.song_sets.cache_clear()
    songsets.by_name.cache_clear()
    songsets._table.cache_clear()


def facets(matcher: Matcher, prompt: str) -> Facets:
    return matcher.read(prompt).facets


@pytest.mark.parametrize(("prompt", "wanted"), [
    ("songs from Night Drive Movie", ["night drive movie"]),
    ("the Rocky soundtrack", ["rocky"]),
    ("music from the movie Heat", ["heat"]),
    ("songs produced by Max Martin", ["max martin"]),
    ("a max martin playlist", ["max martin"]),
    ("80s songs with a killer sax solo", ["saxophone"]),
    ("Songs with saxophones", ["saxophone"]),
    ("love songs with piano", ["piano"]),
    ("one-hit wonders", ["one hit wonders"]),
    ("hard bop with lots of trumpet", ["a trumpet"]), ("jazz with a trumpet", ["a trumpet"]),
    ("trumpet players", []), ("songs from the scarface movie", ["scarface"]),
    ("top gun and shrek songs", ["top gun", "shrek"]),
    ("scarface, top gun and shrek songs", ["scarface", "top gun", "shrek"]),
])
def test_names_are_understood_in_context(sets, prompt, wanted):
    assert facets(sets, prompt).sets == wanted


@pytest.mark.parametrize("prompt", [
    "songs to beat the heat",
    "rocky mountain road trip",
    "piano for studying",
])
def test_ordinary_words_stay_ordinary(sets, prompt):
    f = facets(sets, prompt)
    assert not f.sets and not f.like_sets


@pytest.mark.parametrize(("prompt", "wanted", "like"), [
    ("My son loves Rocky, happy songs for the car", ["rocky"], []),
    ("My daughter is obsessed with Cars and Shrek", ["cars", "shrek"], []),
    ("We just watched Friends and want something calm", [], ["friends"]),
    ("my friend loves Queen", [], []), ("we saw Queen live", [], []),
])
def test_films_that_children_love_and_shows_somebody_watched(sets, prompt, wanted, like):
    f = facets(sets, prompt)
    assert (f.sets, f.like_sets) == (wanted, like)


@pytest.mark.parametrize(("prompt", "wanted"), [
    ("songs from star wars", ["star wars"]),
    ("music from star wars and the hunger games", ["star wars", "the hunger games"]),
    ("anything from the bear please", ["the bear"]),
    ("songs from cars", ["cars"]),
    ("music for the bear", []),
    ("songs from friends and family", []),
    ("star wars playlist", ["star wars"]), ("top gun songs", ["top gun"]), ("home alone songs", []),
    ("just dance songs", []), ("songs from top gun and shrek", ["top gun", "shrek"]),
    ("songs from top gun and home", ["top gun"]),
    ("the hunger games", ["the hunger games"]),
])
def test_titles_in_lower_case_count_where_only_a_title_fits(sets, prompt, wanted):
    assert facets(sets, prompt).sets == wanted


@pytest.mark.parametrize(("prompt", "wanted"), [
    ("music like in star wars", ["star wars"]),
    ("something like in the hunger games", ["the hunger games"]),
    ("a drive like in the old days", []),
    ("shrek vibes", ["shrek"]), ("scarface movie vibes", ["scarface"]), ("heat vibes", []),
])
def test_like_in_a_film_compares_to_it(sets, prompt, wanted):
    assert facets(sets, prompt).like_sets == wanted


@pytest.mark.parametrize(("prompt", "wanted"), [
    ("queen covers", []),
    ("queen songs", []),
    ("songs by queen", []),
    ("songs written by queen", ["queen covers"]),
    ("songs queen wrote", ["queen covers"]),
    ("songs by max martin", ["max martin"]),
    ("max martin type beats", ["max martin"]),
])
def test_an_artist_is_not_what_they_wrote_for_others(sets, prompt, wanted):
    assert facets(sets, prompt).sets == wanted


def test_an_event_is_also_a_mood(sets):
    f = facets(sets, "songs for prom")
    assert f.sets == ["prom"] and f.cues and f.moments
    f = facets(sets, "happy songs, no prom songs")
    assert f.avoid_sets == ["prom"] and "romantic" not in f.cues
    assert not facets(sets, "father daughter road trip").sets


@pytest.mark.parametrize("prompt", ["rock with strings", "rock with a string section"])
def test_a_sound_leaves_the_style_it_is_in(sets, prompt):
    f = facets(sets, prompt)
    assert f.sets == ["string section"] and [ask.genres[0] for ask in f.asks] == ["rock"]


@pytest.mark.parametrize(("prompt", "sets_named", "like"), [
    ("star wars piano", ["star wars"], []), ("star wars battle music", ["star wars"], []),
    ("songs from the bear season 2", ["the bear"], []), ("songs like the ones from shrek", [], ["shrek"]),
])
def test_what_follows_a_title_belongs_to_it(sets, prompt, sets_named, like):
    f = facets(sets, prompt)
    assert (f.sets, f.like_sets) == (sets_named, like)


def test_words_that_say_more_than_a_collection(sets):
    f = facets(sets, "female vocals only")
    assert f.vocals == "f" and not f.sets
    assert facets(sets, "songs everybody knows").popularity == 1


def test_like_a_film_is_not_only_the_film(sets):
    f = facets(sets, "something like the Rocky soundtrack")
    assert f.like_sets == ["rocky"] and not f.sets


def test_negated_collections_are_left_out(sets):
    request = sets.request(sets.read("classic rock, nothing from Big Queen Movie"))
    assert request.facets.avoid_sets == ["big queen movie"]
    out = [c.track.name for c in build(sets, request, 10)]
    listed = {title for title, _ in songsets.by_name()["big queen movie"].songs}
    assert out and not listed & set(out)


def test_a_soundtrack_comes_first_whoever_sings_it(sets):
    request = sets.request(sets.read("songs from Big Queen Movie"))
    out = [c.track.name for c in build(sets, request, 8)]
    listed = [title for title, _ in songsets.by_name()["big queen movie"].songs]
    assert set(listed) <= set(out)


@pytest.fixture
def listing(tmp_path, monkeypatch):
    """A matcher for the given songs, with only the given collections."""
    tables = (songsets.song_sets, songsets.albums, songsets.by_name, songsets._table)

    def make(rows, *lines):
        (tmp_path / "resources").mkdir()
        (tmp_path / "resources" / "collections.tsv").write_text("\n".join(lines), encoding="utf-8")
        monkeypatch.setattr(songsets, "files", lambda package: tmp_path)
        for table in tables:
            table.cache_clear()
        return Matcher(Atlas(rows))

    yield make
    for table in tables:
        table.cache_clear()


def test_few_songs_of_a_style_with_an_instrument_come_first_and_others_of_it_follow(listing):
    rows = [artist(1, "Loud", genres="metal"),
            *(songs_row(k, f"Riff {k}", 1990, "metal 9", "972") for k in range(10, 40)),
            artist(2, "Quiet"), *(songs_row(k, f"Air {k}", 1990, "pop 9", "333") for k in range(50, 100))]
    listed = ["Riff 38\tLoud", "Riff 39\tLoud", *(f"Air {k}\tQuiet" for k in range(50, 100))]
    matcher = listing(rows, "@a violin|violins\tsound", *listed)
    few = [c.track.name for c in build(matcher, matcher.request(matcher.read("metal with violins")), 8)]
    many = [c.track.name for c in build(matcher, matcher.request(matcher.read("pop with violins")), 8)]
    assert len(few) == 8 and {"Riff 38", "Riff 39"} <= set(few)
    assert all(name.startswith("Riff") for name in few)
    assert len(many) == 8 and all(name.startswith("Air") for name in many)


def test_an_instrument_brings_in_no_other_style_while_there_are_enough_songs(listing):
    rows = [row for k in range(1, 81) for row in (
        artist(k, f"Act {k}", genres="house" if k <= 40 else "pop"),
        songs_row(k, f"Tune {k}", 1995, "house 9" if k <= 40 else "pop 9,house 4"))]
    matcher = listing(rows, "@a trumpet|trumpets\tsound", *(f"Tune {k}\tAct {k}" for k in range(1, 81)))
    request = matcher.request(matcher.read("house with trumpets"))
    allowed = matcher.score(request, size=10)[1]
    assert allowed[:40].all() and not allowed[40:].any()


def test_a_gospel_choir_sings_gospel_unless_a_song_only_has_one(listing):
    rows = [row for k in range(1, 61) for row in (
        artist(k, f"Act {k}", genres="gospel"),
        songs_row(k, f"Praise {k}", 1995, "gospel 9", marks="H3" if k == 7 else "3"))]
    listed = [f"Praise {k}\tAct {k}" for k in range(1, 61)]
    matcher = listing(rows, "@gospel choir|a gospel choir\tsound", *listed)
    asks = {prompt: [ask.genres[0] for ask in matcher.read(prompt).facets.asks]
            for prompt in ("uplifting gospel choir songs", "rock songs with a gospel choir",
                           "songs with a gospel choir")}
    assert [*asks.values()] == [["gospel"], ["rock"], []]
    allowed = matcher.score(matcher.request(matcher.read("uplifting gospel choir songs")), size=10)[1]
    assert not allowed[6] and allowed.sum() == 59


@pytest.mark.parametrize(("style", "listed", "sung_by_two"), [("country", 45, 45), ("k-pop", 3, 13)])
def test_duets_are_songs_two_people_sing_before_those_with_a_guest(listing, style, listed, sung_by_two):
    rows = [row for k in range(1, 81) for row in (
        artist(k, f"Act {k}", genres=style),
        songs_row(k, f"Tune {k}", 1995, f"{style} 9", guests="Someone Else" if k > 70 else ""))]
    matcher = listing(rows, "@duets\ttake", *(f"Tune {k}\tAct {k}" for k in range(1, listed + 1)))
    request = matcher.request(matcher.read(f"{style} duets"))
    assert matcher.score(request, size=5)[1].sum() == sung_by_two
    mix = {c.track.name for c in build(matcher, request, 5)}
    assert len(mix) == 5 and len(mix & {f"Tune {k}" for k in range(1, listed + 1)}) == min(listed, 5)


def test_no_duets_leaves_out_every_song_of_two(listing):
    rows = [row for k in range(1, 41) for row in (
        artist(k, f"Act {k}", genres="country"),
        songs_row(k, f"Tune {k}", 1995, "country 9", guests="Someone Else" if k > 30 else ""))]
    matcher = listing(rows, "@duets\ttake", *(f"Tune {k}\tAct {k}" for k in range(1, 11)))
    allowed = matcher.score(matcher.request(matcher.read("country, no duets")), size=5)[1]
    assert allowed.nonzero()[0].tolist() == list(range(10, 30))


def test_title_words(sets):
    a = sets.atlas
    word = a.titles[0].split()[0].lower()
    i = sets.read(f'songs with "{word}" in the title')
    assert i.facets.titled == [word]
    assert all(word in c.track.name.lower() for c in build(sets, sets.request(i), 5))


def test_every_shipped_collection_reads_back():
    for cached in (songsets.song_sets, songsets.albums, songsets.by_name, songsets._table):
        cached.cache_clear()
    table = songsets.by_name()
    assert table, "resources/collections.tsv is missing or empty"
    kinds = {"film", "show", "game", "album", "event", "producer", "sound", "list", "take"}
    assert all(s.kind in kinds and s.songs for s in table.values())


def test_facets_survive_a_round_trip():
    i = Intent(facets=Facets(sets=["saxophone"], titled=["moon"]))
    assert i.facets and Facets() != i.facets


@pytest.mark.parametrize(("prompt", "wanted"), [
    ("my kids love shrek", ["shrek"]),
    ("my daughter is obsessed with shrek and scarface", ["shrek", "scarface"]),
    ("My kids are obsessed with Cars and Shrek", ["cars", "shrek"]), ("my son loves trains", []),
    ("songs from my friends", []), ("songs from friends", ["friends"]),
    ("songs from friends and shrek", ["friends", "shrek"]), ("songs from cars and rocky", ["cars", "rocky"]),
    ("songs from rocky 1976", ["rocky"]), ("songs used in the bear", ["the bear"]),
    ("rocky themes", ["rocky"]),
    ("songs from scarface", ["scarface"]), ("mix for my vocals only choir", []),
    ("songs from cats", ["cats the musical"]), ("cats vibes", []), ("songs from scream", []),
])
def test_more_places_where_only_a_title_fits(sets, prompt, wanted):
    assert facets(sets, prompt).sets == wanted


@pytest.mark.parametrize(("prompt", "song", "film"), [
    ("songs like Friends by Marshmello", "FRIENDS", False), ("songs like Cars by Gary Numan", "Cars", False),
    ("songs like Cars", "Cars", False), ("songs like the ones from cars", "", True),
    ("songs from Cars", "", True),
])
def test_a_song_with_the_name_of_a_film(sets, monkeypatch, prompt, song, film):
    rows = [artist(1, "Marshmello", 5_000_000), songs_row(11, "FRIENDS", pop=80),
            artist(2, "Gary Numan", 900_000), songs_row(21, "Cars", pop=80)]
    i = Matcher(Atlas(rows)).read(prompt)
    assert [t.name for t in i.reference_tracks] == [song] * bool(song)
    assert bool(i.facets.sets or i.facets.like_sets) == film


@pytest.mark.parametrize(("fans", "film"), [(9_000, True), (2_000_000, False)])
def test_a_film_comes_before_an_artist_hardly_anybody_knows(sets, fans, film):
    m = Matcher(Atlas([artist(1, "Shrek", fans), songs_row(11, "Alive")]))
    assert m.read("shrek songs").facets.sets == ["shrek"] * film
    assert m.read("songs by Shrek").seed_artists == ["Shrek"]


def test_an_artist_whose_name_ends_like_a_collection(sets):
    m = Matcher(Atlas([artist(1, "Pearl Sax", 3_000_000), songs_row(11, "Alive"), artist(2, "Metro", 1_000)]))
    i = m.read("pearl sax songs")
    assert i.seed_artists == ["Pearl Sax"] and not i.facets.sets
    assert m.read("songs with sax").facets.sets == ["saxophone"]


@pytest.mark.parametrize(("prompt", "names", "collections"), [
    ("songs by The Pianos", ["The Pianos"], []), ("The Pianos", ["The Pianos"], []),
    ("songs by the pianos", ["The Pianos"], []), ("songs with pianos", [], ["piano"]),
    ("songs by The Hunger Games", ["The Hunger Games"], []), ("The Hunger Games", ["The Hunger Games"], []),
    ("songs from The Hunger Games", [], ["the hunger games"]),
])
def test_songs_by_an_artist_who_is_called_like_a_collection(sets, prompt, names, collections):
    rows = [artist(1, "The Pianos", 130_000), songs_row(11, "Alive"),
            artist(2, "The Hunger Games", 90_000), songs_row(21, "Dead")]
    i = Matcher(Atlas(rows)).read(prompt)
    assert (i.seed_artists, i.facets.sets) == (names, collections)


@pytest.mark.parametrize("prompt", [
    "songs by the cast of shrek", "songs from the original cast of Shrek", "shrek cast recording",
])
def test_the_cast_of_a_film_sings_its_songs(sets, prompt):
    assert facets(sets, prompt).sets == ["shrek"]
