"""Requests for songs by where they're from: films, producers, instruments, lists, title words."""

import pytest

from remi_music import songsets
from remi_music.match import Matcher
from remi_music.mix import build
from remi_music.models import Facets, Intent

from .sample import sample_matcher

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
])
def test_names_are_understood_in_context(sets, prompt, wanted):
    assert facets(sets, prompt).sets == wanted


@pytest.mark.parametrize("prompt", [
    "songs to beat the heat",  # an ordinary word, not the film
    "rocky mountain road trip",
    "piano for studying",  # a genre label of its own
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
    assert set(listed) <= set(out)  # four songs by one artist, past the usual limit


def test_title_words(sets):
    a = sets.atlas
    word = a.titles[0].split()[0].lower()
    i = sets.read(f'songs with "{word}" in the title')
    assert i.facets.titled == [word]
    assert all(word in c.track.name.lower() for c in build(sets, sets.request(i), 5))


def test_every_shipped_collection_reads_back():
    songsets.song_sets.cache_clear()
    songsets.by_name.cache_clear()
    songsets._table.cache_clear()
    table = songsets.by_name()
    assert table, "resources/collections.tsv is missing or empty"
    kinds = {"film", "show", "game", "event", "producer", "sound", "list"}
    assert all(s.kind in kinds and s.songs for s in table.values())


def test_facets_survive_a_round_trip():
    i = Intent(facets=Facets(sets=["saxophone"], titled=["moon"]))
    assert i.facets and Facets() != i.facets
