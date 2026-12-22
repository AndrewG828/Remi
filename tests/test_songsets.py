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
@max martin|songs by max martin	producer
Blank Space	Taylor Swift
@metro boomin|metro	producer
Mask Off	Future
@saxophone|sax|sax solo	sound
Careless Whisper	George Michael
@piano	sound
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
