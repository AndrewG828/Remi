from dataclasses import replace
from pathlib import Path

import pytest

from remi_music.embed import HashingEmbedder
from remi_music.followup import change
from remi_music.history import TasteProfile
from remi_music.match import load_matcher
from remi_music.web.engine import Ranking

from .fakes import fake_catalog


def read(prompt):
    return load_matcher().read(prompt)


@pytest.mark.parametrize(("prompt", "name"), [
    ("can you make a playlist around SEVENTEEN's softer side", "SEVENTEEN"),
    ("TWICE's happy songs", "TWICE"),
    ("twice's happy songs", "TWICE"),
    ("Girls' Generation's bright classic hits", "Girls' Generation"),
    ("songs like KARA's sparkling dance-pop", "Kara"),
    ("Queen's greatest rock", "Queen"),
    ("a set around KISS OF LIFE", "KISS OF LIFE"),
])
def test_a_name_that_owns_music_is_an_artist(prompt, name):
    i = read(prompt)
    assert i.seed_artists == [name]
    assert not i.reference_tracks


@pytest.mark.parametrize("prompt", [
    "Summer's best songs", "my mother's favorite songs", "today's hits", "Today's biggest pop hits",
    "Winter's quiet side",
    "the world's best ballads", "Children's songs for bedtime", "music for the GYM", "Rock's best songs",
])
def test_everyday_owners_are_not_artists(prompt):
    assert not read(prompt).seed_artists


def test_a_song_keeps_its_title_next_to_a_group_of_that_name():
    assert [t.artist for t in read("songs like Kiss of Life by Sade").reference_tracks] == ["Sade"]


@pytest.mark.parametrize(("prompt", "genre", "group"), [
    ("second-gen style playlist", "k-pop", ""),
    ("second gen girl group songs", "k-pop", "k-pop girl groups"),
    ("fourth gen boy groups for the gym", "k-pop", ""),
    ("girl groups similar to Oh My Girl", "k-pop", "k-pop girl groups"),
    ("ten songs inspired by Sunmi's darker solo pop", "k-pop", "k-pop"),
    ("pop like Yoasobi", "j-pop", "j-pop"),
])
def test_pop_from_a_scene_stays_in_it(prompt, genre, group):
    asks = read(prompt).facets.asks
    assert all(genre in ask.genres for ask in asks) and len(asks) == 1
    assert not group or asks[0].style == group


@pytest.mark.parametrize("prompt", [
    "first gen college grad celebration songs", "second gen emo songs", "second generation immigrant songs",
    "girl groups like Little Mix", "dance pop like Shakira", "rap like Jay Park",
    "upbeat pop like Dua Lipa and Blackpink",
])
def test_other_requests_are_not_moved_to_a_scene(prompt):
    assert not {"k-pop", "k-pop dance", "j-pop"} & {g for ask in read(prompt).facets.asks for g in ask.genres}


def playlist(intent, **options):
    ranking = Ranking(Path("unused"), load_matcher)
    intent = replace(intent, length=10, discovery=1.0)
    return ranking.playlist(fake_catalog(), HashingEmbedder(), TasteProfile(), intent, **options)


@pytest.mark.parametrize(("prompt", "name", "artist"), [
    ("make a playlist that starts from View by SHINee and goes from there", "View", "SHINee"),
    ("start with Creep by Radiohead and keep it moody", "Creep", "Radiohead"),
    ("kick things off with Dreams by Fleetwood Mac", "Dreams", "Fleetwood Mac"),
])
def test_a_mix_opens_with_the_song_it_should_start_with(prompt, name, artist):
    tracks = [c.track for c in playlist(read(prompt))]
    assert len(tracks) == len({t.key for t in tracks}) == 10
    assert tracks[0].name.startswith(name) and tracks[0].artist == artist
    assert tracks[1].artist != artist


def test_a_song_only_compared_to_stays_out():
    i = read("songs like Creep by Radiohead")
    assert not i.facets.opening
    assert "Creep" not in [c.track.name for c in playlist(i) if c.track.artist == "Radiohead"]


def test_the_opening_song_respects_what_else_was_said():
    i = read("start with Creep by Radiohead")
    creep = playlist(i)[0].track
    assert creep.key not in {c.track.key for c in playlist(i, pinned=(creep,))}
    assert creep.key not in {c.track.key for c in playlist(i, less_keys=frozenset({creep.feedback_key}))}


def test_a_change_keeps_the_opening_song():
    i = change(read("start with Creep by Radiohead"), "make it sadder", read)
    assert playlist(i)[0].track.name == "Creep"
