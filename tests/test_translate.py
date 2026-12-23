"""Requests written in other languages, and English ones that share words with them."""

import pytest

from remi_music.translate import language

from .sample import sample_matcher


def read(prompt):
    return sample_matcher().read(prompt).facets


@pytest.mark.parametrize(("prompt", "code"), [
    ("música para estudiar sin letra", "es"), ("musica para estudiar sin letra", "es"),
    ("sem músicas tristes para mim", "pt"), ("des chansons pour danser", "fr"),
    ("Musik für den Abend und mich", "de"),
    ("una cena con i nonni", "it"), ("rock para la cena sin letra, dos horas", "es"),
    ("공부할 때 듣는 음악", "ko"), ("夜のドライブ", "ja"),
    ("songs to die for", None), ("sin city soundtrack", None), ("para dance music", None),
    ("driving in LA, la la land", None), ("the best songs para bailar", None), ("la isla bonita", None),
    ("I want sad songs in Spanish, por favor", None),
])
def test_which_language_a_request_is_in(prompt, code):
    assert language(prompt) == code


@pytest.mark.parametrize(("prompt", "english"), [
    ("rock para la cena sin letra, dos horas", "rock for dinner, no vocals, 2 hours"),
    ("공부할 때 들을 가사 없는 음악 두 시간", "studying music, no vocals, 2 hours"),
    ("勉強用の音楽、歌なしで二時間", "studying music, no vocals, 2 hours"),
    ("rap para una fiesta, sin malas palabras", "rap for a party, clean"),
    ("rock para una fiesta, los 80 y 90", "rock for a party, 80s and 90s"),
    ("rock per una festa, anni 60", "rock for a party, 60s"),
    ("rock pour une soirée entre amis, années 80", "rock for a party, 80s"),
    ("jazz für das Abendessen, 90er, ohne Gesang", "jazz for dinner, 90s, no vocals"),
])
def test_the_same_request_in_english(prompt, english):
    said, wanted = read(prompt), read(english)
    for name in ("genres", "cues", "era", "vocals", "minutes", "clean"):
        assert getattr(said, name) == getattr(wanted, name), name


@pytest.mark.parametrize(("prompt", "genres", "refused"), [
    ("Rock para mi novia, pero sin reggaetón", {"rock"}, "reggaeton"),
    ("Musik für das Auto, bitte keine Countrymusik, kein rap", set(), "hip-hop"),
    ("jazz per una cena, niente rap", {"jazz"}, "hip-hop"),
    ("une playlist rock pour danser, mais pas de rap", {"rock"}, "hip-hop"),
])
def test_refusals(prompt, genres, refused):
    f = read(prompt)
    assert {*f.genres} == genres and refused in f.avoid_genres


def test_refusing_some_songs_is_not_refusing_the_language():
    f = read("canciones para llorar, sin canciones alegres")
    assert "happy" in f.avoid_cues and "sad" in f.cues and not f.avoid_languages


def test_names_and_glue_words_are_left_alone():
    i = sample_matcher().read("una lista con canciones de Shakira para mi hermana, pero sin Bad Bunny")
    assert not {"una", "con", "para", "mi", "pero"} & {*i.facets.words}
    assert "words" not in i.exclude_artists


@pytest.mark.parametrize(("prompt", "cue"), [
    ("traurige lieder", "sad"), ("canzoni tristi", "sad"), ("bossa nova pra relaxar", "chill"),
])
def test_two_words_are_enough_without_english_ones(prompt, cue):
    assert cue in read(prompt).cues


def test_foreign_words_are_no_misspelled_names():
    i = sample_matcher().read("stell mir was zum laufen zusammen")
    assert not i.seed_artists
    assert sample_matcher().read("canciones como las de Queen").facets.like == ["Queen"]
    assert sample_matcher().read("rock ohne Queen").exclude_artists == ["Queen"]
