"""How the sounds of a request belong together, what covers are of, and decades that are only a sound."""

from datetime import date

import pytest

from remi_music import vocab
from remi_music.wording import styles

from .sample import sample_matcher

NOW = date.today().year


def facets(prompt):
    return sample_matcher().read(prompt).facets


def sounds(prompt):
    return [(ask.genres[0], *ask.also[:1]) for ask in facets(prompt).asks]


@pytest.mark.parametrize(("prompt", "main", "other"), [
    ("country songs with a trap beat", "country", "trap"), ("hip hop with rock guitars", "hip-hop", "rock"),
    ("folk with a touch of soul", "folk", "soul"), ("jazz with a touch of hip hop", "jazz", "hip-hop"),
    ("k-pop with hip hop influence", "k-pop", "hip-hop"), ("hip hop with soul samples", "hip-hop", "soul"),
    ("rap over jazz beats", "hip-hop", "jazz"), ("gospel influenced pop", "pop", "gospel"),
    ("funk-infused house", "house", "funk"), ("celtic house", "house", "celtic"),
    ("bluesy country", "country", "blues"),
    ("trappy r&b", "rnb", "trap"), ("piano heavy pop ballads", "pop ballad", "piano"),
    ("folk meets hip hop", "folk", "hip-hop"), ("metal mixed with country", "metal", "country"),
    ("rock with blues guitar", "rock", "electric blues"),
])
def test_two_sounds_in_one_song(prompt, main, other):
    assert sounds(prompt) == [(main, other)]


@pytest.mark.parametrize(("prompt", "expected"), [
    ("jazz and house", ["jazz", "house"]), ("jazz, house", ["jazz", "house"]),
    ("jazz/house", ["jazz", "house"]), ("jazz house", ["nu jazz"]), ("pop/rock", ["pop rock"]),
    ("chill jazz/house and pop/punk", ["jazz", "house", "pop punk"]),
    ("country or rock for the car", ["country", "rock"]),
    ("90s hip hop r&b", ["hip-hop", "rnb"]),
    ("salsa bachata party", ["salsa", "bachata"]), ("jazz soul dinner", ["jazz", "soul"]),
    ("rock with piano", ["rock"]), ("hip hop with minimal beats", ["hip-hop"]),
])
def test_a_list_of_sounds_stays_one(prompt, expected):
    assert sounds(prompt) == [(name,) for name in expected]


def test_the_sound_of_an_instrument_belongs_to_the_style():
    assert [ask.style for ask in facets("house with jazz piano").asks] == ["jazz house"]
    assert facets("house with jazz piano").sets == ["piano"]
    assert [ask.style for ask in facets("sad piano ballads").asks] == ["piano ballads"]


@pytest.mark.parametrize(("prompt", "styles"), [
    ("deep and tech house", ["deep house", "tech house"]),
    ("death and black metal", ["death metal", "black metal"]),
    ("classic and southern rock", ["classic rock", "southern rock"]),
    ("progressive and melodic house", ["progressive house", "melodic house"]),
    ("east coast and west coast hip hop", ["east coast hip hop", "west coast hip-hop"]),
    ("modern hip hop and classic soul", ["2020s rap", "classic soul"]),
    ("chill and deep house", ["deep house"]),
    ("nu / alt / rap metal", ["nu metal", "alternative metal", "rap metal"]),
    ("jazz and deep house", ["jazz", "deep house"]), ("folk and indie rock", ["folk", "indie rock"]),
])
def test_sounds_that_share_the_end_of_a_name(prompt, styles):
    assert [ask.style or ask.genres[0] for ask in facets(prompt).asks] == styles


@pytest.mark.parametrize(("prompt", "years"), [
    ("modern bachata", 16), ("modern country", 16), ("contemporary jazz from now", 16), ("modern pop", 11),
    ("modern reggaeton", 11), ("modern r&b", 11),
])
def test_modern_reaches_further_back_where_styles_change_slowly(prompt, years):
    assert facets(prompt).era[0] in (NOW - years, NOW - 2) and facets(prompt).era[1] == NOW + 1


@pytest.mark.parametrize("prompt", ["modern and classic country", "classic country and modern country"])
def test_new_songs_of_one_sound_and_old_ones_of_another(prompt):
    f = facets(prompt)
    eras = {ask.genres[0]: ask.era for ask in f.asks}
    assert not f.era and eras == {"modern country": (NOW - 16, NOW + 1), "classic country": None}


@pytest.mark.parametrize(("prompt", "style"), [
    ("jazz meets hip hop", "jazz rap"), ("hip hop mixed with jazz", "jazz rap"),
    ("metal and classical fusion", "symphonic metal"), ("latin and hip hop fusion", "latin hip hop"),
    ("jazz fusion", "jazz fusion"), ("folk with electronic beats", "folktronica"),
    ("house with african drums", "afro house"), ("edm meets rock", "electronic rock"),
    ("country but make it rock", "country rock"), ("pop with a jazzy feel", "jazz pop"),
])
def test_a_blend_with_a_name_of_its_own(prompt, style):
    ask, = facets(prompt).asks
    assert ask.style == style and ask.genres and not ask.also


def test_every_named_blend_is_a_style_remi_knows():
    named = vocab._fusions()
    assert not [name for name in named.values() if name not in styles().names]
    assert vocab.fusion("jazz", "hip-hop") == vocab.fusion("hip-hop", "jazz")
    assert not vocab.fusion("smooth jazz", "trap")


@pytest.mark.parametrize(("prompt", "expected"), [
    ("christmas jazz", [("holiday", "jazz")]), ("rock christmas songs", [("holiday", "rock")]),
    ("jazz for christmas eve", [("holiday", "jazz")]),
    ("lofi versions of christmas songs", [("holiday", "lo-fi")]),
    ("pop and soul for christmas", [("holiday", "pop"), ("holiday", "soul")]),
    ("jazz, no christmas songs", [("jazz",)]), ("christmas songs", [("holiday",)]),
])
def test_christmas_comes_before_the_style(prompt, expected):
    assert sounds(prompt) == expected


@pytest.mark.parametrize(("prompt", "expected", "take", "era"), [
    ("metal covers of pop songs", [("metal",)], "cover", None), ("covers of 80s songs", [], "cover", None),
    ("orchestral versions of pop songs", [("orchestral",)], "cover", None),
    ("remixes of 80s songs", [], "remix", None),
    ("modern covers of 60s songs", [], "cover", (NOW - 11, NOW + 1)),
    ("piano covers of disney songs", [("disney", "piano")], "cover", None),
    ("80s covers", [], "cover", (1980, 1989)),
])
def test_covers_are_of_songs_with_another_sound_and_age(prompt, expected, take, era):
    f = facets(prompt)
    assert (sounds(prompt), f.take, f.era) == (expected, take, era)


@pytest.mark.parametrize(("prompt", "era"), [
    ("new songs that sound like the 80s", (NOW - 7, NOW + 1)),
    ("new songs with 70s guitars", (NOW - 7, NOW + 1)),
    ("current pop songs with 80s drum machines", None),
    ("songs from 2015 that sound like the 80s", (2015, 2015)),
    ("retro kpop with an 80s sound", None), ("songs that sound like the 80s", (1980, 1989)),
    ("synthpop with 80s drum machines", (1980, 1989)), ("old songs that sound modern", (1900, 1999)),
    ("songs that sound modern", (NOW - 11, NOW + 1)),
    ("songs from the 80s with a modern sound", (1980, 1989)),
    ("hip hop that samples 70s soul", None), ("rap with samples from old songs", None),
    ("70s soul", (1970, 1979)),
])
def test_a_decade_can_be_only_a_sound(prompt, era):
    f = facets(prompt)
    assert f.era == era or era == (1970, 1979) and f.asks[0].style == "70s soul"


@pytest.mark.parametrize("change", ["only from the 2010s", "more upbeat", "no pop"])
def test_a_change_keeps_what_is_mixed_in(change):
    ask, = sample_matcher().read(f"country with a trap beat → {change}").facets.asks
    assert (ask.genres, ask.also) == (["country"], ["trap"])


@pytest.mark.parametrize(("prompt", "expected"), [
    ("80s synthpop and modern indie that sounds like it", ["synthpop"]),
    ("disco and indie inspired by it", ["disco"]),
    ("80s synthpop and modern indie", []),
])
def test_one_sound_can_be_like_the_other(prompt, expected):
    one, other = facets(prompt).asks
    assert (one.also, other.also) == ([], expected)


@pytest.mark.parametrize(("prompt", "genre", "also"), [
    ("modern indie that sounds like 80s synthpop", "indie rock", ["synthpop"]),
    ("k-pop which sounds a bit like disco", "k-pop", ["disco"]),
    ("modern r&b that sounds like 90s r&b", "contemporary rnb", ["90s rnb"]),
    ("techno reminiscent of the blues", "techno", ["blues"]),
    ("rap that sounds like jazz", "jazz rap", []),
])
def test_a_song_can_have_the_sound_of_another_style(prompt, genre, also):
    ask, = facets(prompt).asks
    assert (ask.genres[0], ask.also) == (genre, also)


@pytest.mark.parametrize(("prompt", "second"), [
    ("celtic folk and punk", "celtic punk"), ("celtic folk, punk", "punk"),
    ("progressive house and trance", "trance"),
])
def test_two_sounds_can_share_a_word(prompt, second):
    ask = facets(prompt).asks[1]
    assert (ask.style or ask.genres[0]) == second


def test_a_change_takes_back_what_is_mixed_in():
    ask, = sample_matcher().read("country with a trap beat → no trap").facets.asks
    assert (ask.genres, ask.also) == (["country"], [])


@pytest.mark.parametrize(("prompt", "expected"), [
    ("jazz and soul for when we meet the parents", [("jazz",), ("soul",)]),
    ("rock and pop for a swim meet", [("rock",), ("pop",)]), ("jazz fusion and salsa", [("jazz fusion",),
    ("salsa",)]),
    ("boy meets girl, country and pop", [("country",), ("pop",)]),
    ("rock over pop", [("rock",)]), ("I prefer rap over jazz", [("hip-hop",)]),
    ("rap over jazz", [("hip-hop", "jazz")]),
    ("a blend of country and trap", [("country", "trap")]),
    ("a country and trap crossover", [("country", "trap")]),
])
def test_what_joins_two_sounds_stands_between_them(prompt, expected):
    assert [x[:2] for x in sounds(prompt)] == expected


@pytest.mark.parametrize(("prompt", "genre", "new"), [
    ("new songs that sound like the 80s", "synthpop", True), ("80s vibes but new", "synthpop", True),
    ("modern bands that sound like the 70s", "disco", True),
    ("music from today with a 60s feel", "classic soul", True),
    ("80s vibes for my new apartment", None, False), ("a new playlist with 80s vibes", None, False),
    ("80s vibes for today's barbecue", None, False),
])
def test_new_songs_with_the_sound_of_a_decade(prompt, genre, new):
    f = facets(prompt)
    assert [a.genres[0] for a in f.asks] == [genre] * new
    assert (f.era[0] >= NOW - 11) == new


def test_a_decade_refused_as_years_is_still_a_sound():
    f = facets("70s inspired disco, no actual 70s songs")
    assert not f.era and f.avoid_eras == [(1970, 1979)] and "disco" in f.genres
