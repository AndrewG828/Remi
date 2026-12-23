import pytest

from remi_music.match import load_matcher
from remi_music.rewording import reword


def read(prompt):
    return load_matcher().read(prompt)


def artists(prompt, n=10):
    from remi_music import mix

    m = load_matcher()
    return [c.track.artist for c in mix.build(m, m.request(m.read(prompt)), n)]


@pytest.mark.parametrize(("said", "meant"), [
    ("rap from Atlanta", "atlanta rap"),
    ("boy bands from Korea", "korean boy bands"),
    ("country from before the bro-country wave", "country , no bro-country, "),
    ("something to walk slowly to", "something to walk slow to"),
    ("rock but not just the hits", "rock  deep cuts "),
    ("techno, not too harsh or gloomy", "techno, not too harsh, not too gloomy"),
    ("electronic but not too retro sounding", "electronic but not too old"),
])
def test_other_words_for_what_is_known(said, meant):
    assert reword(said) == meant


@pytest.mark.parametrize("prompt", [
    "songs from Atlanta", "music from the 90s", "acid house from the 80s", "jazz before bed",
    "rock before the game", "modern bands that sound like the 70s", "songs that sound like summer",
    "a cinematic score", "calm or happy songs",
])
def test_what_needs_no_other_words_is_kept(prompt):
    assert reword(prompt) == prompt


@pytest.mark.parametrize(("prompt", "like"), [
    ("that Tyler Childers storytelling sound", True), ("more of that QOTSA sound", True),
    ("songs like the softer side of Metallica", True), ("songs that feel like old-school TLC", True),
    ("give me the softer side of Metallica", False), ("a playlist of Beyoncé", False),
])
def test_the_sound_of_an_artist_is_more_than_their_songs(prompt, like):
    found = read(prompt)
    assert found.seed_artists and found.facets.like == (found.seed_artists if like else [])


@pytest.mark.parametrize(("prompt", "name"), [
    ("Drake and friends", "Drake"), ("playlist based on MAMAMOO", "MAMAMOO"),
    ("bossa nova from João Gilberto and people like him", "João Gilberto"),
    ("Taylor Swift with a few similar artists mixed in", "Taylor Swift"),
    ("Selena and other 90s Tejano artists", "Selena"), ("songs by or like DAY6", "DAY6"),
    ("José José essentials plus other dramatic Latin ballad singers", "José José"),
    ("Joey Bada$$ and that modern boom bap lane", "Joey Bada$$"),
    ("a rock playlist around the riffy side of Royal Blood", "Royal Blood"),
    ("a playlist around AKMU and similar Korean pop acts", "AKMU"),
])
def test_an_artist_and_company_share_a_mix(prompt, name):
    heard = artists(prompt)
    assert 4 <= heard.count(name) <= 8 and len(set(heard)) > 2


@pytest.mark.parametrize("prompt", [
    "Beyoncé and Rihanna and similar singers", "mix SZA and Summer Walker and other r&b women",
])
def test_every_artist_in_a_list_shares_the_mix(prompt):
    found, heard = read(prompt), artists(prompt)
    assert found.facets.like == [] and all(2 <= heard.count(name) <= 4 for name in found.seed_artists)
    assert len(found.seed_artists) == 2 and len(set(heard)) > 4


@pytest.mark.parametrize("prompt", [
    "Drake and more hype for my boys", "Taylor Swift but no other pop artists",
    "only Johnny Cash songs and no other artists",
])
def test_an_artist_without_company_plays_alone(prompt):
    found = read(prompt)
    assert found.seed_artists and not found.facets.company and not found.facets.like


@pytest.mark.parametrize("prompt", [
    "more country in the lane of Dierks Bentley", "more of that polished Zedd sound",
    "rock like Queen and other bands of that time",
])
def test_a_lane_or_a_sound_is_a_comparison(prompt):
    found = read(prompt)
    assert found.facets.like == found.seed_artists != []


@pytest.mark.parametrize(("prompt", "name"), [
    ("big synthy electronic similar to Orbital", "Orbital"),
    ("gritty electro house like Gesaffelstein", "Gesaffelstein"),
    ("upbeat pop like George Michael", "George Michael"),
    ("polished dance-pop like Rina Sawayama", "Rina Sawayama"),
])
def test_a_comparison_outlasts_a_genre_its_artist_only_loosely_fits(prompt, name):
    heard = artists(prompt)
    assert 1 <= heard.count(name) <= 4 and len(set(heard)) > 5


@pytest.mark.parametrize("prompt", [
    "no Drake and friends", "rap without Drake and friends", "no Drake and other mumble rappers",
    "no Drake or Future and similar rappers",
])
def test_company_left_out_is_not_asked_for(prompt):
    found = read(prompt)
    assert "Drake" in found.exclude_artists and not found.facets.company


def test_an_artist_outlasts_a_genre_they_never_made():
    assert set(artists("the jazzy side of Kendrick Lamar")) == {"Kendrick Lamar"}
    assert "Jon Pardi" in artists("a playlist for a fan of Jon Pardi and artists in that same dancehall lane")


def test_a_decade_only_colors_what_sounds_like_a_newer_artist():
    assert read("80s-style synth like The Weeknd").facets.era is None
    assert read("80s songs like Madonna").facets.era == (1980, 1989)


def test_an_era_belongs_to_the_artist_it_is_named_with():
    found = read("that Janet Jackson velvet rope era feel")
    assert found.facets.like_sets == ["The Velvet Rope by Janet Jackson"]
    assert not read("something in the world of f(x), especially their Pink Tape era").facets.sets


def test_a_kind_of_recording_before_by_is_not_part_of_the_title():
    found = read("stuff like You & Me remix by Disclosure")
    assert [t.name for t in found.reference_tracks] == ["You & Me"] and found.facets.take is None
    assert [t.name for t in read("songs like Our Song by Taylor Swift").reference_tracks] == ["Our Song"]


def test_a_style_left_out_takes_its_kind_of_the_one_asked_for():
    f = read("techno that isn't too industrial or harsh").facets
    assert "industrial techno" in f.avoid_styles and "aggressive" in f.avoid_cues and f.genres == ["techno"]


def test_love_songs_without_the_ballads_are_still_latin():
    f = read("latin love songs but not the really syrupy ones").facets
    assert f.genres == ["latin pop"] and "ballad" in f.avoid_cues


def test_what_a_wish_is_rather_than_is_left_out():
    f = read("more the laid-back, mellow tracks than the hard stuff").facets
    assert "chill" in f.cues and "intense" in f.avoid_cues


def test_club_remixes_are_remixes():
    f = read("party rap with no club remixes").facets
    assert f.avoid_takes == ["remix"] and not f.avoid_cues
