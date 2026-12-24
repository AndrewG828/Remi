"""Requests that name a song, an artist or what to leave out in ways people write them."""

import pytest

from remi_music.match import load_matcher


def read(prompt):
    return load_matcher().read(prompt)


@pytest.mark.parametrize(("prompt", "title", "artist"), [
    ("more like orbital's halcyon", "halcyon", "Orbital"),
    ("night drive synthwave like kavinsky's nightcall", "Nightcall", "Kavinsky"),
    ("make me a playlist like codeine crazy future", "Codeine Crazy", "Future"),
    ("Could I get ten songs like IU's “Jam Jam,” playful and slightly off-kilter?", "Jam Jam", "IU"),
    ("a western swing set that starts with Bob Wills’s “Stay a Little Longer.”", "Stay a Little Longer",
     "Bob Wills"),
    ("ten bleak, sludge-heavy tracks in the vein of Melvins’ “Honey Bucket”", "Honey Bucket", "Melvins"),
])
def test_a_song_is_its_artists_however_it_is_put(prompt, title, artist):
    i = read(prompt)
    assert [(t.name, t.artist) for t in i.reference_tracks] == [(title, artist)]
    assert i.seed_artists == [artist]


@pytest.mark.parametrize(("prompt", "like"), [
    ("ten jagged, playful hyperpop picks around SOPHIE's sound", "SOPHIE"),
    ("hyperpop in SOPHIE's lane", "SOPHIE"),
    ("a bachata playlist for dancing with my cousins, think Romeo Santos", "Romeo Santos"),
    ("ten songs in Minnie Riperton's airy, psychedelic-soul world", "Minnie Riperton"),
    ("anthemic rock en español for a road trip, maybe Soda Stereo", "Soda Stereo"),
])
def test_an_artist_can_be_an_example(prompt, like):
    assert read(prompt).facets.like == [like]


@pytest.mark.parametrize(("prompt", "seeds", "left_out"), [
    ("glam metal party anthems, no poison", [], ["Poison"]),
    ("outlaw country songs for desert drives, no waylon", [], ["Waylon Jennings"]),
    ("kano grime anthems, no dizzee", ["Kano"], ["Dizzee Rascal"]),
    ("sunny 1990s country songs that aren't slow ballads or Shania Twain hits", [], ["Shania Twain"]),
    ("rock songs, no love songs", [], []),
    ("i think drake is overrated, play kendrick", ["Kendrick Lamar"], ["Drake"]),
    ("bass-heavy trap for the gym", [], []),
])
def test_a_name_is_read_in_its_setting(prompt, seeds, left_out):
    i = read(prompt)
    assert (i.seed_artists, i.exclude_artists) == (seeds, left_out)


@pytest.mark.parametrize(("prompt", "genres"), [
    ("power pop by weezer", ["pop rock", "alternative rock"]),
    ("anthemic rock en español for a road trip", ["latin rock", "latin alternative", "pop rock"]),
    ("deep house like shinee's view for commuting", ["k-pop"]),
    ("alt r&b like dean's instagram for studying", ["k-rnb"]),
    ("epik high's born hater hip-hop for pregame", ["k-hip-hop"]),
    ("ten quirky synth-pop songs from newer Korean soloists", ["synthpop", "k-pop", "k-pop dance", "k-rnb"]),
])
def test_the_style_survives_the_names_around_it(prompt, genres):
    assert read(prompt).facets.genres == genres


@pytest.mark.parametrize("prompt", [
    "wistful 80s synth-pop like Depeche Mode, skipping obvious hits",
    "hyperpop picks around SOPHIE's sound, leaving out the biggest hits",
])
def test_passing_over_the_hits_asks_for_deeper_cuts(prompt):
    assert read(prompt).facets.popularity == -1


def test_no_slow_songs_leaves_out_the_slow_ones():
    m = load_matcher()
    r = m.request(m.read("little simz introspective rap, no slow songs"))
    assert (m.atlas.sound[m.limits(r), 0] >= 5).all()


def test_a_sound_asked_for_does_not_outweigh_the_style():
    from remi_music import mix

    m = load_matcher()
    asked = "ten gritty drill tracks, all bass-heavy and built for the night"
    picked = mix.build(m, m.request(m.read(asked)), 10)
    known = {"Pop Smoke", "Chief Keef", "Fivio Foreign", "King Von", "Central Cee", "Headie One", "Kay Flock",
             "22Gz", "Sheff G", "Bizzy Banks", "CJ", "Lil Durk", "Digga D", "Sleepy Hallow", "Unknown T",
             "67", "ONEFOUR", "OFB"}
    assert sum(c.track.artist in known for c in picked) >= 7


@pytest.mark.parametrize("prompt", [
    "songs like “If We Were Vampires” by Jason Isbell",
    "ten tender, literate Americana songs to pair with Jason Isbell’s “If We Were Vampires”",
])
def test_a_song_named_with_its_singer_does_not_ask_for_the_singer(prompt):
    m = load_matcher()
    r = m.request(m.read(prompt))
    assert r.songs and not r.artists


@pytest.mark.parametrize("prompt", [
    "techno but skip vocal-heavy tracks",
    "warehouse techno, nothing vocal-heavy",
])
def test_full_of_singing_left_out_asks_for_none(prompt):
    f = read(prompt).facets
    assert f.vocals == "i" and not f.avoid_cues


@pytest.mark.parametrize("prompt", [
    "horn-heavy funk",
    "riff-heavy stoner rock",
    "guitar-heavy indie, nothing synth-heavy",
])
def test_full_of_an_instrument_is_not_a_heavy_mood(prompt):
    f = read(prompt).facets
    assert "intense" not in f.cues and not f.avoid_cues
