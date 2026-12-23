"""What a request refuses, only allows, or merely sounds like it refuses."""

import pytest

from .test_reading import kinds, read


def wanted(facets):
    return {*kinds(facets.genres), *facets.cues, *facets.topics}


def refused(facets):
    return {*facets.avoid_genres, *facets.avoid_cues, *facets.avoid_topics, *facets.avoid_styles}


@pytest.mark.parametrize(("prompt", "asked", "left_out"), [
    ("country that doesn't sound like pop", {"country"}, {"pop"}),
    ("dont wanna hear country", set(), {"country"}), ("enough country already", set(), {"country"}),
    ("country is banned", set(), {"country"}), ("country? no thanks", set(), {"country"}),
    ("country-free road trip playlist", {"road trip"}, {"country"}),
    ("stop with the country", set(), {"country"}), ("screw country", set(), {"country"}),
    ("cut the sad songs", set(), {"sad"}), ("so done with sad songs", set(), {"sad"}),
    ("fun but not cheesy wedding songs", {"wedding"}, set()),
    ("not aggressive workout music", {"workout"}, {"aggressive"}),
    ("no sad love songs", {"love"}, {"sad"}), ("less sad love songs", {"love"}, {"sad"}),
    ("no love songs", set(), {"love"}),
    ("no slow songs", set(), {"ballad"}),
    ("sad but not too sad", {"sad"}, set()), ("romantic but not too romantic", {"romantic"}, set()),
    ("calm but not sad", {"calm"}, {"sad"}), ("emotional but not sad", {"bittersweet"}, {"sad"}),
    ("metal but not too metal", {"metal"}, set()), ("hold the country, sad songs", {"sad"}, {"country"}),
    ("jazz, country is ok too", {"jazz"}, set()), ("it doesn't have to be sad, jazz", {"jazz"}, set()),
    ("no rap except drake", set(), {"hip-hop"}), ("jazz is fine", {"jazz"}, set()),
    ("jazz, no country. actually country is fine", {"jazz"}, set()),
    ("enough music for a party", {"party"}, set()),
    ("I hate my life need sad songs", {"sad"}, set()), ("never want to leave the beach", {"beach"}, set()),
    ("no clue what to play at my wedding", {"wedding"}, set()),
    ("no days off gym playlist", {"workout"}, set()),
    ("make me less stressed", {"calm"}, set()), ("no anxiety", {"calm"}, set()),
    ("sick of winter", set(), {"winter"}), ("tired of being sad", set(), {"sad"}),
    ("enough jazz", set(), {"jazz"}), ("chill mix, lose the rap", {"chill"}, {"hip-hop"}),
    ("im so over pop", set(), {"pop"}), ("hold the country please", set(), {"country"}),
    ("rap is fine but no country", {"hip-hop"}, {"country"}),
    ("instead of crying im dancing", {"danceable"}, {"sad"}),
    ("rock that isn't sad", {"rock"}, {"sad"}), ("dont feel like rap today", set(), {"hip-hop"}),
    ("I hate winter mornings", {"winter"}, set()),
])
def test_a_refusal_ends_where_the_wish_starts(prompt, asked, left_out):
    facets = read(prompt).facets
    assert asked <= wanted(facets) and left_out <= refused(facets)
    assert wanted(facets).isdisjoint(refused(facets)) and bool(refused(facets)) == bool(left_out)


@pytest.mark.parametrize(("prompt", "played", "excluded"), [
    ("anybody but drake", [], ["Drake"]), ("enough drake already", [], ["Drake"]),
    ("songs that don't feature drake", [], ["Drake"]), ("no rap except drake", [], []),
    ("no artists except the beatles", ["The Beatles"], []), ("no country unless it's johnny cash", [], []),
    ("it's not a party without adele", ["Adele"], []), ("no adele, no drake", [], ["Adele", "Drake"]),
    ("can't get enough of drake", ["Drake"], []), ("never get sick of the beatles", ["The Beatles"], []),
    ("dont stop playing drake", ["Drake"], []), ("i hate how much i love drake", ["Drake"], []),
    ("drop some drake", ["Drake"], []), ("no lie drake is the best", ["Drake"], []),
    ("the new sza album is out", ["SZA"], []), ("drake is cool but i want more sza", ["Drake", "SZA"], []),
    ("never listened to the beatles, where do i start", ["The Beatles"], []),
    ("enough of drake", [], ["Drake"]), ("hip hop, ditch drake", [], ["Drake"]),
    ("done with drake", [], ["Drake"]), ("no ballads by queen", ["Queen"], []),
    ("no songs by queen", [], ["Queen"]), ("rock, no hits by queen", [], ["Queen"]),
])
def test_artists_refused_or_only_allowed(prompt, played, excluded):
    intent = read(prompt)
    assert (intent.seed_artists, intent.exclude_artists) == (played, excluded)


@pytest.mark.parametrize(("prompt", "vocals", "clean"), [
    ("metal, no harsh vocals", None, False), ("love songs with no cheesy lyrics", None, False),
    ("90s rap no explicit lyrics", None, True), ("no bad words please", None, True),
    ("jazz, no lyrics", "i", False), ("no singing at all", "i", False),
    ("girls only no dudes", "f", False), ("rap with no girls singing", "m", False),
    ("no country singers", None, False),
    ("I hate instrumentals", "v", False), ("I can't stand male vocals", "f", False),
])
def test_only_refusing_all_voices_asks_for_instrumentals(prompt, vocals, clean):
    facets = read(prompt).facets
    assert (facets.vocals, facets.clean) == (vocals, clean)


@pytest.mark.parametrize(("prompt", "take", "left_out"), [
    ("I hate live recordings", None, ["live"]), ("I can't stand duets", None, ["duet"]),
    ("studio versions only, 70s rock", None, ["live"]), ("the originals only, 80s pop", None, ["cover"]),
    ("rap with no features", None, ["collab"]), ("live versions are ok, 70s rock", None, []),
    ("covers are fine, 90s rock", None, []), ("no sped up versions", None, []), ("live jazz", "live", []),
    ("long live rock", None, []),
])
def test_recordings_to_leave_out(prompt, take, left_out):
    facets = read(prompt).facets
    assert (facets.take, facets.avoid_takes) == (take, left_out)
    assert not facets.avoid_cues


@pytest.mark.parametrize(("prompt", "asked"), [
    ("can't get enough jazz", {"jazz"}), ("never get enough of jazz", {"jazz"}),
    ("not enough jazz in my life", {"jazz"}),
    ("fast enough for running rock", {"rock"}), ("i dont hate country", {"country"}),
    ("drop some jazz", {"jazz"}), ("drop the beat edm", {"edm"}), ("drop a playlist of sad songs", {"sad"}),
    ("lose myself in techno", {"techno"}), ("lose some weight workout music", {"workout"}),
    ("cut the cake wedding songs", {"wedding"}), ("cut loose country songs", {"country"}),
    ("hold it down for hip hop", {"hip-hop"}), ("hold my beer country", {"country"}),
    ("im over the moon happy songs", {"happy"}), ("done with work jazz", {"jazz"}),
    ("nothing beats jazz", {"jazz"}), ("nothing wrong with sad songs", {"sad"}),
    ("not opposed to country", {"country"}),
    ("without question the best rock songs", {"rock"}), ("no pressure chill jazz", {"chill", "jazz"}),
    ("no wifi road trip", {"road trip"}), ("no boys allowed girls night", {"girls night"}),
    ("no strings attached pop", {"pop"}),
    ("songs that won't wake the baby", {"calm"}), ("songs that don't stress me out", {"calm"}),
    ("jazz that doesn't sound boring", {"jazz"}), ("songs that won't bore me on a road trip", {"road trip"}),
    ("dont feel like working out need motivation", {"workout"}), ("dont feel like cooking, jazz", {"jazz"}),
    ("dont want to go to the gym but i have to", {"workout"}),
])
def test_words_that_only_sound_like_a_refusal(prompt, asked):
    intent = read(prompt)
    assert asked <= wanted(intent.facets) and not refused(intent.facets) and not intent.exclude_artists


@pytest.mark.parametrize(("prompt", "asked", "refused"), [
    ("Nothing too heavy, maybe jazz or folk, I'm driving home", {"jazz", "folk"}, set()),
    ("something not distracting, maybe jazz or soul", {"jazz", "soul"}, set()),
    ("no rap, country or metal", set(), {"hip-hop", "country", "metal"}),
    ("Why not some reggae for a change?", {"reggae"}, set()),
    ("There's nothing like reggae when I'm cleaning", {"reggae"}, set()),
    ("if it's not too much trouble I'd like jazz", {"jazz"}, set()),
    ("not that kind of jazz, more melodic", {"jazz"}, set()),
    ("not country, more jazz", {"jazz"}, {"country"}),
    ("no country and I want jazz", {"jazz"}, {"country"}),
    ("more jazz than country", {"jazz"}, {"country"}),
    ("more upbeat jazz than usual", {"jazz"}, set()),
    ("dinner with friends, soul is fine", {"soul"}, set()),
    ("no rap, but soul is fine", set(), {"hip-hop"}),
])
def test_where_a_refusal_ends(prompt, asked, refused):
    f = read(prompt).facets
    assert {*f.genres} == asked and {*f.avoid_genres} == refused


@pytest.mark.parametrize(("prompt", "asked", "refused"), [
    ("Vibe: summer pool party\nAvoid: country, metal\nMust have: reggae", {"reggae"}, {"country", "metal"}),
    ("Yes: folk, jazz. No: rap, techno. For a train ride.", {"folk", "jazz"}, {"hip-hop", "techno"}),
    ("No-gos: country, metal. Everything else is fine.", set(), {"country", "metal"}),
    ("things to skip: country. things to include: folk", {"folk"}, {"country"}),
    ("genres I don't like: country, metal", set(), {"country", "metal"}),
    ("jazz: the smooth kind", {"smooth jazz", "jazz"}, set()),
])
def test_lists_with_labels(prompt, asked, refused):
    f = read(prompt).facets
    assert {*f.genres} <= asked and bool(f.genres) == bool(asked) and {*f.avoid_genres} == refused


@pytest.mark.parametrize(("prompt", "refused"), [
    ("My mom disliked sad songs, soul please", True), ("my brother hated sad songs", True),
    ("he couldn't stand sad songs", True), ("I hated school, sad songs please", False),
])
def test_what_somebody_hated(prompt, refused):
    f = read(prompt).facets
    assert ("sad" in f.avoid_cues) == refused and ("sad" in f.cues) != refused


@pytest.mark.parametrize("prompt", [
    "I'm tired of the same songs at the gym, give me something new",
    "It can be anything that isn't sad and I want to work out",
])
def test_the_setting_is_still_wanted(prompt):
    f = read(prompt).facets
    assert "workout" in f.cues and "workout" not in f.avoid_cues


@pytest.mark.parametrize(("prompt", "asked", "left_out"), [
    ("instead of jazz play blues", {"blues"}, {"jazz"}), ("rather than pop give me jazz", {"jazz"}, {"pop"}),
    ("my mom says no to rap, dinner music", {"dinner"}, {"hip-hop"}),
    ("songs for saying no", {"confident"}, set()),
    ("country? nah", set(), {"country"}), ("hip hop, very few ballads", {"hip-hop"}, {"ballad"}),
    ("a few ballads", {"ballad"}, set()), ("playlist for hard core gamers", set(), set()),
])
def test_refusals_in_the_middle_of_a_sentence(prompt, asked, left_out):
    f = read(prompt).facets
    assert asked <= wanted(f) and left_out <= refused(f) and not left_out & wanted(f)
    assert "hardcore" not in f.genres


@pytest.mark.parametrize(("prompt", "asked", "left_out"), [
    ("pop ohne rap", {"pop"}, {"hip-hop"}), ("rock senza metal", {"rock"}, {"metal"}),
    ("cumbia, nada de reggaeton", {"cumbia"}, {"reggaeton"}), ("songs about sin", set(), set()),
])
def test_refusals_in_other_languages(prompt, asked, left_out):
    f = read(prompt).facets
    assert asked <= wanted(f) and left_out == refused(f)
