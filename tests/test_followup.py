"""Changing a mix in words: what each follow-up edits, and what it leaves alone."""

from datetime import date
from statistics import median

import pytest

from remi_music.followup import anew, extend, plain, resize, same, split
from remi_music.mix import build
from remi_music.wording import schools

from .sample import sample_matcher

NOW = date.today().year


def read(prompt: str):
    return sample_matcher().read(prompt)


def test_a_changed_request_is_still_one_line():
    prompt = extend("rainy sunday, r&b ", " more upbeat ")
    prompt = extend(prompt, "no → Drake")
    assert prompt == "rainy sunday, r&b → more upbeat → no Drake"
    assert split(prompt) == ("rainy sunday, r&b", ["more upbeat", "no Drake"])
    assert plain(prompt) == "rainy sunday, r&b, but more upbeat, but no Drake"
    assert read(prompt).raw_prompt == prompt


@pytest.mark.parametrize(("prompt", "alike"), [("→ jazz", "jazz"), ("jazz →", "jazz"), ("jazz → → ", "jazz")])
def test_stray_arrows_are_harmless(prompt, alike):
    assert same(read(prompt), read(alike))


def test_years_change_and_the_rest_stays():
    i = read("80s pop for a party, no Queen → make it 90s instead")
    assert i.facets.era == (1990, 1999) and "party" in i.facets.cues
    assert i.genres == ["pop"] and i.exclude_artists == ["Queen"]
    assert read("90s country → 2010s").genres == ["country"]


def test_songs_left_out_add_up():
    i = read("Queen but not Bohemian Rhapsody → no Under Pressure → more upbeat")
    assert i.seed_artists == ["Queen"]
    assert i.facets.avoid_songs == [("Bohemian Rhapsody", ""), ("Under Pressure", "")]
    back = read("Queen but not Bohemian Rhapsody → actually play Bohemian Rhapsody by Queen")
    assert back.reference_tracks and not back.facets.avoid_songs
    fewer = read("Drake → no new Drake")
    assert fewer.seed_artists == ["Drake"] and fewer.facets.avoid_eras and not fewer.exclude_artists


@pytest.mark.parametrize(("change", "names", "covers", "take"), [
    ("just the beatles", ["The Beatles"], [], None), ("more beatles", ["The Beatles"], [], None),
    ("no covers", ["The Beatles"], [], None), ("only originals", ["The Beatles"], [], None),
    ("live versions", ["The Beatles"], [], "live"), ("covers of queen instead", [], ["Queen"], "cover"),
    ("more upbeat", [], ["The Beatles"], "cover"),
])
def test_covers_can_be_swapped_for_something_else(change, names, covers, take):
    i = read(f"beatles covers → {change}")
    assert (i.seed_artists, i.facets.covers, i.facets.take) == (names, covers, take)
    assert read("beatles → covers only").facets.covers == ["The Beatles"]


@pytest.mark.parametrize(("change", "genres"), [
    ("more rock", ["pop", "rock"]),
    ("add some rock", ["pop", "rock"]),
    ("make it rock", ["rock"]),
    ("rock instead", ["rock"]),
    ("only rock", ["rock"]),
])
def test_a_new_sound_joins_or_replaces(change, genres):
    assert read(f"pop for a party → {change}").genres == genres


@pytest.mark.parametrize(("change", "low", "high"), [
    ("more upbeat", 3, 6.5), ("faster", 3, 6.8), ("too slow", 3, 7), ("turn it up", 3, 6.8),
])
def test_livelier_is_a_step_not_a_leap(change, low, high):
    before = read("mellow r&b for a rainy day").facets
    f = read(f"mellow r&b for a rainy day → {change}").facets
    assert before.energy[1] < f.energy[1] <= high and before.energy[0] < f.energy[0]
    assert f.cues["rainy"] == before.cues["rainy"] and f.genres == before.genres


@pytest.mark.parametrize("change", ["slower", "less intense", "calmer", "slow it down", "tone it down"])
def test_calmer_lowers_the_energy(change):
    before, after = read("party songs").facets, read(f"party songs → {change}").facets
    assert after.energy[1] < before.energy[1]
    assert not after.avoid_cues


def test_less_sad_is_happier_but_an_opposite_mood_takes_over():
    less = read("sad songs → less sad").facets
    assert less.shift[1] > 0 and "sad" in less.cues
    happy = read("sad songs → make it happy").facets
    assert "sad" not in happy.cues and happy.cues["happy"] > 0.5 and happy.energy[0] >= 5


def test_names_can_be_added_dropped_or_turned_down():
    assert read("love songs → no Drake").exclude_artists == ["Drake"]
    assert read("love songs → remove Drake").exclude_artists == ["Drake"]
    dropped = read("Drake and Future for a late night drive → no Drake")
    assert dropped.seed_artists == ["Future"] and dropped.exclude_artists == ["Drake"]
    fewer = read("Drake and Future for a late night drive → less Drake")
    assert fewer.seed_artists == ["Drake", "Future"] and fewer.facets.like == ["Drake"]
    assert not fewer.exclude_artists
    direction = read("dreamy r&b → more Frank Ocean")
    assert direction.seed_artists == direction.facets.like == ["Frank Ocean"]
    assert read("Drake → more Future").facets.like == []
    back = read("love songs, no Drake → add Drake")
    assert back.seed_artists == ["Drake"] and not back.exclude_artists


@pytest.mark.parametrize(("change", "field", "value"), [
    ("only women", "vocals", "f"),
    ("no vocals", "vocals", "i"),
    ("in Spanish", "languages", ["es"]),
    ("add some Spanish songs", "languages", ["en", "es"]),
    ("nothing explicit", "clean", True),
    ("bigger hits", "popularity", 1),
    ("deeper cuts", "popularity", -1),
    ("one song per artist", "per_artist", 1),
    ("shorter songs", "seconds", (0, 180)),
    ("build up slowly", "arc", "build"),
    ("fewer ballads", "avoid_cues", ["ballad"]),
    ("no rap", "avoid_genres", ["hip-hop"]),
    ("songs about summer", "topics", None),
])
def test_other_changes(change, field, value):
    before, f = read("love songs").facets, read(f"love songs → {change}").facets
    got = getattr(f, field)
    assert got == value if value is not None else got != getattr(before, field)
    assert "love" in f.cues


@pytest.mark.parametrize("prompt", ["love songs", "2010s pop", "songs like Adele"])
def test_older_and_newer_songs_are_measured_from_the_mix(prompt):
    matcher = sample_matcher()

    def usual(text: str) -> float:
        mix = build(matcher, matcher.request(matcher.read(text)), 10)
        return median(matcher.atlas.years[matcher.atlas.find(c.track)] for c in mix)

    now = usual(prompt)
    assert usual(f"{prompt} → older songs") < now - 5
    assert usual(f"{prompt} → newer") > min(now + 5, NOW - 5)
    first, second = (read(f"{prompt} → older songs{again}").facets.era[1] for again in ("", " → even older"))
    assert second < first


@pytest.mark.parametrize(("text", "expected"), [
    ("Surprise me!", True), ("something completely different", True), ("more like this", True),
    ("other songs please", True), ("something happier", False), ("more songs by Drake", False),
    ("different, more upbeat", False),
])
def test_some_changes_only_want_other_songs(text, expected):
    assert anew(text) is expected


@pytest.mark.parametrize(("text", "length", "wanted"), [
    ("40 songs", 25, 40), ("make it longer", 25, 35), ("a bit shorter", 25, 15), ("more songs", 95, 100),
    ("fewer songs", 10, 5), ("more songs by Drake", 25, None), ("500 songs", 25, 100),
    ("more upbeat", 25, None),
])
def test_length(text, length, wanted):
    assert resize(text, length) == wanted


@pytest.mark.parametrize(("prompt", "alike"), [
    ("70s, no wait, 80s", "80s"), ("20 songs, wait make it 30", "30 songs"),
    ("play drake no wait play sza", "play sza"), ("sad songs... wait no, happy songs", "happy songs"),
    ("an hour, no two hours of house", "two hours of house"), ("jazz, scratch that, blues", "blues"),
    ("rap... just kidding, jazz", "jazz"),
])
def test_second_thoughts_within_a_request(prompt, alike):
    assert same(read(prompt), read(alike))


@pytest.mark.parametrize(("prompt", "genres", "avoided"), [
    ("chill songs, wait, no rap", [], ["hip-hop"]),
    ("metal and rap, actually no rap", ["metal"], ["hip-hop"]),
    ("rap, no wait, metal", ["metal"], []),
])
def test_a_second_thought_can_refuse(prompt, genres, avoided):
    facets = read(prompt).facets
    assert ([a.style or a.genres[0] for a in facets.asks], facets.avoid_genres) == (genres, avoided)


@pytest.mark.parametrize("prompt", [
    "songs like Never Mind by Nirvana", "never mind the lyrics", "wait for me", "i mean business",
])
def test_words_that_only_look_like_second_thoughts(prompt):
    assert split(prompt) == (prompt, [])


def test_a_change_nobody_understands_changes_nothing():
    assert same(read("love songs"), read("love songs → blorp"))
    assert not same(read("love songs"), read("love songs → no Drake"))


def test_the_songs_follow_the_change():
    matcher = sample_matcher()

    def songs(prompt):
        return build(matcher, matcher.request(matcher.read(prompt)), 10)

    def energy(mix):
        return sum(matcher.atlas.sound[matcher.atlas.find(c.track), 0] for c in mix) / len(mix)

    before = songs("pop songs for a rainy day")
    assert energy(songs("pop songs for a rainy day → more upbeat")) > energy(before)
    artist = before[0].track.artist
    assert artist not in {c.track.artist for c in songs(f"pop songs for a rainy day → no {artist}")}


@pytest.mark.parametrize(("prompt", "era"), [
    ("80s rock → add some 90s too", (1980, 1999)), ("60s soul → plus the 70s", (1960, 1979)),
    ("2010s pop → add some 80s hits too", (1980, 2019)), ("hits from 2010 → and 2011 and 2012", (2010, 2012)),
    ("90s rock → 2000s", (2000, 2009)), ("80s rock → 90s instead", (1990, 1999)),
    ("hits from 2010 → only 2012", (2012, 2012)),
])
def test_years_are_added_or_replaced(prompt, era):
    assert read(prompt).facets.era == era


def test_added_sounds_keep_years_of_their_own():
    asks = read("80s synthpop → add some 90s house").facets.asks
    assert [a.era for a in asks] == [(1980, 1989), (1990, 1999)]


@pytest.mark.parametrize("change", ["2000s", "more modern please", "add some 90s too"])
def test_a_dated_sound_outlives_its_years(change):
    dated = [name for name in schools() if name[:2].isdigit() or name[:4].isdigit()]
    assert dated
    for name in dated:
        i = read(f"{name} → {change}")
        assert all(not a.style or a.style in schools() for a in i.facets.asks), name
    assert build(sample_matcher(), sample_matcher().request(read(f"90s rock → {change}")), 5) is not None


@pytest.mark.parametrize(("prompt", "acoustic", "vocals"), [
    ("acoustic folk → jazz instead of acoustic", False, None), ("acoustic folk → more upbeat", True, None),
    ("instrumental jazz → actually vocals are fine", False, None),
    ("instrumental jazz → with vocals", False, None),
    ("instrumental jazz → more upbeat", False, "i"), ("instrumental jazz → no vocals please", False, "i"),
])
def test_what_a_follow_up_takes_back(prompt, acoustic, vocals):
    f = read(prompt).facets
    assert (f.acoustic, f.vocals) == (acoustic, vocals)


def test_not_that_kind_keeps_the_sound():
    f = read("country → not that kind of country, more like Johnny Cash").facets
    assert f.genres == ["country"] and not f.avoid_genres


@pytest.mark.parametrize(("prompt", "asks"), [
    ("country → but make it rock", [("country", ["rock"])]),
    ("country → with a rock edge", [("country", ["rock"])]),
    ("k-pop → with hip hop influence", [("k-pop", ["hip-hop"])]),
    ("christmas songs → more rock", [("holiday", ["rock"])]),
    ("christmas songs → jazz", [("holiday", ["jazz"])]),
    ("pop → add some rock", [("pop", []), ("rock", [])]), ("pop → make it rock instead", [("rock", [])]),
    ("pop, no trap → country with a trap beat", [("pop", []), ("country", ["trap"])]),
    ("rock christmas songs → no christmas", [("rock", [])]), ("bluesy country → no country", [("blues", [])]),
    ("country with a trap beat → remove the country", [("trap", [])]),
    ("bluesy country → no blues", [("country", [])]),
    ("reggae house → no house", [("reggae", [])]), ("reggae house → no reggae", [("house", [])]),
])
def test_sounds_mixed_in_and_taken_out(prompt, asks):
    f = read(prompt).facets
    assert [(a.genres[0], a.also) for a in f.asks] == asks
    assert not {g for a in f.asks for g in (*a.genres, *a.also)} & {*f.avoid_genres}
