"""Changing a mix in words: what each follow-up edits, and what it leaves alone."""

import pytest

from remi_music.followup import extend, plain, resize, same, split
from remi_music.mix import build

from .sample import sample_matcher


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
    assert not after.avoid_cues  # less of something isn't none of it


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
    assert read("Drake → more Future").facets.like == []  # already a mix of particular artists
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
    ("older songs", "era", (1900, 1999)),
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


@pytest.mark.parametrize(("text", "length", "wanted"), [
    ("40 songs", 25, 40), ("make it longer", 25, 35), ("a bit shorter", 25, 15), ("more songs", 95, 100),
    ("fewer songs", 10, 5), ("more songs by Drake", 25, None), ("500 songs", 25, 100),
    ("more upbeat", 25, None),
])
def test_length(text, length, wanted):
    assert resize(text, length) == wanted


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
