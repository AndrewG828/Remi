"""How much each mood and situation of a request counts next to the others."""

import pytest

from .sample import sample_matcher


def facets(prompt):
    return sample_matcher().read(prompt).facets


@pytest.mark.parametrize(("prompt", "moods", "implied", "energy"), [
    ("techno for a dark warehouse", {"club"}, {"focus"}, None),
    ("techno for the warehouse", {"club"}, {"focus"}, None),
    ("working in a warehouse", {"focus"}, {"club"}, None),
    ("a warehouse job with some techno", {"work"}, {"club"}, None),
    ("angry rock for a bad day", {"aggressive"}, {"happy", "uplifting"}, (7, 9)),
    ("long flight with a crying baby", {"calm"}, {"sad"}, None),
    ("sad edm for getting over someone", {"sad"}, {"hopeful"}, (1, 5)),
    ("songs for a bad day", {"happy", "uplifting"}, {"aggressive"}, None),
    ("heavy and dreamy", {"intense", "dreamy"}, set(), None),
])
def test_a_mood_said_outright_beats_what_a_situation_implies(prompt, moods, implied, energy):
    f = facets(prompt)
    assert moods <= f.cues.keys() and not implied & f.cues.keys()
    assert energy is None or f.energy == energy


@pytest.mark.parametrize(("prompt", "leads", "others"), [
    ("walking through an empty museum", ["museum visit"], ["everyday walk"]),
    ("getting ready for a first date, kinda nervous", ["first date"],
     ["getting ready alone", "anxious and worried"]),
    ("wrapping christmas presents with a glass of wine", ["christmas eve with family"],
     ["winding down in the evening"]),
    ("hiking up to a waterfall", ["hiking"], ["rainforest"]),
    ("a long walk", ["everyday walk"], []),
    ("cooking and cleaning", ["cooking dinner", "cleaning the house"], []),
])
def test_the_most_telling_situation_leads(prompt, leads, others):
    found = facets(prompt).moments
    assert [found[name] for name in leads] == [1.0] * len(leads)
    assert all(0 < found[name] <= 0.5 for name in others)


@pytest.mark.parametrize(("prompt", "situation"), [
    ("my first day of college", "back to school"), ("first day in college", "back to school"),
    ("the last day at my job", "last day at work"), ("country for a road trip", "road trip with friends"),
    ("80% new to me", None), ("i love the beach", "day at the beach"),
])
def test_one_small_word_is_as_good_as_another_inside_a_situation(prompt, situation):
    assert [*facets(prompt).moments][:1] == [situation][:situation is not None]


@pytest.mark.parametrize(("prompt", "topic", "cue"), [
    ("songs about sleep", "sleep", "sleep"), ("songs about driving", "driving", "driving"),
    ("songs about working too much", "working too much", "calm"),
    ("songs about losing touch with friends", "growing apart from friends", "happy"),
])
def test_what_songs_are_about_is_no_situation(prompt, topic, cue):
    f = facets(prompt)
    assert topic in f.topics and cue not in f.cues and not f.moments and not f.energy
    assert facets("sad " + prompt).cues == {"sad": 0.9}


@pytest.mark.parametrize(("prompt", "cues"), [
    ("metal with clean vocals", ()), ("songs with a walking bass line", ()), ("songs with vocal runs", ()),
    ("12 bar blues", ()), ("guitar heavy indie", ()), ("salsa with a trumpet solo", ()),
    ("solo artists of the 80s", ()),
    ("clean the house", ("cleaning",)), ("solo dinner", ("lonely",)),
    ("solo coffee date", ("lonely",)), ("heavy guitars", ("intense",)),
    ("a bar downtown", ("singalong",)), ("walking home", ("chill",)),
])
def test_words_about_how_a_song_sounds_are_no_situation(prompt, cues):
    assert set(cues) <= facets(prompt).cues.keys() and bool(cues) == bool(facets(prompt).cues)


@pytest.mark.parametrize(("prompt", "lonely"), [
    ("peak time techno for 2am", False), ("3am afterparty mix", False),
    ("songs for 3am", True),
    ("sad songs for 2am", True), ("4am workout", False), ("2am study session", False),
    ("can't sleep at 3am", True),
])
def test_the_small_hours_are_lonely_only_where_nothing_goes_on(prompt, lonely):
    cues = facets(prompt).cues
    assert "late night" in cues and ("sleep" in cues) == lonely


def test_a_run_at_five_is_in_the_morning():
    assert "morning" in facets("5am run").cues


@pytest.mark.parametrize(("prompt", "gentle"), [("slow metal", False), ("mellow metal", True),
                                                 ("slow jazz", True)])
def test_slow_metal_is_heavy(prompt, gentle):
    assert ("mellow" in facets(prompt).cues) == gentle


@pytest.mark.parametrize(("prompt", "arc", "epic"), [
    ("songs that start quiet and explode", None, True),
    ("piano pieces that build to a crescendo", None, True),
    ("a playlist that starts quiet and builds", "build", False), ("start slow and build up", "build", False),
    ("winds down at the end", "fade", False), ("songs that build confidence", None, False),
])
def test_songs_that_build_are_not_a_mix_that_does(prompt, arc, epic):
    f = facets(prompt)
    assert f.arc == arc and ("epic" in f.cues or "slow build" in f.sets) == epic


@pytest.mark.parametrize(("prompt", "least", "most"), [
    ("songs around 170 beats per minute", 7, 9), ("under 80 bpm", 1, 4.5), ("128 bpm house", 5.5, 8),
    ("drum and bass at 87 bpm", 6, 9), ("hip hop at 90 bpm", 4, 7.5), ("ballads at 70 bpm", 1, 4.5),
])
def test_tempo_says_how_much_energy(prompt, least, most):
    assert facets(prompt).energy == (least, most)


def test_what_a_situation_adds_to_a_mood_counts_less():
    alone, moody = facets("songs for a bad day").topics, facets("angry rock for a bad day").topics
    assert moody["hard times"] == pytest.approx(alone["hard times"] / 2, abs=0.01)


@pytest.mark.parametrize(("prompt", "cues"), [
    ("happy songs with sad lyrics", {"happy", "sad"}), ("happy songs about sad things", {"happy", "sad"}),
    ("happy music for a sad day", {"happy", "sad"}), ("feel good songs for when you're sad", {"happy"}),
])
def test_two_moods_can_be_wanted_at_once(prompt, cues):
    assert cues <= facets(prompt).cues.keys()


@pytest.mark.parametrize(("prompt", "least"), [
    ("birthday party in the garden, dance pop", 5), ("party for my mother in law, soul and funk", 5),
    ("peak time techno for 2am", 0), ("music for the garden", 0),
])
def test_a_quiet_place_does_not_calm_a_party(prompt, least):
    energy = facets(prompt).energy
    assert energy is None or energy[0] >= least
    assert facets("music for the garden").energy[1] <= 5


def test_club_hours_are_not_sleepless():
    f = facets("peak time techno for 2am")
    assert not f.energy and f.cues["late night"] < 0.5


@pytest.mark.parametrize("prompt", [
    "night shift at the hospital, need to stay awake", "nurse on night shift, keep me awake",
])
def test_who_has_to_stay_awake_needs_no_mellow_songs(prompt):
    f = facets(prompt)
    assert f.moments == {"staying awake at night": 1.0} and f.cues["energetic"] == 1 and f.energy[0] >= 5
    assert not {"mellow", "atmospheric"} & f.cues.keys() and "mellow" in facets("night shift").cues


@pytest.mark.parametrize(("prompt", "cues", "without"), [
    ("cleaning before my in laws come over, calm music", {"cleaning", "calm"}, {"energetic"}),
    ("half marathon race day", {"running", "hype"}, {"atmospheric"}),
    ("a morning run", {"running", "morning"}, set()), ("pop to match my steps", {"running"}, set()),
    ("rap for when I'm unmotivated", {"empowering"}, set()),
    ("rock for a victory party", {"celebration"}, set()),
])
def test_what_is_going_on_and_what_does_not_go_with_it(prompt, cues, without):
    said = facets(prompt).cues.keys()
    assert cues <= said and not without & said


@pytest.mark.parametrize(("prompt", "style"), [
    ("country lullabies", "country"), ("jazz lullabies for my baby", "jazz"),
])
def test_lullabies_of_a_style_are_its_songs_to_fall_asleep_to(prompt, style):
    f = facets(prompt)
    assert [(ask.genres[0], ask.also) for ask in f.asks] == [(style, [])] and "sleep" in f.cues
    assert [ask.style for ask in facets("lullabies").asks] == ["lullabies"]
