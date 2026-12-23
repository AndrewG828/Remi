"""Things, events and stories that share their words with a genre, a subject, a length or a mood."""

import pytest

from remi_music import vocab

from .sample import sample_matcher


def read(prompt):
    return sample_matcher().read(prompt).facets


@pytest.mark.parametrize(("prompt", "genres"), [
    ("he is drilling holes with a new drill, something loud", set()),
    ("my cordless drill broke, rock please", {"rock"}),
    ("a new drill playlist", {"drill"}), ("the drill sounds of new york", {"drill"}),
    ("a bounce house in the garden, pop please", {"pop"}),
    ("I work at the opera house, jazz please", {"jazz"}),
    ("dinner at my mom's house, rock please", {"rock"}), ("stuck in this house, rock please", {"rock"}),
    ("this house music is great", {"house"}), ("house for a party", {"house"}),
    ("on the swing with my niece, rock please", {"rock"}), ("swing for a party", {"swing"}),
    ("painting the metal fence, country please", {"country"}), ("metal for the gym", {"metal"}),
    ("I need an alternative to coffee, jazz please", {"jazz"}),
    ("alternative rock for the car", {"alternative rock"}),
    ("cleaning my dad's garage, rock please", {"rock"}),
    ("a mix with lots of breaks at work, jazz please", {"jazz"}),
])
def test_things_that_share_their_name_with_a_genre(prompt, genres):
    assert {*read(prompt).genres} == genres


@pytest.mark.parametrize(("prompt", "genres", "about"), [
    ("I don't know much about jazz, give me the easy stuff", {"jazz"}, False),
    ("we're reading a book about whales, calm music please", set(), False),
    ("he talked about volcanoes, now loud punk please", {"punk"}, False),
    ("I'm worried about my flight, rock please", {"rock"}, False),
    ("songs about flying", set(), True), ("songs that talk about whales", set(), True),
    ("rock about summer", {"rock"}, True),
])
def test_only_songs_are_about_something(prompt, genres, about):
    f = read(prompt)
    assert {*f.genres} == genres
    assert bool(f.about or max(f.topics.values(), default=0) >= 1) == about


@pytest.mark.parametrize(("prompt", "language"), [
    ("some Spanish songs but not only Spanish please", None), ("party music, not only in English", None),
    ("mix a few German songs into a pop playlist", None),
    ("sprinkle some Italian songs into my soul mix", None),
    ("only Spanish songs", "es"), ("a few German songs please", "de"), ("Spanish songs for a dinner", "es"),
])
def test_some_songs_in_a_language_or_all(prompt, language):
    assert read(prompt).languages == ([language] if language else [])


@pytest.mark.parametrize(("prompt", "genres"), [
    ("a dance party, not just rock songs", set()), ("music for the car, not only metal", set()),
    ("rock but not only rock", {"rock"}), ("jazz, not only for dinner", {"jazz"}),
])
def test_not_only_one_sound(prompt, genres):
    assert {*read(prompt).genres} == genres


def test_songs_without_words_or_in_a_language():
    f = read("music for writing, instrumental or in Japanese")
    assert {*f.languages} == {"ja", "xx"} and f.vocals is None
    assert read("instrumental music for writing").vocals == "i"


@pytest.mark.parametrize(("prompt", "first", "era"), [
    ("jazz for the dinner, then 90s hits for dancing", "jazz", (1990, 1999)),
    ("start with soul and later play 2010s hits", "soul", (2010, 2019)),
    ("jazz for a dinner → then some 90s hits for dancing", "jazz", (1990, 1999)),
])
def test_hits_that_follow_another_sound_are_pop_of_their_own_years(prompt, first, era):
    asks = read(prompt).asks
    assert [(a.genres[0], a.era) for a in asks] == [(first, None), ("pop", era)]


def test_hits_alone_keep_their_years_for_everything():
    f = read("slow songs, then 90s hits")
    assert f.era == (1990, 1999) and not f.asks


@pytest.mark.parametrize(("thing", "activity"), [
    ("a huge sky", "skiing"), ("a flat tire", "being tired"), ("dust in the attic", "dusting"),
    ("boxes", "boxing"),
])
def test_things_are_no_activities(thing, activity):
    assert read(f"rock and {activity}").cues and not read(f"rock and {thing}").cues


def test_towns_that_share_a_name_with_santa():
    assert "holiday" not in read("driving to Santa Fe, rock please").cues
    assert "holiday" in read("santa is coming, rock please").cues


@pytest.mark.parametrize(("prompt", "cue"), [
    ("we run a small flower shop, jazz please", "workout"),
    ("she is running for president, jazz please", "running"),
])
def test_running_a_shop_or_for_president(prompt, cue):
    assert cue not in read(prompt).cues
    assert {"workout", "running"} & {*read("running for an hour").cues}


@pytest.mark.parametrize(("prompt", "wished", "low", "high"), [
    ("my neighbors were fighting all night, I need calm piano", "calm", 1, 4),
    ("I'm so angry, play something calm", "calm", 1, 4),
    ("he was sad, something happy please", "happy", 5, 8),
])
def test_the_wish_outweighs_the_story(prompt, wished, low, high):
    f = read(prompt)
    assert low <= f.energy[0] and f.energy[1] <= high
    assert all(w < f.cues[wished] for cue, w in f.cues.items() if vocab.opposite(cue, wished))


@pytest.mark.parametrize("prompt", [
    "I'm so sad, play some rock", "songs that sound happy but are actually sad",
    "I'm sad and tired, play something soft"])
def test_what_the_listener_feels_counts(prompt):
    assert read(prompt).cues["sad"] == .9


def test_an_early_hour_does_not_slow_down_a_workout():
    assert read("a workout at 6am, rock please").energy == read("a workout, rock please").energy
    assert read("6am playlist").energy[1] < 5


def test_lengths_and_numbers_said_in_passing():
    assert read("he talked for three hours, now rock please").minutes is None
    assert read("rock for three hours").minutes == 180
    assert sample_matcher().read("I heard the same 10 songs all year, new rock please").length != 10
    assert read("really long tracks to paint to").seconds == (360, 3600)
    assert read("rock, but no long songs").seconds is None


@pytest.mark.parametrize(("prompt", "take"), [
    ("a playlist that covers soul, funk and disco", None), ("covers of soul songs", "cover"),
    ("rock covers", "cover")])
def test_covering_a_genre_is_no_cover(prompt, take):
    assert read(prompt).take == take
