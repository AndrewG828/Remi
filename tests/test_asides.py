"""What a request says around its wish: children in the room, greetings, complaints and old habits."""

import pytest

from remi_music import asides

from .sample import sample_matcher


def read(prompt):
    return sample_matcher().read(prompt).facets


@pytest.mark.parametrize(("prompt", "clean"), [
    ("My niece is ten and wants a disco in our living room, rap and pop.", True),
    ("My son is 6 and we're building a tree house, hip hop please.", True),
    ("party for a bunch of 7 year olds, pop hits", True), ("rap for my daughter's 7th birthday", True),
    ("I teach second grade and we have a dance break, rap please", True), ("babysitting tonight, pop", True),
    ("rap for my brother's 30th birthday", False), ("my dog is 7 years old, rap please", False),
    ("a 12 year old whisky and some rap", False), ("my son is 6 feet tall, rap please", False),
    ("rap for my 10 year anniversary", False),
    ("nothing naughty please, rap", True), ("rap, no bad language", True), ("rap, nothing crude", True),
])
def test_nobody_swears_near_small_children(prompt, clean):
    assert read(prompt).clean == clean


@pytest.mark.parametrize("prompt", [
    "I was a kid in the 90s and I miss it, gangsta rap please.",
    "My brother and I were kids in the 2000s, rap for our reunion please.",
    "The kids are at grandma's, loud rap for cleaning the garage.",
    "My kids are grown up and gone, I want hip hop.",
])
def test_children_who_are_not_there(prompt):
    f = read(prompt)
    assert not f.clean and not {"family", "playful"} & {*f.cues}


@pytest.mark.parametrize(("prompt", "without"), [
    ("My last playlist was way too sad, indie for cooking dinner", {"sad"}),
    ("The gym music here is too loud and too aggressive, give me disco", {"aggressive", "intense"}),
    ("Good evening, I need instrumental music for my practice", {"night", "smooth"}),
    ("We'd love a mix of techno and house", {"love", "wedding"}),
    ("My boss is coming over for dinner, soul please", {"confident", "empowering"}),
    ("The soup is hot, please play something soft", {"summer"}),
    ("We're so tired of listening to the radio, give us something loud", {"sleep", "calm", "relax"}),
])
def test_what_is_only_said_in_passing(prompt, without):
    assert not without & {*read(prompt).cues}


@pytest.mark.parametrize(("prompt", "cue"), [
    ("I'm too sad to go out", "sad"), ("good night songs", "night"), ("a hot day at the beach", "summer"),
    ("songs from when I was a kid", "nostalgic"),
    ("I hate my boss, angry songs", "rebellious"),
])
def test_what_is_meant_stays(prompt, cue):
    assert cue in read(prompt).cues


def test_songs_that_are_not_too_loud():
    assert "energetic" in read("songs that don't get too loud").avoid_cues


@pytest.mark.parametrize(("prompt", "genres", "refused"), [
    ("I tried country and I couldn't stand it, give me rock", {"rock"}, {"country"}),
    ("I used to listen to metal every day but now I want jazz", {"jazz"}, set()),
    ("I tried techno but it wasn't for me", set(), {"techno"}),
])
def test_what_somebody_gave_up(prompt, genres, refused):
    f = read(prompt)
    assert {*f.genres} == genres and refused <= {*f.avoid_genres}


@pytest.mark.parametrize(("prompt", "vocals"), [
    ("a party for girls who are turning seven, pop", None),
    ("hip hop for women who are learning to box", None),
    ("girls who sing pop punk", "f"), ("women who rap", "f"), ("women in jazz", "f"),
    ("a woman's voice", "f"),
])
def test_women_who_listen_do_not_sing(prompt, vocals):
    assert read(prompt).vocals == vocals


def test_knowing_that_it_sounds_silly_is_not_knowing_the_songs():
    assert sample_matcher().read("I know this sounds silly but play me jazz").discovery == .5
    assert sample_matcher().read("songs I know").discovery == .2


def test_a_dated_sound_without_years_in_the_words():
    prompt = "My grandpa couldn't stand modern jazz, he turns 90 on Sunday, so play old swing please."
    assert sample_matcher().read(prompt)  # used to raise an IndexError


def test_long_requests_are_read_quickly_enough():
    text = "my kids are too loud and " * 80
    assert asides.leave_out(text)
