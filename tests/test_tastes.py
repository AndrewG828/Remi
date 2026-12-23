"""Artists that a request wants, compares to, or only mentions."""

import pytest

from .test_names import matcher


def names(prompt):
    i = matcher().read(prompt)
    like = i.facets.like
    return [a for a in i.seed_artists if a not in like], like, i.exclude_artists


@pytest.mark.parametrize(("prompt", "plays", "like", "not_"), [
    ("My sister loves Taylor Swift and my brother loves Coldplay", [], ["Taylor Swift", "Coldplay"], []),
    ("my sister loves Taylor Swift and Coldplay", [], ["Taylor Swift", "Coldplay"], []),
    ("I already have all the Coldplay records, find me other bands", [], ["Coldplay"], []),
    ("I saw Coldplay and nothing has moved me like that since, find me new bands", [], ["Coldplay"], []),
    ("pop for a party, not just Taylor Swift please", [], ["Taylor Swift"], []),
    ("a Coldplay cover band", [], ["Coldplay"], []),
    ("I love Taylor Swift and Coldplay", ["Taylor Swift", "Coldplay"], [], []),
    ("only old Coldplay, not the new singer", ["Coldplay"], [], []),
    ("rock, more Coldplay than Oasis", ["Coldplay"], [], ["Oasis"]),
    ("more songs like Coldplay than before", [], ["Coldplay"], []),
])
def test_wanted_or_only_a_direction(prompt, plays, like, not_):
    assert names(prompt) == (plays, like, not_)


@pytest.mark.parametrize(("prompt", "plays"), [
    ("My neighbour plays Coldplay at 7 in the morning, I need something peaceful", []),
    ("Everyone at work puts on Coldplay and I'm going crazy, give me jazz", []),
    ("Everyone at work puts on Coldplay, more of it please", ["Coldplay"]),
    ("my dad plays Coldplay on the piano, songs for him", ["Coldplay"]),
])
def test_what_others_play_too_often(prompt, plays):
    assert names(prompt)[0] == plays


@pytest.mark.parametrize(("prompt", "plays", "not_"), [
    ("I can't stand Coldplay, I love Taylor Swift and Oasis.", ["Taylor Swift", "Oasis"], ["Coldplay"]),
    ("no Coldplay, no Oasis, we love Queen", ["Queen"], ["Coldplay", "Oasis"]),
    ("My roommate hates Coldplay, she needs Taylor Swift", ["Taylor Swift"], ["Coldplay"]),
    ("no Coldplay, Oasis or Queen", [], ["Coldplay", "Oasis", "Queen"]),
    ("I love Queen and I don't like Coldplay", ["Queen"], ["Coldplay"]),
])
def test_a_favorite_after_somebody_refused(prompt, plays, not_):
    played, like, left_out = names(prompt)
    assert (played + like, left_out) == (plays, not_)


@pytest.mark.parametrize(("prompt", "plays", "like"), [
    ("my girlfriend loves Taylor Swift and I love Coldplay", ["Taylor Swift", "Coldplay"], []),
    ("my mom loves Queen, play Queen", ["Queen"], []),
    ("everybody loves Queen, play only Queen", ["Queen"], []),
    ("Queen and other rock bands", [], ["Queen"]), ("Queen and Coldplay", ["Queen", "Coldplay"], []),
    ("artists that sound like Coldplay but aren't Coldplay", [], ["Coldplay"]),
])
def test_an_artist_asked_for_outright_is_played(prompt, plays, like):
    assert names(prompt)[:2] == (plays, like)


@pytest.mark.parametrize(("prompt", "plays"), [
    ("play Queen for our new singer", ["Queen"]), ("I already know the words, so play Queen", ["Queen"]),
    ("Queen, I already have tickets", ["Queen"]), ("only Queen, we already have Coldplay later", ["Queen"]),
    ("I already have Queen, more bands please", []),
])
def test_what_is_had_or_known_already(prompt, plays):
    assert names(prompt)[0] == plays


@pytest.mark.parametrize(("prompt", "plays"), [
    ("roommate always plays Coldplay, something else please", []),
    ("my neighbor blasts Coldplay, I want quiet piano", []),
    ("my roommate and I love Coldplay", ["Coldplay"]),
])
def test_neighbors_without_a_my(prompt, plays):
    assert names(prompt)[0] == plays


@pytest.mark.parametrize(("prompt", "plays", "not_"), [
    ("I couldn't stand rock until I heard Queen", ["Queen"], []),
    ("never liked pop until Coldplay", ["Coldplay"], []),
    ("I tried Coldplay and hated it, rock please", [], ["Coldplay"]),
    ("I used to love Queen but now I only want jazz", [], []),
])
def test_tastes_that_changed(prompt, plays, not_):
    i = matcher().read(prompt)
    assert (names(prompt)[0], i.exclude_artists) == (plays, not_)
    assert "rock" not in i.facets.avoid_genres and "pop" not in i.facets.avoid_genres
