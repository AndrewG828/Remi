import pytest

from remi_music.intent import HeuristicIntentParser
from remi_music.models import Track
from remi_music.web.language import interpret


@pytest.mark.parametrize(("text", "expected"), [
    ("deep house, future bass and melodic techno", {"deep house", "future bass", "melodic techno"}),
    ("D&B, drum and bass, drum & bass and DnB", {"drum and bass"}),
    ("outlaw country, bluegrass and country pop", {"outlaw country", "bluegrass", "country pop"}),
    ("K pop, K-R&B and K-hip-hop", {"k-pop", "k-rnb", "k-hip-hop"}),
    ("Kpop girl group and K-pop boy groups", {"k-pop", "k-pop girl groups", "k-pop boy groups"}),
    ("Deep House, No Techno", {"deep house", "house"}),
    ("reggaetón, bachata and Latin pop", {"reggaeton", "bachata", "latin pop"}),
    ("alternative rock, pop punk and metalcore", {"alternative rock", "pop punk", "metalcore"}),
])
def test_genre_requests_need_no_artist_or_song_search(text, expected):
    class Catalog:
        def search(self, query, limit):
            pytest.fail(f"song lookup: {query}")

    parser = HeuristicIntentParser(lambda name: pytest.fail(f"artist lookup: {name}"))
    intent, _ = interpret(text, Catalog(), lambda query: (parser.parse(query), []))
    assert expected <= set(intent.genres)
    assert not intent.moods and not intent.seed_artists


@pytest.mark.parametrize("name", [
    "The Rain", "Blue House", "New Glass", "The New Days", "Summer Atlas", "A Sound",
    "Velvet again..", "Cloud, The Painter", "A$TRAL North", "The 1987", "NEONBLUE", "StarLight",
])
def test_artist_words_are_not_instructions(name):
    parser = HeuristicIntentParser({name.lower(): name}.get)
    intent = parser.parse(f"18 tracks like {name} for studying")
    assert intent.seed_artists == [name]
    assert intent.moods == ["study"] and not intent.genres
    assert intent.discovery == 0.5 and intent.length == 18


def test_conversational_exclusion_keeps_context_and_order():
    names = ["Orbit", "The Rain", "Blue House"]
    parser = HeuristicIntentParser({name.lower(): name for name in names}.get)
    intent = parser.parse("like Orbit and Blue House but don’t play anything by The Rain or Blue House")
    assert intent.seed_artists == ["Orbit"]
    assert intent.exclude_artists == names[1:]
    assert not intent.genres and not intent.moods


@pytest.mark.parametrize("clause", [
    "nothing by Blue House", "leave Blue House out", "skip Blue House", "no songs by Blue House",
    "no Blue House", "no tracks by Blue House",
])
def test_negative_artist_is_not_a_song_query(clause):
    class Catalog:
        def search(self, query, limit):
            pytest.fail(f"song lookup: {query}")

    parser = HeuristicIntentParser({"blue house": "Blue House"}.get)
    intent, _ = interpret(f"country, {clause}", Catalog(), lambda query: (parser.parse(query), []))
    assert intent.exclude_artists == ["Blue House"] and not intent.seed_artists
    assert intent.genres == ["country"]


def test_lowercase_artist_after_explicit_cue():
    parser = HeuristicIntentParser({"the rain": "The Rain"}.get)
    intent = parser.parse("like the rain")
    assert intent.seed_artists == ["The Rain"] and not intent.moods


def test_negative_word_inside_an_unquoted_title():
    song = Track("No Horizon", "Indigo Vale")

    class Catalog:
        def search(self, query, limit):
            assert query == song.name
            return [song], []

    parser = HeuristicIntentParser({song.artist.lower(): song.artist}.get)
    text = "chill like No Horizon by Indigo Vale, no songs by Blue House"
    intent, _ = interpret(text, Catalog(), lambda query: (parser.parse(query), []))
    assert intent.reference_tracks == [song]
    assert intent.seed_artists == [song.artist] and intent.moods == ["chill"]


def test_ordinary_context_does_not_cost_speculative_calls():
    calls = []
    parser = HeuristicIntentParser(calls.append)
    parser.parse("chill house like Orbit for studying, no rap")
    assert calls == ["orbit"]
    parser.parse("like Orbit vibes")
    assert calls == ["orbit", "orbit"]


def test_title_with_artist_ending_in_a_genre():
    song = Track("Violet Skies", "Blue House")

    class Catalog:
        def search(self, query, limit):
            return [Track(song.name, "Blue"), song], []

    parser = HeuristicIntentParser({"blue house": song.artist}.get)
    intent, _ = interpret("like Violet Skies by Blue House for studying", Catalog(),
                          lambda text: (parser.parse(text), []))
    assert intent.reference_tracks == [song]
    assert intent.seed_artists == [song.artist] and not intent.genres


def test_credit_and_resolver_case_differences_do_not_duplicate_seeds():
    class Catalog:
        def search(self, query, limit):
            return [Track("Violet Skies", "indigo vale")], []

    parser = HeuristicIntentParser({"indigo vale": "Indigo Vale"}.get)
    intent, _ = interpret("like Violet Skies by Indigo Vale", Catalog(), lambda t: (parser.parse(t), []))
    assert intent.seed_artists == ["Indigo Vale"]
    assert intent.reference_tracks == [Track("Violet Skies", "indigo vale")]
