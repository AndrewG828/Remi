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


@pytest.mark.parametrize(("word", "mood"), [("quiet", "mellow"), ("bright", "happy")])
def test_mood_adjective_is_not_a_seed_artist(word, mood):
    intent = HeuristicIntentParser(str.title).parse(f"{word} country")
    assert intent.moods == [mood] and not intent.seed_artists


@pytest.mark.parametrize("context", ["after work", "before school", "during class", "after-work"])
def test_schedule_context_does_not_trigger_catalog_lookups(context):
    class Catalog:
        def search(self, query, limit):
            pytest.fail(f"song lookup: {query}")

    parser = HeuristicIntentParser(lambda name: pytest.fail(f"artist lookup: {name}"))
    intent, _ = interpret(f"mellow jazz {context}", Catalog(), lambda t: (parser.parse(t), []))
    assert not intent.seed_artists and not intent.reference_tracks
    assert intent.genres == ["jazz"] and intent.moods == ["mellow"]


def test_schedule_context_preserves_song_credit_and_explicit_band_name():
    song = Track("Paper Boats", "Silver Oak")

    class Catalog:
        def search(self, query, limit):
            return [song], []

    parser = HeuristicIntentParser({"silver oak": song.artist, "after school": "After School"}.get)
    intent, _ = interpret("like Paper Boats by Silver Oak before work", Catalog(),
                          lambda t: (parser.parse(t), []))
    assert intent.reference_tracks == [song] and intent.seed_artists == [song.artist]
    assert parser.parse("songs like After School").seed_artists == ["After School"]


@pytest.mark.parametrize(("scene", "tag"), [
    ("a foggy morning", "morning"), ("my neighborhood run", "workout"),
    ("the Garden Party", "party"), ("an empty beach", "summer"),
])
def test_activity_words_are_not_catalog_candidates(scene, tag):
    calls = []

    class Catalog:
        def search(self, query, limit):
            calls.append(query)
            return [Track(query, "False Match")], [{"name": "Orbit"}]

    def resolve(name):
        calls.append(name)
        return name.title()

    parser = HeuristicIntentParser(resolve)
    prompt = f"Orbit for {scene}"
    intent, _ = interpret(prompt, Catalog(), lambda text: (parser.parse(text), []))
    assert calls == ["Orbit", "orbit"]
    assert intent.seed_artists == ["Orbit"] and not intent.reference_tracks
    assert intent.moods == [tag] and intent.raw_prompt == prompt


def test_activity_ends_at_music_cues_and_exclusions():
    parser = HeuristicIntentParser(lambda name: None if " and " in name else name.title())
    intent = parser.parse("for my weekend drive with Orbit and Vale, no Echo")
    assert intent.seed_artists == ["Orbit", "Vale"] and intent.exclude_artists == ["Echo"]
    assert intent.moods == ["driving"]


@pytest.mark.parametrize(("genre", "tag"), [("drum and bass", "drum and bass"), ("R&B", "rnb")])
def test_activity_keeps_compound_genres(genre, tag):
    parser = HeuristicIntentParser(str.title)
    intent = parser.parse(f"for our weekly {genre} gathering")
    assert intent.genres == [tag] and not intent.seed_artists


def test_activity_keeps_credited_and_quoted_music():
    songs = [Track("Glass Tower", "Vale"), Track("For My City", "Orbit")]

    class Catalog:
        def search(self, query, limit):
            return songs, []

    parser = HeuristicIntentParser(str.title)
    prompt = 'for a crowded rooftop like Glass Tower by Vale and "For My City"'
    intent, _ = interpret(prompt, Catalog(), lambda text: (parser.parse(text), []))
    assert intent.reference_tracks == songs and intent.seed_artists == ["Vale", "Orbit"]
    assert intent.moods == ["rooftop"]


@pytest.mark.parametrize(("request_text", "moods"), [
    ("mellow jazz after an exhausting shift", {"mellow"}),
    ("jazz on the freeway at sunrise", {"driving", "morning"}),
    ("jazz at a rooftop gathering with my friends", {"rooftop"}),
    ("jazz on our way home", {"driving"}),
    ("jazz for breakfast", set()),
    ("fast jazz for dance rehearsal", {"energetic", "danceable"}),
    ("jazz for finishing an essay", set()),
    ("jazz while packing boxes", set()),
    ("we just finished work after an overnight shift, jazz", set()),
])
def test_scene_words_never_trigger_catalog_search(request_text, moods):
    class Catalog:
        def search(self, query, limit):
            pytest.fail(f"song lookup: {query}")

    parser = HeuristicIntentParser(lambda name: pytest.fail(f"artist lookup: {name}"))
    intent, _ = interpret(request_text, Catalog(), lambda text: (parser.parse(text), []))
    assert not intent.seed_artists and not intent.reference_tracks
    assert set(intent.moods) == moods and intent.genres == ["jazz"]


def test_artist_before_location_and_companions_keeps_its_own_boundary():
    class Catalog:
        def search(self, query, limit):
            assert query == "Vale River"
            return [], []

    parser = HeuristicIntentParser(str.title)
    intent, _ = interpret("Vale River on a winding highway at dusk with family, no Echo",
                          Catalog(), lambda text: (parser.parse(text), []))
    assert intent.seed_artists == ["Vale River"] and intent.exclude_artists == ["Echo"]
    assert set(intent.moods) == {"driving", "sunset"}


@pytest.mark.parametrize("title", ["On The Horizon", "After A Storm", "Fast Lane"])
def test_explicit_title_and_artist_can_resemble_activity_clauses(title):
    song = Track(title, "After The Storm")

    class Catalog:
        def search(self, query, limit):
            return [song], []

    parser = HeuristicIntentParser({song.artist.lower(): song.artist}.get)
    intent, _ = interpret(f"like {title} by {song.artist} for lunch", Catalog(),
                          lambda text: (parser.parse(text), []))
    assert intent.reference_tracks == [song] and intent.seed_artists == [song.artist]
    assert not intent.moods
    assert parser.parse("like After The Storm").seed_artists == [song.artist]
    assert parser.parse("songs by After The Storm").seed_artists == [song.artist]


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
