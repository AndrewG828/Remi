import httpx
import pytest

from remi_music.intent import HeuristicIntentParser
from remi_music.models import Track
from remi_music.web.language import interpret
from remi_music.web.search import fold


class Catalog:
    songs = [
        Track("Velvet Kite", "Horizon"),
        Track("Party, Rock and Love", "Orbit"),
        Track("Signals", "Orbit"),
        Track("Signals", "Echo"),
        Track("No Rain", "Orbit"),
        Track("North", "Orbit"),
    ]
    artists = ["Horizon", "Orbit", "Echo", "North", "Axis"]

    def __init__(self):
        self.calls = []

    def search(self, query, limit):
        self.calls.append(query)
        # Deliberately include unrelated results first.
        return [Track("Other", "Other"), *(t for t in self.songs if fold(t.name) in fold(query))], [
            {"name": name} for name in self.artists if fold(name) == fold(query)
        ]


def parse(text):
    parser = HeuristicIntentParser({name.lower(): name for name in Catalog.artists}.get)
    return parser.parse(text), [Track("Extra", "Axis")]


@pytest.mark.parametrize("reference", [
    "Velvet Kite", "Velvet Kite by Horizon", "“Velvet Kite”", "'Velvet Kite' by Horizon",
])
def test_mixed_reference(reference):
    prompt = f"Make me 18 tracks like {reference} but more mellow dancehall, plus Echo, without Axis"
    intent, extra = interpret(prompt, Catalog(), parse)
    assert intent.raw_prompt == prompt and intent.length == 18
    assert intent.reference_tracks == [Catalog.songs[0]]
    assert intent.seed_artists == ["Horizon", "Echo"]
    assert intent.moods == ["mellow"] and intent.energy == "low"
    assert intent.genres == ["dancehall"]
    assert intent.exclude_artists == ["Axis"] and not extra


@pytest.mark.parametrize("title", ["Pink + White", "Black and Gold", "Waiting for You"])
def test_exact_credit_protects_unquoted_title_separators(title):
    catalog = Catalog()
    catalog.songs = [Track(title, "Orbit")]
    intent, _ = interpret(f"something like {title} by Orbit for studying", catalog, parse)
    assert intent.reference_tracks == catalog.songs
    assert intent.moods == ["study"]
    assert catalog.calls.count(title) == 1


def test_explicit_credit_allows_feature_suffix_but_not_remix_or_wrong_artist():
    catalog = Catalog()
    catalog.songs = [Track("Signal (feat. Echo)", "Orbit"), Track("Signal (Remix)", "Orbit"),
                     Track("Signal (ft. Horizon)", "Axis")]
    catalog.search = lambda query, limit: (catalog.songs, [])
    intent, _ = interpret("like Signal by Orbit", catalog, parse)
    assert intent.reference_tracks == [catalog.songs[0]]


def test_multiple_credits_quotes_and_duplicates():
    prompt = ('chill like "Party, Rock and Love" by Orbit and Signals by Echo '
              'and Velvet Kite, Velvet Kite for a late night drive')
    intent, extra = interpret(prompt, Catalog(), parse)
    assert intent.reference_tracks == [Catalog.songs[i] for i in (1, 3, 0)]
    assert intent.seed_artists == ["Orbit", "Echo", "Horizon"]
    assert set(intent.moods) == {"chill", "late night", "driving"} and not intent.genres
    assert extra == [Track("Extra", "Axis")]


def test_exclusions_apply_to_references_and_reset_before_positive_clause():
    prompt = 'like "No Rain" and Velvet Kite without Horizon or Axis but more dreamy, not too upbeat'
    intent, _ = interpret(prompt, Catalog(), parse)
    assert intent.reference_tracks == [Catalog.songs[4]]
    assert intent.seed_artists == ["Orbit"] and intent.exclude_artists == ["Horizon", "Axis"]
    assert intent.moods == ["dreamy"]


@pytest.mark.parametrize("text", ["Signals", "Signals by Axis", "North", "not Velvet Kite", "Velvet"])
def test_no_guess_for_covers_wrong_credit_artist_collision_negative_or_substring(text):
    intent, _ = interpret(f"chill like {text}", Catalog(), parse)
    assert not intent.reference_tracks


def test_scene_and_comparative_negation_without_catalog_search():
    catalog = Catalog()
    intent, _ = interpret("laid-back dancehall for a midnight cruise, less hype, no rap", catalog, parse)
    assert not catalog.calls
    assert set(intent.moods) == {"chill", "late night", "driving"}
    assert intent.genres == ["dancehall"] and intent.energy == "low"


def test_search_is_bounded_and_cached():
    catalog = Catalog()
    interpret(", ".join(["Velvet Kite"] * 10 + [f'"Missing {i}"' for i in range(20)]), catalog, parse)
    assert len(catalog.calls) <= 8
    assert sum(fold(query) == "velvet kite" for query in catalog.calls) <= 1


def test_catalog_outage_still_parses_artist_and_context():
    class Offline:
        def search(self, query, limit):
            raise httpx.ConnectError("offline")

    intent, _ = interpret("Velvet Kite by Horizon for studying", Offline(), parse)
    assert intent.seed_artists == ["Horizon"] and intent.moods == ["study"]
    assert not intent.reference_tracks


@pytest.mark.parametrize(("prompt", "genres", "moods", "artists"), [
    ("Horizon, but only the dancehall side of Velvet Kite", ["dancehall"], [], ["Horizon"]),
    ("something like Velvet Kite by Horizon but more mellow, with Echo", [], ["mellow"],
     ["Horizon", "Echo"]),
])
def test_conversation(prompt, genres, moods, artists):
    catalog = Catalog()
    intent, _ = interpret(prompt, catalog, parse)
    assert intent.reference_tracks == [catalog.songs[0]]
    assert intent.genres == genres and intent.moods == moods
    assert intent.seed_artists == artists
    assert all(q in ("Velvet Kite", "Horizon", "Echo") for q in catalog.calls)


def test_do_not_send_unstructured_sentences_as_song_queries():
    catalog = Catalog()
    interpret("I just got back home after a very long day at work", catalog, parse)
    assert not catalog.calls


def test_limit_references_in_request_order():
    catalog = Catalog()
    catalog.songs = [Track(f"Cue {i}", "Orbit") for i in range(12)]
    intent, _ = interpret(", ".join(f'"{t.name}"' for t in catalog.songs), catalog, parse)
    assert intent.reference_tracks == catalog.songs[:5]
    assert len(catalog.calls) == 5
