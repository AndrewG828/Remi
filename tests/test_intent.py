import json

import httpx

from remi_music.intent import HeuristicIntentParser, LLMIntentParser, intent_from_dict

from .fakes import fake_catalog


def test_heuristic_finds_artists_and_moods():
    parser = HeuristicIntentParser(fake_catalog().artist_exists)
    intent = parser.parse("a playlist with Don Toliver and Drake vibes, late night, 30 songs")
    assert intent.seed_artists == ["Don Toliver", "Drake"]
    assert "late night" in intent.moods
    assert intent.length == 30
    assert intent.energy == "low"


def test_heuristic_mood_only():
    intent = HeuristicIntentParser().parse("late night chill rnb")
    assert intent.seed_artists == []
    assert set(intent.moods) >= {"late night", "chill"}
    assert intent.genres == ["rnb"]


def test_negated_genre_is_not_a_positive_tag_or_part_of_a_seed():
    parser = HeuristicIntentParser({"jigitz": "Jigitz"}.get)
    intent = parser.parse("jigitz vibes, house/EDM but not rap")
    assert set(intent.genres) == {"house", "electronic"}
    assert intent.seed_artists == ["Jigitz"]
    assert parser.parse("jigitz vibes (house/EDM not rap)").seed_artists == ["Jigitz"]
    assert parser.parse("Drake without hip hop").genres == []


def test_discovery_modifiers_do_not_hide_the_artist():
    parser = HeuristicIntentParser(fake_catalog().artist_exists)
    for prompt in ("familiar Drake vibes", "Drake throwbacks", "my top Drake songs"):
        intent = parser.parse(prompt)
        assert intent.seed_artists == ["Drake"]
        assert intent.discovery == 0.2


def test_heuristic_gym_is_high_energy_and_discovery():
    intent = HeuristicIntentParser().parse("new gym bangers")
    assert intent.energy == "high"
    assert intent.discovery == 0.8


def test_intent_from_dict_clamps():
    i = intent_from_dict({"length": 500, "discovery": 3, "energy": "loud"}, "x")
    assert i.length == 100 and i.discovery == 1.0 and i.energy is None


def test_llm_parser_parses_openai_style_response():
    payload = {"seed_artists": ["Don Toliver", "Drake"], "moods": ["late night"],
               "genres": ["melodic rap"], "energy": "low", "length": 20, "discovery": 0.5,
               "exclude_artists": [], "title": "After Hours Drive"}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(200, json={"choices": [{"message": {
            "content": "```json\n" + json.dumps(payload) + "\n```"}}]})

    p = LLMIntentParser("k", "https://llm.test/v1", "m", transport=httpx.MockTransport(handler))
    intent = p.parse("don toliver x drake late night")
    assert intent.seed_artists == ["Don Toliver", "Drake"]
    assert intent.title == "After Hours Drive"
    assert intent.length == 20
