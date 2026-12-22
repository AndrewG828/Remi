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


def test_intense_moods_do_not_become_artist_seeds():
    parser = HeuristicIntentParser({"angry": "Angry", "eminem": "Eminem",
                                    "bad day": "Bad Day", "furious": "Furious"}.get)
    for prompt in ("angry country for blowing off steam", "furious rock for a bad day"):
        intent = parser.parse(prompt)
        assert not intent.seed_artists
        assert "aggressive" in intent.moods and intent.energy == "high"
    assert parser.parse("angry Eminem tracks").seed_artists == ["Eminem"]
    assert parser.parse('songs by "Angry"').seed_artists == ["Angry"]


def test_scene_words_preserve_artist_boundaries():
    artists = ["Festival", "Miranda Lambert", "Dolly Parton", "Reba McEntire"]
    parser = HeuristicIntentParser({name.lower(): name for name in artists}.get)
    festival = parser.parse("festival EDM")
    assert not festival.seed_artists and festival.energy == "high"
    assert parser.parse("Miranda Lambert when I’m feeling nostalgic").seed_artists == ["Miranda Lambert"]
    duo = parser.parse("Dolly Parton and Reba McEntire singalongs")
    assert duo.seed_artists == ["Dolly Parton", "Reba McEntire"]


def test_heuristic_mood_only():
    intent = HeuristicIntentParser().parse("late night chill rnb")
    assert intent.seed_artists == []
    assert set(intent.moods) >= {"late night", "chill"}
    assert intent.genres == ["rnb"]


def test_legacy_search_prompt_keeps_credits_not_features_or_title_words():
    parser = HeuristicIntentParser(fake_catalog().artist_exists)
    intent = parser.parse("VOGUE (feat. Tame Impala & FKA Twigs) by Don Toliver "
                          "and One Dance by Drake and NOKIA by Drake vibes")
    assert intent.seed_artists == ["Don Toliver", "Drake"]
    assert not intent.genres and not intent.moods and intent.length == 25


def test_mixed_credits_keep_request_modifiers_and_ignore_titles():
    names = ["The Weeknd", "AC/DC", "Earth Wind & Fire", "Florence and the Machine", "50 Cent"]
    parser = HeuristicIntentParser({name.lower(): name for name in names}.get)
    prompt = ('Make me 18 tracks of chill R&B like “Rock, Love and Party” by The Weeknd, '
              'Thunderstruck by AC/DC\nSeptember by Earth Wind & Fire and '
              'Dog Days Are Over by Florence and the Machine, plus 50 Cent for studying')
    intent = parser.parse(prompt)
    assert intent.seed_artists == names
    assert set(intent.moods) == {"chill", "study"}
    assert intent.genres == ["rnb"]
    assert intent.energy == "low" and intent.length == 18
    assert intent.raw_prompt == prompt


def test_numeric_names_and_features_are_not_lengths():
    names = ["21 Savage", "50 Cent", "The 1975", "AC/DC"]
    parser = HeuristicIntentParser({name.lower(): name for name in names}.get)
    intent = parser.parse('21 Savage feat. 50 Cent, "The 1975" & AC/DC')
    assert intent.seed_artists == names
    assert intent.length == 25
    assert parser.parse("a 40-song playlist like 21 Savage").length == 40


def test_exclusions_win_over_seed_mentions_and_do_not_add_tags():
    parser = HeuristicIntentParser(fake_catalog().artist_exists)
    intent = parser.parse("Can you make a mix like Drake and Don Toliver but without Drake, no party")
    assert intent.seed_artists == ["Don Toliver"]
    assert intent.exclude_artists == ["Drake"]
    assert not intent.moods and intent.energy is None
    intent = parser.parse("Don Toliver, no songs by Drake")
    assert intent.seed_artists == ["Don Toliver"]
    assert intent.exclude_artists == ["Drake"]


def test_list_members_can_have_their_own_conjunctions():
    names = ["Earth Wind & Fire", "The Weeknd", "Florence and the Machine"]
    parser = HeuristicIntentParser({name.lower(): name for name in names}.get)
    assert parser.parse(" and ".join(names)).seed_artists == names


def test_mood_request_and_repeated_names_have_bounded_lookup_cost():
    calls = []
    parser = HeuristicIntentParser(calls.append)
    intent = parser.parse("Something peaceful and relaxing for reading")
    assert intent.energy == "low" and "chill" in intent.moods
    assert calls == []
    parser.parse(", ".join(["unknown"] * 20 + [f"artist{i}" for i in range(30)]))
    assert calls.count("unknown") == 1 and len(calls) <= 8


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
