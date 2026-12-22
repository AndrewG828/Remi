"""Parse a natural-language playlist request into a structured Intent.

The LLM only extracts structure (artists, moods, energy, length). It never
picks songs, so it can't hallucinate tracks that don't exist.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

import httpx

from .models import Intent, Track

SYSTEM_PROMPT = """You turn music playlist requests into JSON. Return ONLY a JSON object with:
- "seed_artists": list of real artist names explicitly mentioned or clearly implied (e.g. "OVO sound" -> ["Drake", "PARTYNEXTDOOR"]). Use correct spelling/capitalization.
- "moods": list of short mood/vibe/context descriptors as tags, e.g. "late night", "chill", "moody", "party", "workout", "sad", "romantic". 1-5 items.
- "genres": list of genres as tags, e.g. "hip-hop", "rnb", "trap", "melodic rap", "indie pop". 0-4 items; infer from seed artists if helpful.
- "energy": "low", "medium", "high", or null.
- "length": number of songs requested (default 25, max 100).
- "discovery": 0.0-1.0. 0.2 if they want familiar songs/favorites, 0.8 if they want new/underground/discover, else 0.5.
- "exclude_artists": artists they explicitly don't want.
- "title": a short creative playlist title (max 6 words)."""


class LLMIntentParser:
    """Works with any OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, api_key: str, base_url: str, model: str,
                 transport: httpx.BaseTransport | None = None):
        if not model:
            raise ValueError("LLM_MODEL must be set to use the LLM parser")
        self.model = model
        self._http = httpx.Client(base_url=base_url, timeout=60, transport=transport,
                                  headers={"Authorization": f"Bearer {api_key}"})

    def parse(self, prompt: str) -> Intent:
        resp = self._http.post("/chat/completions", json={
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        })
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return intent_from_dict(_extract_json(content), prompt)


def _extract_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def intent_from_dict(d: dict, prompt: str) -> Intent:
    energy = d.get("energy")
    return Intent(
        seed_artists=[str(a) for a in d.get("seed_artists") or []],
        moods=[str(m).lower() for m in d.get("moods") or []],
        genres=[str(g).lower() for g in d.get("genres") or []],
        energy=energy if energy in ("low", "medium", "high") else None,
        length=max(5, min(int(d.get("length") or 25), 100)),
        discovery=max(0.0, min(float(d.get("discovery", 0.5)), 1.0)),
        exclude_artists=[str(a) for a in d.get("exclude_artists") or []],
        title=str(d.get("title") or "")[:60],
        raw_prompt=prompt,
    )


# ---- heuristic fallback ----------------------------------------------------

MOOD_LEXICON = {
    "late night": "late night", "late-night": "late night", "night": "night", "midnight": "late night",
    "2am": "late night", "3am": "late night", "chill": "chill", "chilled": "chill", "relax": "chill",
    "mellow": "mellow", "sad": "sad", "heartbreak": "sad", "moody": "moody", "dark": "dark",
    "hype": "hype", "party": "party", "turn up": "party", "workout": "workout", "gym": "workout",
    "romantic": "romantic", "love": "love", "summer": "summer", "rainy": "rainy", "rain": "rainy",
    "drive": "driving", "driving": "driving", "focus": "focus", "study": "study", "happy": "happy",
    "sleep": "sleep", "dreamy": "dreamy", "atmospheric": "atmospheric", "vibey": "chill",
    "sunday": "chill", "morning": "morning", "melancholy": "melancholy", "aggressive": "aggressive",
}
GENRE_LEXICON = {
    "rap": "rap", "hip hop": "hip-hop", "hip-hop": "hip-hop", "trap": "trap", "r&b": "rnb",
    "rnb": "rnb", "pop": "pop", "indie": "indie", "rock": "rock", "edm": "electronic",
    "house": "house", "techno": "techno", "lofi": "lo-fi", "lo-fi": "lo-fi", "jazz": "jazz",
    "country": "country", "afrobeats": "afrobeats", "drill": "drill", "soul": "soul",
    "punk": "punk", "metal": "metal", "kpop": "k-pop", "k-pop": "k-pop", "latin": "latin",
    "reggaeton": "reggaeton", "alternative": "alternative", "electronic": "electronic",
}
# Direct negations should not generate positive charts or artist lookups.
# This is not a hard exclusion of tracks with those tags.
NEGATED_GENRE = re.compile(
    r"\b(?:but\s+)?(?:not|no|without)\s+(?:"
    + "|".join(map(re.escape, sorted(GENRE_LEXICON, key=len, reverse=True))) + r")\b"
)
ENERGY_WORDS = {
    "low": {"chill", "mellow", "sleep", "sad", "relax", "calm", "soft", "late night", "rainy", "focus"},
    "high": {"hype", "party", "workout", "gym", "turn up", "energetic", "aggressive", "banger", "bangers"},
}
FILLER = re.compile(
    r"\b(make|me|give|a|an|the|playlist|songs?|tracks?|music|with|of|for|some|vibes?|vibe|type|"
    r"like|similar|to|sounds?|ish|please|i|want|need|that|feel|feels|energy|mix|style|kinda|"
    r"\d+)\b",
    re.I,
)


def spotify_seeds(parser, prompt: str, artists: dict[str, float], spotify) -> tuple[Intent, list[Track]]:
    """Request-local lookups: Spotify history, live search, then the fallback catalog."""
    known = {name.casefold(): name for name in artists}
    found: dict[str, list[Track]] = {}

    def tracks(name: str) -> list[Track]:
        key = name.casefold()
        if key not in found:
            try:
                found[key] = spotify.artist_tracks(name) if spotify else []
            except (httpx.HTTPError, RuntimeError):
                found[key] = []
        return found[key]

    def resolve(name: str) -> str | None:
        if name.casefold() in known:
            return known[name.casefold()]
        hits = tracks(name)
        return hits[0].artist if hits else parser.resolve(name)

    if isinstance(parser, HeuristicIntentParser):
        intent = HeuristicIntentParser(resolve).parse(prompt)
    else:
        intent = parser.parse(prompt)
    return intent, [t for seed in intent.seed_artists for t in tracks(seed)]


class HeuristicIntentParser:
    """No-LLM parser: keyword lexicons plus artist lookups for leftover phrases."""

    def __init__(self, artist_resolver: Callable[[str], str | None] | None = None):
        self.resolve = artist_resolver or (lambda _: None)

    def parse(self, prompt: str) -> Intent:
        text = NEGATED_GENRE.sub(" , ", prompt.lower())
        moods, genres = [], []
        for phrase in sorted(MOOD_LEXICON, key=len, reverse=True):
            if re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", text):
                if MOOD_LEXICON[phrase] not in moods:
                    moods.append(MOOD_LEXICON[phrase])
                text = re.sub(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", " , ", text)
        for phrase in sorted(GENRE_LEXICON, key=len, reverse=True):
            if re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", text):
                if GENRE_LEXICON[phrase] not in genres:
                    genres.append(GENRE_LEXICON[phrase])
                text = re.sub(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", " , ", text)

        m = re.search(r"\b(\d{1,3})\s*(songs|tracks)?\b", prompt.lower())
        length = int(m.group(1)) if m else 25

        energy = None
        flat = set(moods) | set(prompt.lower().split())
        if flat & ENERGY_WORDS["high"]:
            energy = "high"
        elif flat & ENERGY_WORDS["low"]:
            energy = "low"

        artists = []
        # Whatever isn't a mood/genre/filler word may be an artist name; verify each
        # chunk with the catalog resolver.
        leftovers = FILLER.sub(" ", text)
        leftovers = re.sub(r"\b(new artists?|new|discover|deep cuts?|fresh|underground|"
                           r"bangers?|(?:my )?favou?rites?|mostly new|familiar|my top|throwbacks?)\b",
                           " ", leftovers)
        for chunk in re.split(r",|\band\b|&|\+|/|\bx\b|\bor\b", leftovers, flags=re.I):
            chunk = re.sub(r"\s+", " ", chunk).strip(" .!?-'\"()")
            if len(chunk) < 2:
                continue
            name = self.resolve(chunk)
            if name and name not in artists:
                artists.append(name)

        discovery = 0.5
        if re.search(r"\b(new|discover|underground|haven't heard|fresh|deep cuts?)\b", text):
            discovery = 0.8
        elif re.search(r"\b(favorites|favourites|my top|familiar|throwbacks?)\b", text):
            discovery = 0.2

        return Intent(seed_artists=artists, moods=moods, genres=genres, energy=energy,
                      length=max(5, min(length, 100)), discovery=discovery, raw_prompt=prompt)
