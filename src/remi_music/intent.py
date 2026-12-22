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
    "peaceful": "chill", "relaxing": "chill", "calm": "chill", "cozy": "chill", "soft": "soft",
    "studying": "study", "reading": "focus", "working": "focus", "running": "workout",
    "working out": "workout", "road trip": "driving", "upbeat": "energetic", "energetic": "energetic",
    "high energy": "energetic", "low energy": "mellow", "nostalgic": "nostalgic",
    "dancing": "party", "dinner": "dinner", "sunset": "sunset", "beach": "summer",
    "laid back": "chill", "laid-back": "chill", "low key": "chill", "low-key": "chill",
    "lowkey": "chill", "unwind": "chill", "wind down": "chill", "winding down": "chill",
    "slower": "mellow", "mellower": "mellow", "chiller": "chill", "softer": "soft",
    "chill out": "chill", "smooth": "smooth", "downtempo": "mellow", "slow": "mellow",
    "cruising": "driving", "cruise": "driving", "drives": "driving", "commute": "driving",
    "after dark": "late night", "after hours": "late night", "golden hour": "sunset",
    "sunsets": "sunset", "rooftop": "rooftop", "poolside": "summer", "pre-game": "party",
    "pregame": "party", "dance floor": "party", "club": "party", "danceable": "danceable",
    "lifting": "workout", "run": "workout", "cardio": "workout", "pump up": "hype",
    "faster": "energetic", "high-energy": "energetic", "low-energy": "mellow",
    "coding": "focus", "deep work": "focus", "concentrate": "focus", "homework": "study",
    "fall asleep": "sleep", "sleepy": "sleep", "date night": "romantic", "breakup": "sad",
}
GENRE_LEXICON = {
    "rap": "rap", "hip hop": "hip-hop", "hip-hop": "hip-hop", "trap": "trap", "r&b": "rnb",
    "rnb": "rnb", "pop": "pop", "indie": "indie", "rock": "rock", "edm": "electronic",
    "house": "house", "techno": "techno", "lofi": "lo-fi", "lo-fi": "lo-fi", "jazz": "jazz",
    "country": "country", "afrobeats": "afrobeats", "drill": "drill", "soul": "soul",
    "punk": "punk", "metal": "metal", "kpop": "k-pop", "k-pop": "k-pop", "latin": "latin",
    "reggaeton": "reggaeton", "alternative": "alternative", "electronic": "electronic",
    "classical": "classical", "ambient": "ambient", "disco": "disco", "funk": "funk",
    "blues": "blues", "reggae": "reggae", "folk": "folk", "instrumental": "instrumental",
    "dubstep": "dubstep", "synthwave": "synthwave", "hiphop": "hip-hop", "lo fi": "lo-fi",
    "dancehall": "dancehall", "dance hall": "dancehall", "amapiano": "amapiano",
    "afrobeat": "afrobeat", "garage": "garage", "dnb": "drum and bass", "grime": "grime",
    "shoegaze": "shoegaze", "acoustic": "acoustic", "phonk": "phonk", "salsa": "salsa",
}
NEGATION = re.compile(
    r"\b(?:not(?! only\b)|no|without|except|exclude|excluding|avoid|skip|less|minus|"
    r"(?:don't|do not) (?:want|include|play)|nothing (?:too|like)|leave out)\b"
)
LENGTH = re.compile(r"\b(\d{1,3})[\s-]*(?:songs?|tracks?|tunes?)\b")
JOIN = re.compile(r"(\b(?:and|or|x)\b|[&+])")
MAX_LOOKUPS = 8
ENERGY_WORDS = {
    "low": {"chill", "mellow", "sleep", "sad", "relax", "calm", "soft", "late night", "rainy", "focus", "study"},
    "high": {"hype", "party", "workout", "gym", "turn up", "energetic", "aggressive", "banger", "bangers"},
}
FILLER = re.compile(
    r"\b(?:make it|keep it|a little|a bit|only the|side of|along the lines of|reminds me of|"
    r"make|create|build|generate|put together|me|give|a|an|playlist|songs?|tracks?|tunes?|"
    r"music|with|of|for|some|vibes?|type|like|similar|to|sounds?|ish|please|i|want|need|that|"
    r"feels?|energy|mix|style|kinda|can|could|you|play|recommend|more|something|inspired|based on|"
    r"including|include|from|around|plus|but|also|artists?|looking|listen|my|by|mostly|really|"
    r"new|discover|deep cuts?|fresh|underground|bangers?|favou?rites?|familiar|top|throwbacks?|"
    r"bit|too|much|leaning|touch of|alongside)\b"
)


def _strip_titles(text: str) -> str:
    """Keep request context and primary credits, not tags embedded in song titles."""
    text = re.sub(r"\((?:feat(?:uring)?|ft)\b[^)]*\)", "", text)
    text = re.sub(r"""(?:"[^"]*"|(?<!\w)'[^']*')(?=\s+by\b)""", " like ", text)
    clauses = []
    for clause in re.split(r"[,;\n]", text):
        parts = re.split(r"\bby\s+", clause)
        if len(parts) == 1:
            clauses.append(clause)
            continue
        # Preserve modifiers before "like TITLE by ..." or "songs by ...".
        prefix = re.search(r"^.*?\b(?:like|similar to|inspired|based on)\b", parts[0])
        if not prefix:
            prefix = re.search(r"^.*\b(?:songs?|tracks?|playlist|mix)\b", parts[0])
        context = prefix[0] if prefix else ""
        if NEGATION.search(context):
            parts[1] = context + " " + parts[1]
        else:
            clauses.append(context)
        for credit in parts[1:-1]:
            # In "A and B and TITLE by C", A and B may be one artist.
            chunks = re.split(r"\s+(and|&|\+|plus)\s+", credit)
            clauses.append(" ".join(chunks[:-2]) if len(chunks) > 1 else credit)
        clauses.append(parts[-1])
    return ",".join(clauses)


def _extract_tags(text: str, lexicon: dict[str, str]) -> tuple[str, list[str]]:
    tags = []
    for phrase in sorted(lexicon, key=len, reverse=True):
        text, count = re.subn(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", ",", text)
        if count and lexicon[phrase] not in tags:
            tags.append(lexicon[phrase])
    return text, tags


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
        text = _strip_titles(prompt.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"'))
        count = LENGTH.search(text)
        length = int(count[1]) if count else 25
        text = LENGTH.sub(",", text)
        positive, negative = [], []
        for clause in re.split(r",|\bbut\b", text):
            head, *excluded = NEGATION.split(clause)
            positive.append(head)
            negative.extend(excluded)
        text = ",".join(positive)
        leftovers, moods = _extract_tags(text, MOOD_LEXICON)
        leftovers, genres = _extract_tags(leftovers, GENRE_LEXICON)
        flat = set(moods) | set(re.findall(r"\w+", text))
        energy = None
        if flat & ENERGY_WORDS["high"]:
            energy = "high"
        elif flat & ENERGY_WORDS["low"]:
            energy = "low"

        # Verify compound names intact before interpreting conjunctions as lists.
        # The resolver can involve a network request, including for misses.
        cache: dict[str, str | None] = {}

        def lookup(candidate: str) -> str | None:
            candidate = " ".join(candidate.split()).strip(" .!?-'\"():")
            if not candidate or candidate == "the" or not any(c.isalnum() for c in candidate):
                return None
            if candidate not in cache and len(cache) < MAX_LOOKUPS and len(candidate) <= 100:
                cache[candidate] = self.resolve(candidate)
            return cache.get(candidate)

        def names(value: str) -> list[str]:
            result = []
            value = re.sub(r"\b(?:feat(?:uring)?|ft)\b\.?", ",", value)
            for chunk in FILLER.sub(",", value).split(","):
                chunk = re.sub(r"^\s*(?:and\b|or\b|[+&/])|(?:\b(?:and|or)|[+&/])\s*$", "", chunk)
                name = lookup(chunk)
                if name:
                    result.append(name)
                    continue
                # A list can itself contain duos or bands with conjunctions.
                parts = JOIN.split(chunk)
                i = 0
                while i < len(parts):
                    part = parts[i]
                    if i + 2 < len(parts) and (pair := lookup("".join(parts[i:i + 3]))):
                        result.append(pair)
                        i += 4
                        continue
                    if artist := lookup(part):
                        result.append(artist)
                    elif "/" in part:
                        result.extend(filter(None, map(lookup, part.split("/"))))
                    i += 2
            return list(dict.fromkeys(result))

        artists = names(leftovers)
        excluded_text, _ = _extract_tags(",".join(negative), GENRE_LEXICON)
        excluded_text, _ = _extract_tags(excluded_text, MOOD_LEXICON)
        exclusions = names(excluded_text)
        artists = [artist for artist in artists if artist not in exclusions]

        discovery = 0.5
        if re.search(r"\b(new|discover|underground|haven't heard|fresh|deep cuts?)\b", text):
            discovery = 0.8
        elif re.search(r"\b(favorites|favourites|my top|familiar|throwbacks?)\b", text):
            discovery = 0.2

        return Intent(seed_artists=artists, moods=moods, genres=genres, energy=energy,
                      length=max(5, min(length, 100)), discovery=discovery, raw_prompt=prompt,
                      exclude_artists=exclusions)
