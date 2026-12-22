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
    "quiet": "mellow", "bright": "happy",
    "hype": "hype", "party": "party", "turn up": "party", "workout": "workout", "gym": "workout",
    "romantic": "romantic", "love": "love", "summer": "summer", "rainy": "rainy", "rain": "rainy",
    "drive": "driving", "driving": "driving", "focus": "focus", "study": "study", "happy": "happy",
    "sleep": "sleep", "dreamy": "dreamy", "atmospheric": "atmospheric", "vibey": "chill",
    "sunday": "chill", "morning": "morning", "melancholy": "melancholy", "aggressive": "aggressive",
    "angry": "aggressive", "furious": "aggressive", "blowing off steam": "aggressive",
    "blow off steam": "aggressive", "bad day": "sad",
    "festival": "energetic", "singalongs": "singalong", "sing-alongs": "singalong",
    "sing along": "singalong", "singing along": "singalong", "karaoke": "singalong",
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
    "highway": "driving", "freeway": "driving", "way home": "driving",
    "sunrise": "morning", "dawn": "morning", "dusk": "sunset",
    "dance practice": "danceable", "dance rehearsal": "danceable", "fast": "energetic",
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
    "d&b": "drum and bass", "drum & bass": "drum and bass", "drum n bass": "drum and bass",
    "drum and bass": "drum and bass", "drum 'n' bass": "drum and bass",
    "electronica": "electronic", "electronic dance music": "electronic", "ukg": "uk garage",
    "k pop": "k-pop", "korean pop": "k-pop", "k-r&b": "k-rnb", "krnb": "k-rnb",
    "k r&b": "k-rnb", "korean r&b": "k-rnb", "k-hip hop": "k-hip-hop", "khiphop": "k-hip-hop",
    "k-hip-hop": "k-hip-hop", "k-rnb": "k-rnb", "k hip hop": "k-hip-hop", "k hip-hop": "k-hip-hop",
    "k-hiphop": "k-hip-hop", "korean hip hop": "k-hip-hop", "korean hip-hop": "k-hip-hop",
    "reggaetón": "reggaeton", "reggaeton latino": "reggaeton", "regional mexicano": "regional mexican",
    "alt rock": "alternative rock", "alt-rock": "alternative rock", "pop-punk": "pop punk",
    "rock en español": "latin rock", "rock and roll": "rock", "rock & roll": "rock",
    "pop country": "country pop", "alt-country": "alternative country", "alt country": "alternative country",
    "honky-tonk": "honky tonk", "americana": "americana", "grunge": "grunge", "emo": "emo",
    "post-punk": "post-punk", "post punk": "post-punk", "metalcore": "metalcore",
    "nu metal": "nu metal", "heavy metal": "heavy metal", "thrash metal": "thrash metal",
    "dream pop": "dream pop", "indie pop": "indie pop", "synthpop": "synthpop",
}
# Keep the precise tag for subgenre catalogs and a parent for broader catalog labels.
_FAMILIES = {
    "house": ("deep house", "tech house", "progressive house", "afro house", "tropical house",
              "bass house", "future house", "melodic house", "electro house", "slap house", "acid house"),
    "techno": ("melodic techno", "hard techno", "acid techno", "minimal techno"),
    "electronic": ("future bass", "trance", "psytrance", "hardstyle", "big room", "uk garage",
                   "breakbeat", "electro", "melodic dubstep", "liquid drum and bass"),
    "country": ("country pop", "outlaw country", "modern country", "classic country", "country rock",
                "alternative country", "traditional country", "bro country", "red dirt", "honky tonk",
                "bluegrass", "country rap", "country folk", "texas country"),
    "k-pop": ("k-pop girl groups", "k-pop boy groups", "k-pop ballads", "k-pop dance"),
    "latin": ("latin pop", "latin trap", "latin rock", "bachata", "merengue", "cumbia", "dembow",
              "regional mexican", "corridos tumbados", "corridos", "banda", "norteño", "urbano latino"),
    "rock": ("alternative rock", "classic rock", "hard rock", "soft rock", "indie rock", "garage rock",
             "punk rock", "progressive rock", "psychedelic rock", "pop rock", "southern rock", "emo rock"),
    "punk": ("pop punk",),
}
_PARENT = {tag: parent for parent, tags in _FAMILIES.items() for tag in tags}
GENRE_LEXICON.update({tag: tag for tag in _PARENT})
for _tag in _FAMILIES["k-pop"]:
    for _prefix in ("kpop", "k pop", "k-pop"):
        _alias = _tag.replace("k-pop", _prefix)
        GENRE_LEXICON[_alias] = GENRE_LEXICON[_alias.removesuffix("s")] = _tag
NEGATION = re.compile(
    r"\b(?:(?:don't|dont|do not|never) (?:want|include|play|add|use|put|give me)|"
    r"not(?! only\b)|no|without|except|exclude|excluding|avoid|skip|less|minus|"
    r"nothing|leave out|stay away from|steer clear of|other than|free of)\b"
)
_LEAVE_OUT = re.compile(r"\bleave (?!out\b)([^,;\n]+?) out\b", re.I)


def normalize_request(text: str) -> str:
    text = text.translate(str.maketrans("“”‘’\x00", "\"\"'' "))
    return _LEAVE_OUT.sub(r"leave out \1", text)


LENGTH = re.compile(r"\b(\d{1,3})[\s-]*(?:songs?|tracks?|tunes?)\b")
JOIN = re.compile(r"(\b(?:and|or|x)\b|[&+])")
MAX_LOOKUPS = 8
ENERGY_WORDS = {
    "low": {"chill", "mellow", "sleep", "sad", "relax", "calm", "soft", "late night", "rainy", "focus", "study"},
    "high": {"hype", "party", "workout", "gym", "turn up", "energetic", "aggressive", "banger", "bangers"},
}
FILLER = re.compile(
    r"\b(?:when )?(?:i'm|i am|im|you're|you are) feeling\b|"
    r"\b(?:make it|keep it|a little|a bit|only the|side of|along the lines of|reminds me of|"
    r"(?:before|after|during|at)(?:[ \t]+|-)(?:work|school|class)|"
    r"make|create|build|generate|put together|me|give|a|an|playlist|songs?|tracks?|tunes?|"
    r"music|with|of|for|some|vibes?|type|like|similar|to|sounds?|ish|please|i|want|need|that|"
    r"feels?|energy|mix|style|kinda|can|could|you|play|recommend|more|something|inspired|based on|"
    r"including|include|from|around|plus|but|also|artists?|looking|listen|my|by|mostly|really|"
    r"new|discover|deep cuts?|fresh|underground|bangers?|favou?rites?|familiar|top|throwbacks?|"
    r"bit|too|much|leaning|touch of|alongside|anything|any|stuff|hear|just|at all|"
    r"featuring|sounding|heavy on|sprinkle in|throw in|add|kind of)\b(?!\$)"
)


def _strip_titles(text: str) -> str:
    """Keep request context and primary credits, not tags embedded in song titles."""
    text = re.sub(r"\((?:feat(?:uring)?|ft)\b[^)]*\)", "", text, flags=re.I)
    text = re.sub(r"""(?:"[^"]*"|(?<!\w)'[^']*')(?=\s+by\b)""", " like ", text, flags=re.I)
    # "Without anything by ..." is an exclusion, not a title and a positive credit.
    text = re.sub(r"\b(anything|something|nothing|stuff|music|songs?|tracks?|inspired)\s+by\b", r"\1 ", text, flags=re.I)
    clauses = []
    for clause in re.split(r"[,;\n]", text):
        parts = re.split(r"\bby\s+", clause, flags=re.I)
        if len(parts) == 1:
            clauses.append(clause)
            continue
        # Preserve modifiers before "like TITLE by ..." or "songs by ...".
        prefix = re.search(r"^.*?\b(?:like|similar to|inspired|based on)\b", parts[0], re.I)
        if not prefix:
            prefix = re.search(r"^.*\b(?:songs?|tracks?|playlist|mix)\b", parts[0], re.I)
        context = prefix[0] if prefix else ""
        if NEGATION.search(context.lower()):
            parts[1] = context + " " + parts[1]
        else:
            clauses.append(context)
        for credit in parts[1:-1]:
            # In "A and B and TITLE by C", A and B may be one artist.
            chunks = re.split(r"\s+(and|&|\+|plus)\s+", credit, flags=re.I)
            clauses.append(" ".join(chunks[:-2]) if len(chunks) > 1 else credit)
        clauses.append(parts[-1])
    return ",".join(clauses)


_TAGS = sorted(MOOD_LEXICON.keys() | GENRE_LEXICON.keys(), key=len, reverse=True)
TAG_PATTERN = re.compile(rf"\b(?:{'|'.join(map(re.escape, _TAGS))})\b", re.I)
# Separate the setting from catalog queries, without swallowing an explicit
# name or title. Bare "with" can introduce an artist; require a social noun.
QUOTED = re.compile(r'''"[^"]+"|(?<!\w)'(?:[^']|'(?=\w))+'(?!\w)''')
_DETERMINER = r"(?:a|an|the|my|our|your|this|that)"
_ACTIVITY_START = (
    r"(?:i|we)[ \t]+(?:just|recently)[ \t]+(?:got|came|arrived|started|finished|left)\b|"
    rf"(?:for|after|before|during|on|at|in)[ \t]+{_DETERMINER}[ \t]+|"
    rf"with[ \t]+(?:{_DETERMINER}[ \t]+)?(?:friends|family|classmates|coworkers|roommates)\b|"
    r"(?:for|while|during|after|before|at)[ \t]+(?=(?:[a-z]{3,}ing|breakfast|brunch|lunch|dinner|"
    r"dawn|dusk|sunrise|sunset|night|midnight|(?:\w+[ \t]+)?(?:practice|rehearsal|training))\b)"
)
ACTIVITY = re.compile(
    r"(?<!like )(?<!by )(?<!include )(?<!without )(?<!skip )(?<!no )(?<!avoid )(?<!with )"
    rf"\b(?:{_ACTIVITY_START})"
    # Consume tags atomically so "drum and bass" and "R&B" stay intact.
    # A trailing "by" makes this a credited title, not a setting.
    rf"(?:(?!\bby\b)(?>{TAG_PATTERN.pattern}|.))*?"
    r"""(?=[,;\n+&"]|(?<!\w)'|\b(?:and|or|plus|but|with|including|alongside|like|"""
    r"similar to|inspired by|based on|featuring|include|add|play|from|for)\b|"
    rf"{NEGATION.pattern}|\Z)", re.I,
)
_SCENE_OR_QUOTE = re.compile(rf"{QUOTED.pattern}|{ACTIVITY.pattern}", re.I)
CONTEXT = re.compile(rf"{LENGTH.pattern}|{FILLER.pattern}|{TAG_PATTERN.pattern}", re.I)


def _scene_hints(match: re.Match) -> str:
    if match[0].startswith(('"', "'")):
        return match[0]
    return " " + " ".join(m[0].lower() for m in CONTEXT.finditer(match[0])) + " "


_PROPER = r"[A-Z0-9][\w$'’.-]*"
_NAME = re.compile(
    rf'(?<!\w)(?:"[^"]+"|{_PROPER}(?:,\s+[Tt]he)?(?:[ \t]+{_PROPER})+'
    r'|(?<=like )the \w+)'
)


def _protect_names(text: str, lookup: Callable[[str], str | None]) -> tuple[str, dict[str, str]]:
    """Shield confirmed names before removing context words. Plain names need no extra lookup."""
    protected = {}

    def replace(match: re.Match) -> str:
        raw = match[0]
        value = raw.strip('"').lower()
        if not ("," in raw or '"' in raw or FILLER.search(value) or TAG_PATTERN.search(value) or NEGATION.search(value)):
            return raw
        # A capitalized request or genre alone is not evidence of an artist.
        if not raw.startswith('"'):
            remainder = FILLER.sub("", TAG_PATTERN.sub("", value)).strip()
            explicit = re.search(r"\b(?:like|by|include|without|avoid|skip)\s+$", text[:match.start()], re.I)
            if NEGATION.match(value) and not explicit:
                return raw
            if not remainder and (not explicit or TAG_PATTERN.fullmatch(value)):
                return raw
        name = lookup(value)
        if not name or name.casefold() != value.casefold().rstrip("!?"):
            return raw
        marker = f"\x00{len(protected)}\x00"
        protected[marker] = name
        return marker

    return _NAME.sub(replace, text), protected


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
        cache: dict[str, str | None] = {}

        def lookup(candidate: str) -> str | None:
            candidate = " ".join(candidate.split()).strip(" !?-'\"():")
            if not candidate.endswith(".."):
                candidate = candidate.strip(".")
            if not candidate or candidate == "the" or not any(c.isalnum() for c in candidate):
                return None
            if candidate not in cache and len(cache) < MAX_LOOKUPS and len(candidate) <= 100:
                cache[candidate] = self.resolve(candidate)
            return cache.get(candidate)

        text = _SCENE_OR_QUOTE.sub(_scene_hints, normalize_request(prompt))
        text = _strip_titles(text)
        text, protected = _protect_names(text, lookup)
        text = text.lower()
        count = LENGTH.search(text)
        length = int(count[1]) if count else 25
        text = LENGTH.sub(",", text)
        positive, negative = [], []
        for clause in re.split(r",|\bbut\b", text):
            head, *excluded = NEGATION.split(clause)
            positive.append(head)
            negative.extend(excluded)
        text = ",".join(positive)
        leftovers, genres = _extract_tags(text, GENRE_LEXICON)
        genres = list(dict.fromkeys([*genres, *(_PARENT[g] for g in genres if g in _PARENT)]))
        leftovers, moods = _extract_tags(leftovers, MOOD_LEXICON)
        flat = set(moods) | set(re.findall(r"\w+", text))
        energy = None
        if flat & ENERGY_WORDS["high"]:
            energy = "high"
        elif flat & ENERGY_WORDS["low"]:
            energy = "low"

        # Verify compound names intact before interpreting conjunctions as lists.
        # The resolver can involve a network request, including for misses.
        def names(value: str) -> list[str]:
            result = []
            value = re.sub(r"(\x00\d+\x00)", r",\1,", value)
            value = re.sub(r"\b(?:feat(?:uring)?|ft)\b\.?", ",", value)
            for chunk in FILLER.sub(",", value).split(","):
                chunk = re.sub(r"^\s*(?:and\b|or\b|[+&/])|(?:\b(?:and|or)|[+&/])\s*$", "", chunk)
                name = protected.get(chunk.strip()) or lookup(chunk)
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
