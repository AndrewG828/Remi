"""Turn a prompt into an intent: from the bundled song facts when they cover it, else from the catalog."""

import re
from collections.abc import Callable

import httpx

from ..followup import change, plain, split
from ..history import TasteProfile
from ..intent import (
    ACTIVITY,
    CONTEXT,
    MAX_LOOKUPS,
    NEGATION,
    QUOTED,
    HeuristicIntentParser,
    LLMIntentParser,
    normalize_request,
    spotify_seeds,
)
from ..match import Matcher
from ..models import Intent, Track
from ..recommender import RecommenderConfig
from . import prompt_match, scenes
from .search import fold

_MAX_REFERENCES = 5
_BREAK = re.compile(
    rf"{ACTIVITY.pattern}|[,;\n+]|\b(?:and|or|plus|but|with|including|for|alongside)\b|"
    rf"{NEGATION.pattern}|\Z", re.I,
)
_BY = re.compile(r"(?<!inspired )\bby\s+", re.I)
_CUE = r"\b(?:like|similar to|based on|inspired by|side of)\s+"
_INTRO = re.compile(rf".*{_CUE}", re.I)
_FEATURE = re.compile(r"\s*[\[(](?:feat(?:uring)?|ft)\.?\s+[^\])]+[\])]\s*$", re.I)
_JOINED_TITLE = re.compile(
    rf"(?:^|{_CUE})(?P<title>[^,;\n\"]{{1,90}}?)\s+by\s+(?P<credit>[^,;\n\"]{{1,80}})", re.I
)
# A cue and an explicit credit bracket a title, even when it starts with "No".
_NEGATIVE_TITLE = re.compile(
    rf"({_CUE})(no|not|without)(?=\s+(?!(?:songs?|tracks?|music|anything|stuff)\s+by\b)"
    r"(?:[^\s,;]+[ \t]+){1,6}by\s+\S)", re.I
)


def _trim(text: str) -> tuple[int, int]:
    """Peel context only at the edges, retaining words inside a title."""
    start, end = 0, len(text)
    matches = list(CONTEXT.finditer(text))
    for match in matches:
        if fold(text[start:match.start()]):
            break
        start = match.end()
    for match in reversed(matches):
        if match.start() < start or fold(text[match.end():end]):
            break
        end = match.start()
    return start, end


def _candidate(phrase: str, masked: str) -> tuple[int, int, str, str, str, bool]:
    """Find the span to replace, including a possible artist credit."""
    by = _BY.search(masked)
    left = phrase[:by.start()] if by else phrase
    quote = QUOTED.search(left)
    if quote:
        lo, hi = quote.span()
    elif by:
        # An explicit credit protects mood words in titles such as "Late Night".
        intro = _INTRO.match(left)
        lo, hi = intro.end() if intro else 0, len(left)
    else:
        lo, hi = _trim(left)
    title = left[lo:hi].strip(" .!?\"'")
    credit = right = ""
    if by:
        right = phrase[by.end():]
        _, stop = _trim(right)
        credit = right[:stop].strip()
        hi = by.end() + stop
        if not credit:
            title = ""
    return lo, hi, title, credit, right, bool(quote)


def _resolve_pair(intent: Intent, catalog, excluded: set[str]) -> None:
    """A one-off duet credit can mask a request for two artists."""
    if (len(intent.seed_artists) != 1 or intent.reference_tracks or intent.length <= 1
            or QUOTED.search(intent.raw_prompt) or _BY.search(intent.raw_prompt)):
        return
    name = intent.seed_artists[0]
    parts = re.split(r"\s+(?:and|&)\s+", name, flags=re.I)
    if len(parts) != 2 or len(set(map(fold, parts))) != 2 or any(
        not fold(part) or fold(part) in excluded for part in parts
    ):
        return
    if not all(hasattr(catalog, method) for method in (
        "artist_top_tracks", "similar_artists", "artist_exists"
    )):
        return
    # Match retrieval's cache keys. Preserve bands with a catalog or a neighborhood.
    defaults = RecommenderConfig()
    try:
        if (len(catalog.artist_top_tracks(name, limit=defaults.tracks_per_artist)) > 1
                or catalog.similar_artists(name, limit=defaults.similar_per_seed)):
            return
        pair = []
        for part in parts:
            artist = catalog.artist_exists(part)
            if not artist or fold(artist) != fold(part):
                return
            pair.append(artist)
    except (httpx.HTTPError, RuntimeError, ValueError):
        return
    intent.seed_artists = pair


def _finder(catalog, taste: TasteProfile) -> Callable[[str], str | None]:
    """Recognize an artist the song facts don't have, from the listener's history or the catalog."""
    mine = {fold(name): name for name in taste.artist_weights}

    def find_artist(name: str) -> str | None:
        if known := mine.get(fold(name)):
            return known
        try:
            return catalog.artist_exists(name) if hasattr(catalog, "artist_exists") else None
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError):
            return None  # the rest of the request still counts

    return find_artist


def read(prompt: str, matcher: Matcher, catalog, taste: TasteProfile) -> Intent | None:
    """Understand a prompt locally. Names nobody has heard of get at most three catalog lookups."""
    intent = matcher.read(prompt, _finder(catalog, taste))
    heard = intent.seed_artists or intent.exclude_artists or intent.reference_tracks or intent.facets
    return intent if heard else None


def picked(prompt: str, artists: list[str], matcher: Matcher | None, catalog, taste: TasteProfile) -> Intent:
    """A mix that started from artists chosen in Search. Its prompt is only a label, until it's changed."""
    i = Intent(raw_prompt=prompt, discovery=1.0, seed_artists=list(artists))
    for text in split(prompt)[1] if matcher else ():
        i = change(i, text, lambda said: matcher.read(said, _finder(catalog, taste)))
    return i


def understand(prompt: str, matcher: Matcher | None, catalog, parser,
               taste: TasteProfile) -> tuple[Intent, list[Track]]:
    """What a prompt asks for, and any songs found on the way. Never asks Spotify: its requests are scarce."""
    if matcher and (intent := read(prompt, matcher, catalog, taste)):
        return intent, []

    def parse(text: str) -> tuple[Intent, list[Track]]:
        try:
            return spotify_seeds(parser, text, taste.artist_weights, None)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            if not isinstance(parser, LLMIntentParser):
                raise
            simple = HeuristicIntentParser(catalog.artist_exists)
            return spotify_seeds(simple, text, taste.artist_weights, None)

    intent, tracks = interpret(plain(prompt), catalog, parse)
    intent.raw_prompt = prompt
    scenes.enrich(intent)
    if not prompt_match.has_direction(intent):
        intent.reference_tracks = prompt_match.recover(intent, catalog)
    return intent, tracks


def interpret(
    prompt: str, catalog, parse: Callable[[str], tuple[Intent, list[Track]]]
) -> tuple[Intent, list[Track]]:
    """Parse once, using only exact catalog evidence for the additional song seeds."""
    cache = {}
    references = {}

    def resolve(title: str, credit: str, quoted: bool, full_credit: str) -> Track | None:
        # Do not search whole conversational sentences as if they were song titles.
        if not quoted and not credit and len(title.split()) > 5:
            return None
        key = fold(title)
        if not key or len(title) > 200 or not hasattr(catalog, "search"):
            return None
        if key not in cache:
            if len(cache) >= MAX_LOOKUPS:
                return None
            try:
                cache[key] = catalog.search(title, limit=12)
            except (httpx.HTTPError, RuntimeError, ValueError):
                cache[key] = ([], [])
        songs, artists = cache[key]
        if not credit and not quoted and any(fold(a["name"]) == key for a in artists):
            return None
        matches = {}
        credits = (fold(full_credit), fold(credit))
        for song in songs:
            artist = fold(song.artist)
            if not artist or (fold(song.name) != key and
                              not (credit and fold(_FEATURE.sub("", song.name)) == key)):
                continue
            if credit and artist not in credits:
                continue
            matches.setdefault(artist, song)
        if credit and credits[0] in matches:
            return matches[credits[0]]
        return next(iter(matches.values())) if len(matches) == 1 else None

    text = normalize_request(prompt)
    # Mask punctuation and conjunctions inside quotes while keeping offsets intact.
    masked = QUOTED.sub(lambda m: '"' + "Q" * (len(m[0]) - 1), text)
    masked = _NEGATIVE_TITLE.sub(lambda m: m[1] + "Q" * len(m[2]), masked)
    # Plus signs and conjunctions may be part of an unquoted title. Only
    # protect the span after verifying both title and artist; otherwise keep
    # the normal list splitting and share its bounded search cache.
    for match in _JOINED_TITLE.finditer(masked):
        left, right = match.span("title")
        if intro := _INTRO.match(masked[left:right]):
            left += intro.end()
        title = text[left:right].strip()
        if (not re.search(r"\+|\b(?:and|or|with|for)\b", title, re.I)
                or _BY.search(title) or NEGATION.search(masked[:right]) or len(title.split()) > 8):
            continue
        end = _BREAK.search(masked, match.start("credit")).start()
        credit = text[match.start("credit"):end].strip()
        _, stop = _trim(credit)
        if credit and resolve(title, credit[:stop].strip(), False, credit):
            masked = masked[:left] + "Q" * (right - left) + masked[right:]
    masked = re.sub(r"\b(?:drum and bass|rock and roll)\b",
                    lambda m: m[0].lower().replace(" and ", " ___ "), masked, flags=re.I)
    cleaned = []
    start = 0
    negative = False
    for separator in _BREAK.finditer(masked):
        end = separator.start()
        phrase = text[start:end]
        if not negative and phrase.strip() and len(references) < _MAX_REFERENCES:
            lo, hi, title, credit, full_credit, quoted = _candidate(phrase, masked[start:end])
            if song := resolve(title, credit, quoted, full_credit):
                if credit and fold(song.artist) == fold(full_credit):
                    hi = len(phrase)
                references.setdefault(song.feedback_key, song)
                # Keep a confirmed credit literal even when it resembles a setting.
                phrase = f'{phrase[:lo]} , "{song.artist}" , {phrase[hi:]}'
        delimiter = separator[0].lower()
        if delimiter in (",", ";", "\n", "but"):
            negative = False
        elif NEGATION.fullmatch(delimiter):
            negative = True
        cleaned.extend((phrase, text[separator.start():separator.end()]))
        start = separator.end()

    intent, extras = parse("".join(cleaned))
    intent.raw_prompt = prompt
    excluded = {fold(name) for name in intent.exclude_artists}
    intent.reference_tracks = [t for t in references.values() if fold(t.artist) not in excluded]
    seeds = [*intent.seed_artists, *(t.artist for t in intent.reference_tracks)]
    unique = {}
    for name in seeds:
        if fold(name) not in excluded:
            unique.setdefault(name.casefold(), name)
    intent.seed_artists = list(unique.values())
    _resolve_pair(intent, catalog, excluded)
    return intent, [t for t in extras if fold(t.artist) not in excluded]
