"""Resolve typed song references without treating title words as playlist instructions."""

import re
from collections.abc import Callable

import httpx

from ..intent import FILLER, LENGTH, MAX_LOOKUPS, NEGATION, TAG_PATTERN, normalize_request
from ..models import Intent, Track
from .search import fold

_MAX_REFERENCES = 5
_QUOTED = re.compile(r'''"[^"]+"|(?<!\w)'(?:[^']|'(?=\w))+'(?!\w)''')
_BREAK = re.compile(
    rf"[,;\n+]|\b(?:and|or|plus|but|with|including|for|alongside)\b|{NEGATION.pattern}|\Z", re.I
)
_CONTEXT = re.compile(rf"{LENGTH.pattern}|{FILLER.pattern}|{TAG_PATTERN.pattern}", re.I)
_BY = re.compile(r"(?<!inspired )\bby\s+", re.I)
_CUE = r"\b(?:like|similar to|based on|inspired by|side of)\s+"
_INTRO = re.compile(rf".*{_CUE}", re.I)
# A cue and an explicit credit bracket a title, even when it starts with "No".
_NEGATIVE_TITLE = re.compile(
    rf"({_CUE})(no|not|without)(?=\s+(?!(?:songs?|tracks?|music|anything|stuff)\s+by\b)"
    r"(?:[^\s,;]+[ \t]+){1,6}by\s+\S)", re.I
)


def _trim(text: str) -> tuple[int, int]:
    """Peel context only at the edges, retaining words inside a title."""
    start, end = 0, len(text)
    matches = list(_CONTEXT.finditer(text))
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
    quote = _QUOTED.search(left)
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
            if fold(song.name) != key or not artist:
                continue
            if credit and artist not in credits:
                continue
            matches.setdefault(artist, song)
        if credit and credits[0] in matches:
            return matches[credits[0]]
        return next(iter(matches.values())) if len(matches) == 1 else None

    text = normalize_request(prompt)
    # Mask punctuation and conjunctions inside quotes while keeping offsets intact.
    masked = _QUOTED.sub(lambda m: "Q" * len(m[0]), text)
    masked = _NEGATIVE_TITLE.sub(lambda m: m[1] + "Q" * len(m[2]), masked)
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
                phrase = f"{phrase[:lo]} , {song.artist} , {phrase[hi:]}"
        delimiter = separator[0].lower()
        if delimiter in (",", ";", "\n", "but"):
            negative = False
        elif NEGATION.fullmatch(delimiter):
            negative = True
        cleaned.extend((phrase, separator[0]))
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
    return intent, [t for t in extras if fold(t.artist) not in excluded]
