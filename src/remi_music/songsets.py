"""Songs people ask for by where they know them from: films, games, producers, instruments, famous lists.

`resources/collections.tsv` holds them as plain text, so a wrong song is a one-line fix: a line
`@names<TAB>kind`, then one `title<TAB>artist` per line with the most fitting songs first.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

from .names import Mention, Names
from .wording import SKIP, Table, explained, split, styles

ORIGINS = frozenset({"film", "show", "game"})  # their songs come first, similar ones fill the rest
_WORK = (r"(?:movies?|films?|trilogy|franchise|saga|(?:tv\s+)?(?:shows?|series)|sitcom|musical|(?:video\s+)?games?|anime|"
         r"k-?dramas?|cartoon)")
_HEARD = r"(?:soundtracks?|scores?|ost|theme(?:\s+songs?|\s+music)?|themes|needle\s?drops?|songs?|music|tracks?|tunes?|hits|playlist|radio|mixtape)"
_FROM = re.compile(rf"\b(?:{_HEARD}|nothing|anything|something|everything|stuff|ones?|any|all)\s+(?:(?:played|heard|used|featured|sung|that|which|are|is|were|was|plays?)\s+){{0,3}}(?:from|in|of|on|to|for)\s+"
                   rf"(?:the\s+)?(?:{_WORK}\s+)?[\"“'‘]?$", re.I)
_WORK_BEFORE = re.compile(rf"(?:\bthe\s+)?\b{_WORK}\s+[\"“'‘]?$", re.I)
_HEARD_AFTER = re.compile(rf"[\"”'’]?(?:['’]?s)?\s+(?:{_WORK}\s+)?{_HEARD}\b", re.I)
_WORK_AFTER = re.compile(rf"[\"”'’]?\s+(?:{_WORK}|soundtracks?|scores?|ost)\b", re.I)
_VIBE = re.compile(r"[\"”'’]?[\s-]*(?:vibes?|aesthetic|energy|core|type|style|inspired|coded|feel)\b", re.I)
_LIKE = re.compile(r"\b(?:like|similar to|reminds? (?:me|us) of|in the style of|inspired by)\s+(?:(?:i'?m|we'?re|you'?re|being|living)\s+in\s+)?"
                   rf"(?:(?:an?|the)\s+)?(?:(?:scene|{_HEARD})\s+(?:from|in|out of|of)\s+)?(?:the\s+)?(?:{_WORK}\s+)?[\"“'‘]?$", re.I)
_MADE = re.compile(r"\b(?:produced|written|co-?written|penned|made|composed|crafted|mixed|productions?|beats?)\s+(?:(?:and|or)\s+\w+\s+)?by\s+$", re.I)
_PRODUCED = re.compile(r"(?:['’]s)?[\s-]+(?:productions?|produced|(?:type\s+)?beats?|co-?writes|penned|written)\b", re.I)
_WITH = re.compile(r"\b(?:with|featuring|has|have|having|full of|lots of|plenty of|heavy on|driven by|that use|using)\s+(?:[\w-]+\s+){0,2}$", re.I)
_LISTED = re.compile(r"\s+(?:songs?|music|tracks?|playlist|mix|hits|classics|anthems)\b|\s*$", re.I)
_TOKEN = re.compile(r"[\w&+$]+(?:['’]\w+)*")
_TITLED = re.compile(r"\b(?:with|has|have|having|containing|includ\w+)\s+(?:the\s+)?(?:words?\s+|names?\s+)?[\"“'‘]?([\w' ]{2,30}?)[\"”'’]?\s+in\s+(?:the|their|its)\s+(?:title|name)s?\b", re.I)


@dataclass(frozen=True)
class SongSet:
    name: str
    kind: str  # film, show, game, event, producer, sound or list
    songs: tuple[tuple[str, str], ...]  # title and artist


@lru_cache(maxsize=1)
def song_sets() -> list[tuple[list[str], SongSet]]:
    """Every collection with its names."""
    out: list[tuple[list[str], SongSet]] = []
    names, kind, songs = [], "", []
    source = files("remi_music") / "resources" / "collections.tsv"
    lines = source.read_text(encoding="utf-8").splitlines() if source.is_file() else []
    for line in [*lines, "@"]:
        first, _, second = line.partition("\t")
        if line.startswith("@"):
            if songs:
                out.append((names, SongSet(names[0], kind, tuple(songs))))
            names, kind, songs = first[1:].split("|"), second, []
        elif second:
            songs.append((first, second))
    return out


@lru_cache(maxsize=1)
def _table() -> Table[tuple[SongSet, str]]:
    """Collections by name, each with the small word a one-word name needs: "The Office" isn't "office"."""
    rows = []
    for names, found in reversed(song_sets()):  # the first collection with a name keeps it
        for name in names:
            words = _words(name)
            alone = len(words) == 2 and words[0] in SKIP
            rows.append((" ".join(words), (found, words[0] if alone else "")))
    return Table(rows)


@lru_cache(maxsize=1)
def by_name() -> dict[str, SongSet]:
    return {found.name: found for _, found in reversed(song_sets())}


def _words(text: str) -> list[str]:
    return [w for m in _TOKEN.finditer(text.lower()) for w in split(m[0].replace("’", "'"))]


def kind(name: str) -> str:
    return by_name()[name].kind


def scan(prompt: str, names: Names) -> list[Mention]:
    """The collections a request names, each with the words around it that say so ("the ... soundtrack")."""
    tokens = [(m.start(), m.end(), *_words(m[0])) for m in _TOKEN.finditer(prompt)]
    words = [word for *_, word in tokens]
    found, i = [], 0
    while i < len(tokens):
        hit = _table().at(words, i) if words[i] not in SKIP else None
        if hit:
            n, (songs, article) = hit
            spelled = n > 1 or songs.kind == "sound" or f"{article} {words[i]}".strip() in _table().names
            if article and article != (words[i - 1:i] or [""])[0]:
                spelled = False
            if spelled and (mention := _named(prompt, tokens[i][0], tokens[i + n - 1][1], songs, names)):
                found.append(mention)
                i += n - 1
        i += 1
    return found


def _named(prompt: str, lo: int, hi: int, hit: SongSet, names: Names) -> Mention | None:
    """Whether the words around a name mean the collection. Many film titles are also ordinary words."""
    before, raw, after = prompt[:lo], prompt[lo:hi], prompt[hi:]
    artist, like = names.find(raw) is not None, bool(_LIKE.search(before))
    if hit.kind in ORIGINS:
        work = _WORK_BEFORE.search(before)
        told = _WORK_AFTER.match(after)
        if not (work or told) and raw == raw.lower() and explained(raw):
            return None  # "music for the office"
        told = told or not artist and _HEARD_AFTER.match(after)
        if not (work or told or not artist and _FROM.search(before)):
            vibe = _VIBE.match(after)
            proper = raw[:1].isupper() and not prompt.istitle() and not prompt.isupper()
            known = artist or names.song(raw) is not None
            if known or not (vibe or like) or not (proper or len(raw.split()) > 1):
                return None
            like, told = True, vibe
        lo, hi = work.start() if work else lo, hi + told.end() if told else hi
    elif hit.kind == "producer":
        made, told = _MADE.search(before), _PRODUCED.match(after)
        if artist and not (made or told):
            return None
        lo, hi = made.start() if made else lo, hi + told.end() if told else hi
    elif hit.kind == "sound":
        if raw in styles() and not _WITH.search(before):
            return None
    elif len(raw.split()) == 1 and not _LISTED.match(after):
        return None
    return Mention(lo, hi, "", like=like and hit.kind in ORIGINS, collection=hit.name)


def titled(prompt: str) -> tuple[list[str], str]:
    """"Songs with moon in the title": the words asked for, and the request without them."""
    words = [m[1].strip().lower() for m in _TITLED.finditer(prompt) if not re.match(r"an?\s", m[1], re.I)]
    return words, _TITLED.sub(" ", prompt) if words else prompt
