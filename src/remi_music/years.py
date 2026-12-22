"""Read when the songs should be from: "90s", "nothing older than 2015", "the last five years"."""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date

from . import vocab
from .wording import blank

Span = tuple[int, int]
MUSIC = (r"(?:music|songs?|tracks?|beats?|tunes?|bangers?|playlists?|mix(?:es)?|sets?|bands?|classics|hits|anthems?|"
         r"ballads?|jams?)")
_YEAR = r"(?:1[6-9]\d\d|20\d\d)"
_WORDS = {"fifties": 1950, "sixties": 1960, "seventies": 1970, "eighties": 1980, "nineties": 1990, "noughties": 2000,
          "aughts": 2000, "two thousands": 2000, "twenty tens": 2010}
_DECADE = rf"(?:'?(?:(?:1[6-9]|20)?\d0)'?s|{'|'.join(_WORDS)})"
_WHEN = rf"(?:the\s+)?(?:(?P<year>{_YEAR})(?![\d'’]*s\b)|(?P<decade>{_DECADE}))\b"
_NOW = r"(?:now|today|present|the present|this (?:day|year)|date)"
_NO = (r"(?P<no>\b(?:no|not|nothing|none|never|without|avoid|skip|isn't|aren't|don't (?:want|play|include|use))\s+"
       rf"(?:(?:any|anything|{MUSIC}|stuff|that's|that|are|is|were|was|made|released|from)\s+)*)?")
_COMPARED = re.compile(
    rf"{_NO}\b(?P<way>(?:older|earlier|newer|later|more recent) than|before|prior to|pre|after|past|since|post|"
    rf"up to|until|till?)[\s-]*{_WHEN}", re.I)
_ONWARD = re.compile(
    rf"{_NO}(?:\b(?:from|since)\s+)?{_WHEN}\s*(?:(?:-|–|to|till?|until|through|up to)\s*{_NOW}\b|"
    r"(?:and|or)\s+(?:later|newer|up|after|beyond|onwards?)\b|onwards?\b|on\b(?!\s+(?:the|a|my|repeat|vinyl|spotify)\b)|\+)", re.I)
_SPAN = re.compile(rf"\b(?:from|between)?\s*({_YEAR})\s*(?:-|–|to|and|through|until|till?)\s*({_YEAR})\b", re.I)
_NUMBER = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "ten": 10, "fifteen": 15,
           "twenty": 20, "few": 4, "couple": 2, "couple of": 2}
_LAST = re.compile(rf"{_NO}(?:\b(?:from|in|within|of)\s+)?(?:the\s+)?\b(?:last|past)\s+(?:(?P<n>\d+|{'|'.join(_NUMBER)})\s+"
                   r"(?P<unit>years|decades)|(?P<one>decade|year))\b", re.I)
_AGE = re.compile(r"\b(?:in|from|of|during|through|since)\s+(?:my|his|her|their|your|our)\s+(?:early |mid |late )?"
                  r"(?:\d0'?s|twenties|thirties|forties|fifties|sixties|seventies)\b", re.I)

_PART = r"(?:(?P<part>early|mid|late)[\s-]+)?"
_DECADES = re.compile(rf"(?<![\w'])(?:from\s+)?{_PART}(?:the\s+)?(?:(?P<late>early|mid|late)[\s-]+)?(?P<decade>{_DECADE})\b"
                      r"(?P<style>[\s-]+(?:inspired|sounding|style|influenced|sound|vibes?|feel|flavou?r)\b)?", re.I)
_GENERATION = re.compile(r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)[\s-]gen(?:eration)?\b", re.I)
_GENERATIONS = ((1996, 2004), (2004, 2012), (2012, 2018), (2018, 2023), (2023, 2099))
_ORDINALS = "first 1st second 2nd third 3rd fourth 4th fifth 5th".split()
_ONE = re.compile(rf"\b(?:(?:released |came out )?(?:from|of|in|circa|around)\s+)?({_YEAR})\b(?!['’]?s\b)", re.I)
_SHORT = re.compile(r"(?<![\w'’])['’](\d\d)\b(?!['’]?s\b|['’])")
_NEW = re.compile(r"\b(?:brand new|newest|new releases?|newly released|latest|just (?:came out|released)|this year'?s?|"
                  r"recent(?:ly released)?|current hits?)\b", re.I)
_NEW_STYLE = re.compile(r"\bnew\b(?! (?:wave|age|york|orleans|jack|metal|years?|school|to me|music))", re.I)
_MODERN = re.compile(r"\b(?:modern|contemporary|present day|today'?s|new school|newer)\b"
                     r"(?! (?:country|jazz|classical|christian|worship|composers?))", re.I)
_OLD = re.compile(rf"\bold[\s-]?school\b|\bold(?:er)?\s+(?:(?!men|man|people|friends?|town|flames?|money|soul)[\w&-]+\s+)"
                  rf"{{0,2}}?{MUSIC}\b", re.I)
_OLDIES = re.compile(r"\b(?:oldies|golden oldies)\b", re.I)
_Y2K = re.compile(r"\b(?:y2k|turn of the (?:millennium|century))\b", re.I)
_THROWBACK = re.compile(r"\bthrowbacks?\b", re.I)


def ever() -> Span:
    return 1900, date.today().year + 1


def _decade(said: str) -> int:
    """The first year of "80s", "'80s", "1980s" or "eighties"."""
    if start := _WORDS.get(said.lower()):
        return start
    n = int(re.sub(r"\D", "", said))
    return n if n > 100 else 2000 + n if n <= 20 else 1900 + n


def _when(m: re.Match) -> Span:
    if m["year"]:
        return int(m["year"]), int(m["year"])
    return _decade(m["decade"]), _decade(m["decade"]) + 9


def limits(text: str) -> tuple[int, int, str]:
    """The first and last year allowed, and the text without the words that say so."""
    first, last = ever()
    now = date.today().year

    def between(m: re.Match) -> str:
        nonlocal first, last
        first, last = sorted((int(m[1]), int(m[2])))
        return blank(m)

    def compared(m: re.Match) -> str:
        nonlocal first, last
        start, end = _when(m)
        way = m["way"].lower()
        if way in ("up to", "until", "till", "til"):
            after, bound = bool(m["no"]), end + 1 if m["no"] else end
        elif way == "since":
            after, bound = not m["no"], start - 1 if m["no"] else start
        elif way.startswith(("older", "earlier", "before", "pr")):
            after, bound = bool(m["no"]), start if m["no"] else start - 1
        else:
            after, bound = not m["no"], end if m["no"] else end + 1
        first, last = (max(first, bound), last) if after else (first, min(last, bound))
        return blank(m)

    def onward(m: re.Match) -> str:
        nonlocal first, last
        start = _when(m)[0]
        first, last = (first, min(last, start - 1)) if m["no"] else (max(first, start), last)
        return blank(m)

    def recent(m: re.Match) -> str:
        nonlocal first, last
        n = 1 if m["one"] else _NUMBER.get(m["n"].lower()) or int(m["n"])
        start = now - n * (10 if (m["unit"] or m["one"]).lower().startswith("decade") else 1)
        first, last = (first, min(last, start - 1)) if m["no"] else (max(first, start), last)
        return blank(m)

    text = _SHORT.sub(lambda m: f"{19 if int(m[1]) > now % 100 else 20}{m[1]}", text)  # '99
    for pattern, use in ((_AGE, blank), (_ONWARD, onward), (_SPAN, between), (_COMPARED, compared), (_LAST, recent)):
        text = pattern.sub(use, text)
    return first, last, text


def named(text: str) -> tuple[list[Span], list[Span], str]:
    """Years the text names, decades it only names as a sound ("an 80s feel"), and the text without them."""
    spans: list[Span] = []
    sounds: list[Span] = []

    def generation(m: re.Match) -> str:
        spans.append(_GENERATIONS[_ORDINALS.index(m[1].lower()) // 2])
        return blank(m)

    def decade(m: re.Match) -> str:
        start = _decade(m["decade"])
        if start < 1900:  # "1800s" is a century, and songs are dated by their recording
            return blank(m)
        first, last = {"early": (0, 4), "mid": (3, 7), "late": (6, 9)}.get((m["part"] or m["late"] or "").lower(), (0, 9))
        (sounds if m["style"] else spans).append((start + first, start + last))
        return blank(m)

    def year(m: re.Match) -> str:
        spans.append((int(m[1]), int(m[1])))
        return blank(m)

    for pattern, use in ((_GENERATION, generation), (_DECADES, decade), (_ONE, year)):
        text = pattern.sub(use, text)
    return spans, sounds, text


def period(text: str, genres: Iterable[str], feel: bool = False) -> tuple[Span | None, str]:
    """The years a stretch of text names or implies, and the text without the words that say so.

    "An 80s feel" only counts when asked to: "modern songs with an 80s feel" are modern.
    """
    now = date.today().year
    spans, sounds, text = named(text)
    if spans:
        return (min(a for a, _ in spans), max(b for _, b in spans)), text
    roots = set(genres) | {a for g in genres for a in vocab.ancestors(g)}
    if roots and _NEW_STYLE.search(text):
        return (now - 7, now + 1), _NEW_STYLE.sub(blank, text)
    old = None if "country" in roots else 2010 if roots & {"latin", "k-pop"} else 2003 if "rnb" in roots else 1999
    for pattern, span in ((_NEW, (now - 2, now + 1)), (_MODERN, (now - 11, now + 1)), (_OLDIES, (1900, 1972)),
                          (_OLD, old and (1900, old)), (_Y2K, (1997, 2005)), (_THROWBACK, (1995, 2013))):
        if span and pattern.search(text):
            return span, pattern.sub(blank, text)
    return (sounds[0] if sounds and feel else None), text
