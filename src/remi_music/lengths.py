"""Read how long a mix and its songs should be, how it should build or wind down, and its tempo."""

from __future__ import annotations

import re

from .models import Facets
from .wording import blank
from .years import MUSIC

_NUMBERS = {"half an": .5, "half": .5, "an": 1, "a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty five": 45, "sixty": 60, "ninety": 90,
            "a couple of": 2, "couple of": 2, "a couple": 2, "a few": 3}
_N = rf"(?:\d+(?:\.\d+)?|{'|'.join(sorted(_NUMBERS, key=len, reverse=True))})"
_COUNTS = {"a dozen": 12, "two dozen": 24, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "a hundred": 100}
_NOT_COUNTED = (r"(?:minutes?|mins?|hours?|hrs?|bpm|years?|yrs?|am|pm|a\.m|p\.m|percent|degrees?|miles?|km|k|reps?|people|guests|days?|weeks?|months?|"
                r"or|to|and|from|for|by|with|gen|step|piece|star|string)")
_COUNT = re.compile(rf"(?<![\w'’.:#$-])(?<!\btop )(?P<n>\d{{1,3}}|{'|'.join(_COUNTS)})\b(?![%°.:])[\s-]+(?:(?!{_NOT_COUNTED}\b)[\w&'’-]+\s+){{0,3}}?"
                    r"(?:songs?|tracks?|tunes?|bangers|hits|anthems|classics|ballads)\b|\b(?:top|(?:playlist|mix|list) of) (?P<top>(?!40\b)\d{1,3})\b(?!\s+(?:minute|hour|year))", re.I)
_EACH = re.compile(
    rf"(?P<no>\b(?:no|not|nothing|never|without|skip|avoid|isn't|aren't)\s+(?:(?:{MUSIC}|anything|any|that's|that|are|is)\s+)*)?"
    r"\b(?P<way>under|less than|shorter than|below|up to|at most|over|more than|longer than|above|at least|around|about|roughly)\s+"
    rf"(?P<n>{_N})[\s-]*(?P<unit>minutes?|mins?|hours?|hrs?)\b(?P<each>\s+(?:long\s+)?(?:each|songs?|tracks?)\b)?", re.I)
_LONG_SONGS = re.compile(rf"\b(?P<n>{_N})[\s-]*(?:minutes?|mins?)(?:[\s-]+(?:long|plus))?\s+(?:\w+\s+)?(?:songs|tracks|jams|epics|pieces|cuts)\b", re.I)
_TIME = re.compile(rf"\b(?:(?P<h>{_N})[\s-]*(?:hours?|hrs?|h)\b(?P<half>\s+and\s+a\s+half)?(?:\s*(?:and\s+|,\s*)?(?P<m>\d+)\s*(?:minutes?|mins?|m)\b)?|"
                   rf"(?P<only>{_N})[\s-]*(?:minutes?|mins?)\b)", re.I)
_LONGEST_SONG = 12  # minutes. Anything longer is the length of the mix

_LOW = r"(?:slow|soft|quiet|calm|mellow|chill|easy|low|gentle|sad|sleepy|relax|acoustic|ballads?|peaceful)\w*"
_HIGH = r"(?:hype|fast|loud|high(?!\s+school)|upbeat|energetic|strong|big|bangers?|party|intense|heavy|hard|pumped|wild)\w*"
_WITH = r"(?:(?:off|out|up|with|on|it|the|things|a|some|really|nice|and|more|songs?|music)\s+)*"
_STARTS = re.compile(rf"\b(?:start|begin|open|kick)(?:s|ing|ning)?\s+{_WITH}(?:(?P<low>{_LOW})|(?P<high>{_HIGH}))\b(?:\s+{MUSIC}\b)?", re.I)
_ENDS = re.compile(rf"\b(?:end|finish|clos)(?:e|es|s|ing)?\s+{_WITH}(?:(?P<low>{_LOW})|(?P<high>{_HIGH}))\b(?:\s+{MUSIC}\b)?", re.I)
_RISES = re.compile(r"\bbuild(?:s|ing)?\s+(?:up|to|into)\b|\band builds?\b|\bramp(?:s|ing)?\s+up\b|\bgets?\s+(?:faster|louder|bigger|harder|more (?:intense|hype|upbeat|energetic))\b|"
                    r"\bslow build\b|\bcrescendo\w*\b|\bgradually (?:faster|louder|more)\b", re.I)
_FALLS = re.compile(r"\b(?:then|and|slowly|gradually|before)\s+(?:(?:slowly|gradually|we|it|to)\s+)*(?:wind|calm|slow|cool|mellow)\w*\s+(?:it\s+|things\s+)?(?:down|out)\b|"
                    r"\bgets?\s+(?:slower|calmer|softer|quieter|sleepier|mellower)\b", re.I)
_TEMPO = re.compile(r"\b(?:(?P<cmp>under|below|less than|over|above|at least|around|about|at)\s+)?(?P<n>\d{2,3})\s*(?:(?:-|to)\s*(?P<m>\d{2,3})\s*)?bpm\b"
                    r"(?:\s+(?:or|and)\s+(?P<more>faster|slower|above|below|up))?", re.I)


def songs_asked(text: str) -> int | None:
    """How many songs "20 songs", "50 party songs" or "a dozen tracks" asks for."""
    if m := _COUNT.search(text):
        said = (m["n"] or m["top"]).lower()
        return max(5, min(_COUNTS.get(said) or int(said), 100))
    return None


def measure(f: Facets, text: str) -> str:
    """Note song length, playing time, shape and tempo. Returns the text without them."""
    for pattern, note in ((_EACH, _each), (_LONG_SONGS, _long_songs), (_TIME, _time), (_TEMPO, _tempo)):
        if (m := pattern.search(text)) and note(f, m):
            text = text[:m.start()] + blank(m) + text[m.end():]
    return _arc(f, text)


def _number(said: str) -> float:
    return _NUMBERS.get(said.lower()) or float(said)


def _each(f: Facets, m: re.Match) -> bool:
    n = _number(m["n"]) * (60 if m["unit"][0].lower() == "h" else 1)
    if n > _LONGEST_SONG:  # "at least 45 minutes long" is about the mix
        return _play(f, n)
    limit = int(60 * n)
    if m["way"].lower() in ("around", "about", "roughly"):
        f.seconds = (max(0, limit - 60), limit + 60)
    else:
        over = m["way"].lower() in ("over", "more than", "longer than", "above", "at least")
        f.seconds = (limit, 3600) if over != bool(m["no"]) else (0, limit)
    return True


def _long_songs(f: Facets, m: re.Match) -> bool:
    n = _number(m["n"])
    if n <= 20:
        f.seconds = (int(60 * n) - 75, int(60 * n) + 90)
    return n <= 20


def _time(f: Facets, m: re.Match) -> bool:
    if m["only"]:
        return _play(f, _number(m["only"]))
    return _play(f, 60 * (_number(m["h"]) + (.5 if m["half"] else 0)) + int(m["m"] or 0))


def _play(f: Facets, minutes: float) -> bool:
    if 10 <= minutes <= 600:
        f.minutes = int(minutes)
    return True


def _arc(f: Facets, text: str) -> str:
    """"Start slow and build" or "start hyped, end mellow": how the energy moves over the mix."""
    start, end = _STARTS.search(text), _ENDS.search(text)
    rises, falls = bool(_RISES.search(text) or end and end["high"]), bool(_FALLS.search(text) or end and end["low"])
    if start and start["low"] or rises and not (start or falls):
        f.arc = "build"
    elif start or falls:
        f.arc = "fade"
    if f.arc:
        for pattern in (_STARTS, _ENDS, _RISES, _FALLS):
            text = pattern.sub(blank, text)
        text = re.sub(r"\buntil\b[^,.;:!?\n]*", blank, text, flags=re.I)  # "until we're all sleepy" is the end, not the mix
    return text


def _tempo(f: Facets, m: re.Match) -> bool:
    """Tempo isn't in the song facts. Fast songs are usually loud ones and slow songs quiet ones."""
    bpm, way, more = int(m["n"]), (m["cmp"] or "").lower(), (m["more"] or "").lower()
    if way in ("under", "below", "less than") or more in ("slower", "below"):
        f.energy = (1, 4.5) if bpm <= 100 else (1, 7)
    elif way in ("over", "above", "at least") or more in ("faster", "above", "up"):
        f.energy = (6.5, 9) if bpm >= 110 else (4, 9)
    else:
        f.energy = (1, 4.5) if bpm < 85 else (3, 6) if bpm < 105 else (5.5, 8) if bpm < 130 else (7, 9)
    return True
