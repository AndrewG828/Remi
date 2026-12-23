"""Put the everyday words of a request in another language into English: "sin reggaetón", "80er", "ohne Gesang".

Names are taken out first, and a request counts as Spanish only with two Spanish words, and no fewer than English
ones. So "sin", "para" and "die" stay what they are in English.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import NamedTuple

from .wording import SKIP, STOP, explained, rows

_ENGLISH = frozenset("the and for with my some songs song music please want need give play something of to is are i we like "
                     "from that this but not without make it on at when".split())
_WORD = re.compile(r"[^\W\d_]+")
_DIGIT = re.compile(r"\d")
_LETTERS = ("ko", "ja")
_PARTICLES = re.compile(r"[のをがはにでともへや、。]")

_TENS = {"cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90, "cinquenta": 50, "sessenta": 60, "oitenta": 80,
         "cinquante": 50, "soixante": 60, "quatre-vingt": 80, "quatre-vingts": 80, "settanta": 70, "ottanta": 80, "novanta": 90}
_TEN = rf"((?:19|20)?\d0|{'|'.join(sorted(_TENS, key=len, reverse=True))})"
_DECADES = re.compile(
    rf"\b(?:(?:de |degli |des |dos )?(?:los |las )?(?:años|anos|années|annees|anni)(?: los)?|(?:de )?los) {_TEN}"
    rf"(?:\s*(?:,|/|\b(?:y|e|et|o|ou)\b)\s*(?:los )?{_TEN})?\b(?! ?(?:años|anos|ans|anni|minut|canc|songs))|"
    r"\b((?:19|20)?\d0)er[ns]?\b(?: jahren?)?|((?:19|20)?\d0)\s*(?:년대|年代)", re.I)
_ONES = {w: n for n, words in enumerate(("una uma une eine un'ora un un'", "dos dois duas deux zwei due 두 二", "tres três trois drei tre 세 三",
                                         "cuatro quatro quatre vier quattro 네 四", "cinco cinq fünf cinque 다섯 五", "seis six sechs sei 여섯 六"), 1)
         for w in words.split()}
_HOURS = re.compile(rf"(?<![a-zà-ÿ])(\d+|{'|'.join(sorted(_ONES, key=len, reverse=True))})\s*"
                    r"(horas?|heures?|stunden?|ore|ora|시간|時間|minutos?|minutes?|minuten|minuti|분|分)(?![a-z])", re.I)


class Language(NamedTuple):
    """The words or letters that hint at a language, and what its words are in English.

    `telling` has the hints, and the words of the table that English doesn't have.
    """

    hints: frozenset[str] | re.Pattern
    words: re.Pattern
    english: dict[str, str]
    telling: frozenset[str] = frozenset()


def _plain(text: str) -> str:
    """Lower case, and without accents: "música" is often typed "musica"."""
    text = text.lower()
    return text if text.isascii() else "".join(c for c in unicodedata.normalize("NFD", text) if not "\u0300" <= c <= "\u036f")


@lru_cache(maxsize=1)
def _languages() -> dict[str, Language]:
    listed: dict[str, tuple[str, dict[str, str]]] = {}
    for words, english in rows("translations.tsv"):
        if words.startswith("@"):
            code, table = words[1:], {}
            listed[code] = english, table
        else:
            table |= dict.fromkeys(words.split("|"), english)
            if code not in _LETTERS:
                table |= {_plain(word): english for word in words.split("|") if _plain(word) not in table}
    out = {}
    for code, (hints, table) in listed.items():
        ordered = "|".join(re.escape(w) for w in sorted(table, key=len, reverse=True))
        if code in _LETTERS:
            out[code] = Language(re.compile(f"[{hints}]".encode().decode("unicode_escape")), re.compile(ordered), table)
        else:
            words = re.compile(rf"(?<![\w'’])(?:{ordered})(?:(?<=')|(?![\w'’]))", re.I)
            said = {w for phrase in table for w in _WORD.findall(phrase) if w not in STOP and w not in SKIP}
            hinted = frozenset(map(_plain, hints.split("|")))
            out[code] = Language(hinted, words, table, hinted | {w for w in said if not explained(w)} - {"no"})
    return out


@lru_cache(maxsize=1)
def _foreign() -> frozenset[str]:
    return frozenset(w for known in _languages().values() for w in known.telling)


def foreign(word: str) -> bool:
    """Whether a word is listed for one of the languages: "laufen" is no misspelled name."""
    return word in _foreign()


def language(text: str) -> str | None:
    """The language that a request is written in, if that isn't English and its words are listed."""
    if not text.isascii() and (code := next((c for c in _LETTERS if _languages()[c].hints.search(text)), None)):
        return code
    said = set(_WORD.findall(_plain(text)))
    english = len(said & _ENGLISH)
    count = {code: len(said & (known.hints if english else known.telling))
             for code, known in _languages().items() if code not in _LETTERS}
    most = max(count.values())
    if most < 2 or most < english:
        return None
    return max((code for code in count if count[code] == most), key=lambda x: len(_languages()[x].words.findall(text)))


def filler(word: str, code: str | None) -> bool:
    """Whether a word that nothing else explained is only the glue of that language: "para", "avec", "und"."""
    return code is not None and code not in _LETTERS and _plain(word) in _languages()[code].hints


def translate(text: str, code: str | None) -> str:
    """The years, hours and everyday words of a request in this language put into English."""
    if code is None:
        return _DECADES.sub(_decades, text) if _DIGIT.search(text) else text
    known = _languages()[code]
    text = _HOURS.sub(_length, _DECADES.sub(_decades, text))
    space = " " if code in _LETTERS else ""
    text = known.words.sub(lambda m: f"{space}{known.english[m[0].lower()]}{space}", text)
    return _PARTICLES.sub(" ", text) if code == "ja" else text


def _decades(m: re.Match) -> str:
    return " and ".join(f"{_TENS.get(said.lower(), said)}s" for said in m.groups() if said)


def _length(m: re.Match) -> str:
    unit = "minutes" if m[2].lower().startswith(("min", "분", "分")) else "hours"
    return f" {_ONES.get(m[1].lower(), m[1])} {unit} "
