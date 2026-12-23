"""Read words as people type them: "w/ my bf", "chrismas", "saaaad" and "cleanin"."""

from __future__ import annotations

import re
from functools import lru_cache

from .wording import SKIP, STOP, phrases, roots, split, styles, topic_names

_SHORTHAND = [(re.compile(pattern, re.I), full) for pattern, full in (
    (r"(?<![\w'])w/(?:o|out)\b", "without"),
    (r"(?<![\w'])w/\s*", "with "),
    (r"(?<![\w'.])w(?= (?:my|the|her|him|them|a|friends|family|mom|dad)\b)", "with"),
    (r"\bb4\b", "before"),
    (r"(?:(?<=\bsongs )|(?<=\bmusic )|(?<=\bplaylist ))4\b(?! ?(?:min|h(?:ou)?r|year))|\b4(?= (?:my|the|me|us|our|when|a \w+)\b)", "for"),
    (r"\bwknd\b", "weekend"), (r"\bv[ -]?day\b", "valentines day"), (r"\bhw\b", "homework"),
    (r"\bbf\b", "boyfriend"), (r"\bgf\b", "girlfriend"), (r"\b(?:bff|bestie)s?\b", "best friend"),
    (r"\bthru\b", "through"), (r"\b(\d+) ?hrs?\b", r"\1 hour"),
)]
# Any of these may hold a digit, a slash or one of the short words above. Most requests don't.
_SHORT = re.compile(r"\d|/|\b(?:w|wknd|v[ -]?day|hw|bf|gf|bffs?|besties?|thru)\b", re.I)
# Words worth correcting. Correcting towards every listed word turns "stairs" into stars.
_CORRECTED = """alternative acoustic aggressive anniversary background bachelorette birthday breakfast celebration
christmas classical commute concentrate concentration confidence confident country depressing electronic energetic
exercise favorite gardening graduation halloween heartbreak heartbroken homework housework instrumental meditation
melancholy motivated motivation motivational nostalgia nostalgic peaceful playlist reggaeton relaxing roadtrip
romantic saturday sleeping studying summer sunday thanksgiving throwback throwbacks thursday upbeat uplifting
vacation valentines wedding weekend workout""".split()


# Real words that are one letter from one of those.
_REAL = frozenset("simmer steeping mediation exorcise compute vocation".split())


def full(text: str) -> str:
    """The text with shorthand written out and misspelled words corrected."""
    if _SHORT.search(text):
        for pattern, words in _SHORTHAND:
            text = pattern.sub(words, text)
    return re.sub(r"\b[a-z]{4,}\b", lambda m: _mended(m[0]), text)


def one_off(a: str, b: str) -> bool:
    """Whether one letter is missing, extra or wrong, or two are swapped."""
    k = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    a, b = a[k:], b[k:]
    return a != b and (a == b[1:] or a[1:] == b or a[1:] == b[1:] or a[:2] == b[1::-1] and a[2:] == b[2:])


@lru_cache(maxsize=1)
def _known() -> frozenset[str]:
    names = (name for table in (styles(), phrases(), topic_names()) for name in table.names)
    return frozenset(word for name in names for word in split(name)) | STOP | SKIP


@lru_cache(maxsize=20_000)
def _mended(word: str) -> str:
    """The listed word that a word nobody listed was meant to be, or the word itself."""
    if _listed(word) or word in _REAL:
        return word
    if re.search(r"(.)\1\1|yy$", word):  # "saaaad", "partyyyy", "chillllll"
        spelled = (re.sub(pattern, to, word) for pattern, to in ((r"(.)\1{2,}", r"\1\1"), (r"(.)\1{2,}", r"\1"), (r"(.)\1+", r"\1")))
        return next(filter(_listed, spelled), word)
    if re.search(r"[^aeo]in$", word) and roots(word + "g") & _known() - STOP and word != "within":
        return word + "g"
    near = [w for w in _CORRECTED if w[0] == word[0] and one_off(word, w)] if len(word) > 4 else []
    return near[0] if len(near) == 1 else word


def _listed(word: str) -> bool:
    return not roots(word).isdisjoint(_known())
