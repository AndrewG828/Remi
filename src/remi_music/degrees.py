"""Read changes of degree: "sadder", "more upbeat", "the saddest songs", "turn it up"."""

from __future__ import annotations

import re
from collections.abc import Callable

from .models import Facets
from .wording import GAP, phrases

# How far "sadder" or "more upbeat" moves from the music it's compared to: energy, positivity, danceability.
_DEGREES = {
    "sad": (-.7, -2.5, -.5), "melancholic": (-.7, -2, -.3), "emotional": (-.5, -1, -.3), "moody": (-.7, -1.7, 0), "dark": (0, -2.2, -.2),
    "angry": (1.5, -2, 0), "happy": (.7, 2.5, .5), "bright": (.7, 2, .5), "uplifting": (.5, 2, .3), "dreamy": (-1, 0, -.5), "warm": (-.7, 1, 0),
    "romantic": (-.5, .7, 0), "sexy": (0, .3, .5), "slow": (-2, 0, -1), "fast": (1.8, .3, .7), "heavy": (1.8, -.7, 0), "soft": (-2, 0, -.7),
    "calm": (-2, 0, -1), "chill": (-1.8, .3, -.3), "relaxed": (-1.8, .3, -.3), "loud": (1.5, 0, 0), "quiet": (-2.2, 0, -1),
    "mellow": (-1.8, 0, -.5), "hard": (1.7, -.5, .3), "gentle": (-2, 0, -.7), "light": (-1, 1.5, 0), "lively": (1.7, 1.2, .8),
    "upbeat": (1.5, 1.5, 1), "energetic": (2, .7, .7), "intense": (1.7, -.7, 0), "aggressive": (1.8, -1.2, 0), "danceable": (.7, .5, 2),
    "groovy": (0, .7, 1.8), "funky": (.3, .7, 1.8), "hype": (2, .5, .7),
}
_FEELINGS = frozenset("sad melancholic emotional moody dark angry happy bright uplifting dreamy warm romantic sexy".split())
_MORE_OF = {"jazzier": "jazz", "folkier": "folk", "poppier": "pop", "rockier": "rock", "punkier": "punk", "bluesier": "blues",
            "twangier": "country", "grungier": "grunge", "cozier": "cozy", "grittier": "gritty", "trippier": "trippy", "catchier": "catchy",
            "bouncier": "bouncy", "weirder": "weird", "spookier": "spooky"}
_DEGREE = re.compile(r"\b(?:(?:a (?:little |tiny )?(?:bit|lot|touch|tad)|slightly|somewhat|much|way|even|far)\s+)?(?:more\s+(?P<more>[a-z]+)|(?P<er>(?!hyper\b)[a-z]{2,}er))\b", re.I)
_MOST = re.compile(r"\b(?!latest\b)[a-z]{2,}est\b", re.I)


def _plain(word: str, known: Callable[[str], bool]) -> str | None:
    """"Sadder", "heavier" and "gentlest" to the word they came from, if it's a known one."""
    root = re.sub(r"e(?:r|st)$", "", word)
    forms = (root[:-1] + "y" if root.endswith("i") else "", root, root + "e", root[:-1] if root[-1:] == root[-2:-1] else "")
    return next((x for x in forms if x and known(x)), None)


def superlatives(text: str) -> str:
    """"The saddest songs" asks for sad ones."""
    def use(m: re.Match) -> str:
        word = m[0].lower()
        return _MORE_OF.get(word[:-3] + "er") or _plain(word, lambda x: x in _DEGREES or x in phrases()) or m[0]

    return _MOST.sub(use, text)


_STEP = re.compile(
    r"\b(?P<less>less|not (?:so|as|too)|too|tone down the)\s+(?P<a>[a-z]+)\b|\bmore\s+(?P<b>[a-z]+)\b|\b(?P<er>(?!hyper\b)[a-z]{2,}er)\b", re.I)
_SAID = {"energy": "energetic", "energized": "energetic", "peppy": "upbeat", "danceable": "danceable", "dance": "danceable",
         "groove": "groovy", "gloomy": "sad", "depressing": "sad", "downbeat": "sad", "cheerful": "happy", "positive": "happy",
         "joyful": "happy", "sleepy": "slow", "boring": "slow", "noisy": "loud", "harsh": "aggressive", "tense": "intense",
         "relaxing": "relaxed", "laidback": "relaxed", "lowkey": "chill", "hyped": "hype", "melancholy": "melancholic"}
TOO_WHAT = "|".join(sorted({*_DEGREES, *_SAID}, key=len, reverse=True))  # what music can be too much of
_PACE = ((re.compile(r"\b(?:slow|calm|tone|bring|take|turn|mellow)\s+(?:it|things|the energy)\s+down\b|\btone down\b", re.I), (-1.8, 0, -.7)),
         (re.compile(r"\b(?:speed|turn|amp|crank|pick|liven|bring|pump|hype)\s+(?:it|things|the (?:pace|energy|tempo))\s+up\b|"
                     r"\bpick up the (?:pace|tempo|energy)\b", re.I), (1.8, .5, .7)))


def move(text: str) -> tuple[tuple[float, float, float] | None, str]:
    """How far "slower", "less sad" or "turn it up" asks to go: energy, positivity, danceability.

    Also returns the text without what it asks for less of, so that isn't read as a wish for it.
    """
    total = [0.0, 0.0, 0.0]
    for pattern, step in _PACE:
        if pattern.search(text):
            total = [x + y for x, y in zip(total, step, strict=True)]
            text = pattern.sub(" ", text)
    for m in _STEP.finditer(text.lower()):
        word = m["a"] or m["b"] or _plain(m["er"], _DEGREES.__contains__) or ""
        word = _SAID.get(word, word)
        for k, x in enumerate(_DEGREES.get(word, (0, 0, 0))):
            total[k] += -x if m["less"] else x
        if m["less"] and word in _DEGREES:
            text = re.sub(re.escape(m[0]), " ", text, flags=re.I)
    return tuple(round(max(-3.0, min(3.0, x)), 1) for x in total) if any(total) else None, text


def degrees(f: Facets, text: str, compared: bool) -> str:
    """Read "sadder" as sad, or as a step away from the music the request compares to."""
    total = [0.0, 0.0, 0.0]

    def use(m: re.Match) -> str:
        word = (m["more"] or m["er"]).lower()
        if word in _MORE_OF:
            return _MORE_OF[word]
        base = word if m["more"] and word in _DEGREES else _plain(word, _DEGREES.__contains__) if m["er"] else None
        if base is None:
            return m[0]
        if not compared:
            return base
        for k, x in enumerate(_DEGREES[base]):
            total[k] += x
        if base in _FEELINGS:
            for *_, phrase in phrases().find(base)[0]:
                f.cues[phrase.cues[0]] = 0.6
        return f" {GAP} "

    text = _DEGREE.sub(use, text)
    if any(total):
        f.shift = tuple(round(max(-3.0, min(3.0, x)), 1) for x in total)
    return text
