"""Change a request in words: "more upbeat", "no Drake", "make it 90s instead".

A changed request is still one line of text, so it can be stored, shown and read back anywhere a
prompt can: "rainy sunday r&b → more upbeat → no Drake". Each part after an arrow edits what came
before it, and only what it mentions.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import fields, replace

from . import vocab
from .degrees import move
from .models import Ask, Facets, Intent, norm

ARROW = "→"

# "More country" adds a sound. "Country instead" and plain "country" replace the one before.
_ADD = re.compile(r"\b(?:more|adds?|adding|also|plus|some|includ(?:e|ing)|(?:mix|throw) in|sprinkle|with|and|"
                  r"few|(?:bit|touch) of)\b", re.I)
_LESS = re.compile(r"\b(?:less|fewer|not (?:so|as) (?:much|many)|too (?:much|many)|"
                   r"tone down|cut (?:back|down)(?: on)?)\s+", re.I)
_REMOVE = re.compile(r"\b(?:remove|drop|lose|ditch|cut|get rid of|(?:take|leave|kick) (?:out|off)|delete|"
                     r"enough)\s+(?:the |any |all |of |with )*", re.I)
_ONLY = re.compile(r"\b(?:just|only|nothing but)\b", re.I)
_LENGTH = re.compile(r"^\W*(?:make it |a (?:bit|little) |much |way )*(?P<way>longer|shorter)\W*$|"
                     r"\b(?P<count>more|fewer|less) (?:songs|tracks)\b"
                     r"(?! (?:by|from|like|about|with|that|in))", re.I)
_COUNT = re.compile(r"\b(\d{1,3})\s*(?:songs?|tracks?|tunes?)\b", re.I)
_DATED = re.compile(r"^\d0s\s+")
_LIKE = re.compile(r"\b(?:like|similar)\b", re.I)
# These settings hold one value, so a new one takes the old one's place.
_SINGLE = ("vocals", "take", "popularity", "arc", "minutes", "seconds", "titled")
_LISTS = ("avoid_topics", "avoid_about", "avoid_languages", "avoid_eras", "avoid_takes", "avoid_styles",
          "avoid_sets", "like_sets", "sets", "about", "words")


def split(prompt: str) -> tuple[str, list[str]]:
    """The original request, and the changes made to it since."""
    first, *changes = (part.strip(" ,.;") for part in prompt.split(ARROW))
    changes = [c for c in changes if c]
    return (first, changes) if first or not changes else (changes[0], changes[1:])


def extend(prompt: str, change: str) -> str:
    """The prompt with one more change at the end."""
    return f"{prompt.strip()} {ARROW} {' '.join(change.replace(ARROW, ' ').split())}"


def plain(prompt: str) -> str:
    """One sentence, for a reader that doesn't know about changes."""
    first, changes = split(prompt)
    return ", but ".join([first, *changes])


def change(i: Intent, text: str, read: Callable[[str], Intent]) -> Intent:
    """The request after a follow-up. `read` understands the follow-up on its own."""
    step, rest = move(text)
    new = read(_LESS.sub("no ", _REMOVE.sub("no ", rest)))
    f = replace(i.facets)
    out = replace(i, facets=f)
    _names(out, i, new, text)
    _sounds(f, new.facets, text)
    _feeling(f, new.facets, step)
    for name in _SINGLE:
        if value := getattr(new.facets, name):
            setattr(f, name, value)
    for name in _LISTS:
        setattr(f, name, _union(getattr(f, name), getattr(new.facets, name)))
    f.acoustic, f.clean = f.acoustic or new.facets.acoustic, f.clean or new.facets.clean
    if new.facets.languages:
        before = (f.languages or ["en"]) if _ADD.search(text) and not _ONLY.search(text) else []
        f.languages = _union(before, new.facets.languages)
    f.languages = [x for x in f.languages if x not in new.facets.avoid_languages]
    f.sets = [s for s in f.sets if s not in new.facets.avoid_sets]
    topics = {**f.topics, **new.facets.topics}
    f.apart |= new.facets.apart or bool(f.topics and new.facets.topics)
    f.topics = {t: w for t, w in topics.items() if t not in new.facets.avoid_topics}

    out.length = resize(text, i.length) or (new.length if new.facets.minutes else i.length)
    if new.discovery != 0.5:
        out.discovery = new.discovery
    out.moods = [k for k, w in sorted(f.cues.items(), key=lambda x: -x[1]) if w >= 0.5]
    out.genres = list(dict.fromkeys(a.style or a.genres[0] for a in f.asks))
    out.energy = level(f.energy)
    return out


def level(energy: tuple[float, float] | None) -> str | None:
    if not energy:
        return None
    return "low" if energy[1] <= 4.5 else "high" if energy[0] >= 6 else None


def resize(text: str, length: int) -> int | None:
    """How many songs "40 songs", "longer" or "fewer songs" asks for."""
    if count := _COUNT.search(text):
        return max(5, min(int(count[1]), 100))
    if m := _LENGTH.search(text):
        grow = (m["way"] or m["count"]).lower() in ("longer", "more")
        return max(5, min(length + (10 if grow else -10), 100))
    return None


def same(one: Intent, other: Intent) -> bool:
    """Whether two requests ask for the same thing, whatever their wording."""
    def said(i: Intent) -> list:
        facets = [getattr(i.facets, x.name) for x in fields(Facets) if x.name != "words"]
        songs = [t.key for t in i.reference_tracks]
        return [facets, i.seed_artists, i.exclude_artists, songs, i.length, i.discovery, i.moods, i.genres]

    return said(one) == said(other)


def _union(old: list, new: list) -> list:
    return list(dict.fromkeys([*old, *new]))


def _names(out: Intent, i: Intent, new: Intent, text: str) -> None:
    f = out.facets
    gone, wanted = {norm(a) for a in new.exclude_artists}, {norm(a) for a in new.seed_artists}
    asked = [a for a in i.seed_artists if norm(a) in gone]
    if _LESS.search(text) and asked:  # "less Drake" when Drake was asked for: some, not none
        f.like = _union(f.like, asked)
        gone -= {norm(a) for a in asked}
    out.exclude_artists = [a for a in _union(i.exclude_artists, new.exclude_artists)
                           if norm(a) not in wanted and (norm(a) in gone or a in i.exclude_artists)]
    kept = [] if new.seed_artists and _ONLY.search(text) else i.seed_artists
    out.seed_artists = [a for a in _union(kept, new.seed_artists) if norm(a) not in gone]
    songs = [*i.reference_tracks, *new.reference_tracks]
    out.reference_tracks = [t for t in songs if norm(t.artist) not in gone]
    # A name added to a mix that wasn't of particular artists is a direction, not the whole mix.
    if _LIKE.search(text) or not set(i.seed_artists) - set(f.like) and not _ONLY.search(text):
        f.like = _union(f.like, new.seed_artists)
    f.like = [a for a in f.like if norm(a) not in gone and a in out.seed_artists]


def _sounds(f: Facets, new: Facets, text: str) -> None:
    if new.asks:
        asks = [replace(a, era=a.era or (new.era if len(new.asks) == 1 else None)) for a in new.asks]
        if _ADD.search(text) and "instead" not in text.lower() and not _ONLY.search(text):
            had = {(tuple(a.genres), a.style) for a in f.asks}
            f.asks = [*f.asks, *(a for a in asks if (tuple(a.genres), a.style) not in had)]
        else:
            f.asks = asks
            f.era = new.era or f.era
        f.avoid_genres = [g for g in f.avoid_genres if g not in new.genres]
    elif new.era:
        f.era = new.era
        f.asks = [_undated(a) for a in f.asks]
    f.avoid_genres = _union(f.avoid_genres, new.avoid_genres)
    f.asks = [a for a in f.asks if not set(a.genres) <= set(new.avoid_genres)]
    f.genres = _union([], [g for a in f.asks for g in a.genres])


def _undated(a: Ask) -> Ask:
    """"90s country" is a sound of its own. With other years asked for, it's country."""
    genres = [_DATED.sub("", g) for g in a.genres]
    known = [g if g in vocab.GENRES else "contemporary rnb" if g == "rnb" else "pop" for g in genres]
    return Ask(known, None, _DATED.sub("", a.style) if _DATED.match(a.style) else a.style)


def _feeling(f: Facets, new: Facets, step: tuple[float, float, float] | None) -> None:
    against = {name for name in f.cues if any(_opposite(name, other) for other in new.cues)}
    if step:  # a step away from what was asked for, which still counts
        f.cues = {k: w * (0.5 if k in against else 1.0) for k, w in f.cues.items()}
        old = f.shift or (0.0, 0.0, 0.0)
        f.shift = tuple(round(max(-4.0, min(4.0, x + y)), 1) for x, y in zip(old, step, strict=True))
        if f.energy:
            f.energy = tuple(round(max(1.0, min(9.0, x + step[0])), 1) for x in f.energy)
        else:
            f.energy = new.energy
    else:
        f.cues = {k: w for k, w in f.cues.items() if k not in against}
        implied = {t for k in against for t in vocab.CUE_TOPICS.get(k, {})}
        f.topics = {t: w for t, w in f.topics.items() if t not in implied}
        f.energy = new.energy or f.energy
    for k, w in new.cues.items():
        f.cues[k] = max(0.6 * w if step else w, f.cues.get(k, 0))
    f.avoid_cues = [k for k in _union(f.avoid_cues, new.avoid_cues) if k not in new.cues]
    f.cues = {k: w for k, w in f.cues.items() if k not in new.avoid_cues}


def _opposite(one: str, other: str) -> bool:
    """Whether two moods pull apart: "sad" and "happy" do, "sad" and "calm" don't."""
    if one not in vocab.DESCRIPTIVE or other not in vocab.DESCRIPTIVE:
        return False
    a, b = vocab.CUES[one], vocab.CUES[other]
    ranges = (a.energy, b.energy), (a.valence, b.valence)
    return any(x and y and (x[0] > y[1] or y[0] > x[1]) for x, y in ranges)
