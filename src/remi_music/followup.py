"""Change a request in words: "more upbeat", "no Drake", "make it 90s instead".

A changed request is still one line of text, so it can be stored, shown and read back anywhere a
prompt can: "rainy sunday r&b → more upbeat → no Drake". Each part after an arrow edits what came
before it, and only what it mentions.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Set
from dataclasses import fields, replace

from . import vocab
from .blends import INSTRUMENT
from .degrees import move
from .models import Ask, Before, Facets, Intent, norm
from .names import clean_title
from .wording import holds, moments, schools
from .years import MUSIC, Span

ARROW = "→"

_ADD = re.compile(r"\b(?:more|adds?|adding|also|plus|some|includ(?:e|ing)|(?:mix|throw) in|sprinkle|with|and|"
                  r"few|(?:bit|touch) of)\b", re.I)
_NEXT_TO = re.compile(r"\b(?:adds?|adding|plus|includ(?:e|ing)|(?:mix|throw|toss|put) in|sprinkle|"
                      r"(?:with|and|also) some)\b", re.I)
_ADDED = 0.6
_THEN = re.compile(r"^\W*(?:(?:and|ok|okay)\s+)?(?:then|later|after(?:wards|\s+that)|finally)\b", re.I)
_LATER = re.compile(r"\b(?:more (?:recent|modern|current|contemporary|up to date)|newer|older|instead|not)\b",
                    re.I)
_VOICES = re.compile(r"(?<!\bno )\b(?:vocals?|singing|voices?|lyrics|words|singers?)\s+(?:is|are|would be)\s+"
                     r"(?:\w+\s+)?(?:fine|ok(?:ay)?|allowed|good|great|welcome|cool)\b|"
                     r"\b(?:with|add|allow|include|bring back)\s+(?:the |some |more )?"
                     r"(?:vocals?|singing|voices?|lyrics|words|singers?)\b", re.I)
_TINGE = re.compile(r"\bbut make it\b|\b(?:influences?|influenced|elements|undertones|edge|twist|tinge|"
                    r"flavou?r|feel|vibes?|touch(?:es)? of|hint of)\b|"
                    rf"\bwith\b.*\b{INSTRUMENT}\b", re.I)
_LESS = re.compile(r"\b(?:less|fewer|not (?:so|as) (?:much|many)|too (?:much|many)|"
                   r"tone down|cut (?:back|down)(?: on)?)\s+", re.I)
_REMOVE = re.compile(r"\b(?:remove|drop|lose|ditch|cut|get rid of|(?:take|leave|kick) (?:out|off)|delete|"
                     r"enough)\s+(?:the |any |all |of |with )*", re.I)
_ONLY = re.compile(r"\b(?:just|only|nothing but)\b", re.I)
_LENGTH = re.compile(r"^\W*(?:make it |a (?:bit|little) |much |way )*(?P<way>longer|shorter)\W*$|"
                     r"\b(?P<count>more|fewer|less) (?:songs|tracks)\b"
                     r"(?! (?:by|from|like|about|with|that|in))", re.I)
_COUNT = re.compile(r"\b(\d{1,3})\s*(?:songs?|tracks?|tunes?)\b|"
                    r"^\W*(?:(?:make (?:it|that)|just|only) )*(\d{1,3})(?: instead| please)*\W*$", re.I)
_RATHER = re.compile(r"""
    [\s,.;:!?-]*(?<![\w'])
    (?: (?P<no>(?:(?:oh|no)\s+)?wait|actually)(?=[\s,]+no\s+\w)
      | no\s+wait | (?:wait,?|actually)\s+no(?=\s*[,.;:!-]) | scratch\s+that
      | (?<=[,.;:!?-]\s)(?:never\s?mind(?:\s+that)?|nvm)
      | strike\s+that | (?<=[,.;:!?-]\s)(?:just\s+kidding|jk|kidding)
      | on\s+second\s+thought | or\s+rather
      | (?:no|wait|nah|sorry|oops|actually|well)[\s,]+(?:(?:no|wait|sorry|actually|well)[\s,]+)*
        (?:make\s+(?:it|that)|i\s+mean(?:t)?|let'?s\s+(?:do|go\s+with))
      | i\s+mean(?=\s+'?\d|\s+(?!it\b)\w+\s*$)
      | actually(?=[\s,]+(?:make|'?\d|let|play))
      | (?<=hour,)\s*no,?(?=\s+(?:\d+|two|three|four)\s+hours?\b)
    )(?![\w'])
    [\s,.;:!-]*(?:(?:actually|make\s+(?:it|that)|let'?s\s+do)\s+)*""", re.I | re.X)
_SECOND_THOUGHTS = ("wait", "actually", "scratch", "mind", "nvm", "strike", "thought", "rather", "make",
                    "mean", "let", "hour", "kidding", "jk")
_DATED = re.compile(r"^(?:19|20)?\d0s\s+")
_LIKE = re.compile(r"\b(?:like|similar)\b", re.I)
_SINGLE = ("opening", "vocals", "take", "popularity", "arc", "minutes", "seconds", "tempo", "per_artist",
           "titled")
_LISTS = ("avoid_topics", "avoid_about", "avoid_languages", "avoid_eras", "avoid_takes", "avoid_styles",
          "avoid_sets", "avoid_songs", "like_sets", "sets", "about", "words")


_POLITE = (r"(?:(?:please|can you|could you|just|now|ok(?:ay)?|hmm|make|play|give|show|get|use|pick|add|want|"
           r"need|with|me|it|them|some|a|an|bit|little|lot|much|way|even)\s+)*")
_AGED = re.compile(
    rf"\W*{_POLITE}(?:only\s+|more\s+|something\s+|even\s+)*"
    r"(?:(?P<old>older|earlier|less (?:recent|modern|new))|newer|later|less old|"
    r"more (?:recent|modern|current|contemporary))"
    rf"(?:\s+(?:{MUSIC}|stuff|ones?|years))?(?:\s+please)?\W*", re.I)
_ANEW = re.compile(
    rf"\W*{_POLITE}(?:surprise me|shuffle(?: (?:it|them|again))?|(?:try|go|do it|roll) again|"
    r"(?:another|a new|a different) (?:one|mix|version|playlist|set|list|try)|"
    r"(?:something|anything) (?:completely |totally |entirely |very |else |all )*(?:different|else|new)|"
    rf"(?:(?:completely|totally|all) )?(?:different|other|new) (?:{MUSIC}|ones|artists|singers)|"
    rf"more (?:like (?:this|these|that|them)|of (?:this|these|that|them|the same)|{MUSIC})|"
    rf"(?:keep|swap|change) (?:going|them|it|the {MUSIC})(?: all)?)"
    r"(?:\s+(?:please|instead|this time))?\W*", re.I)


def aged(text: str) -> int:
    """-1 for a change to "older songs", 1 for "something more recent" and 0 for any other."""
    m = _AGED.fullmatch(text)
    return 0 if not m else -1 if m["old"] else 1


def anew(text: str) -> bool:
    """Whether a change only wants other songs for the same request: "surprise me", "more like this"."""
    return bool(_ANEW.fullmatch(text))


def split(prompt: str) -> tuple[str, list[str]]:
    """The original request, and the changes made to it since."""
    if holds(prompt, _SECOND_THOUGHTS) and _RATHER.split(prompt, 1)[0].strip(" ,.;"):
        prompt = _RATHER.sub(lambda m: f" {ARROW} " if m["no"] else f" {ARROW} only ", prompt)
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
    _covers(out, new, text)
    f.avoid_takes = [t for t in f.avoid_takes if t != new.facets.take]
    wanted = {norm(clean_title(t.name)) for t in new.reference_tracks}
    f.avoid_songs = [song for song in f.avoid_songs if norm(song[0]) not in wanted]
    if f.vocals == "i" and not new.facets.vocals and _VOICES.search(text):
        f.vocals = None
    kept = f.acoustic and "acoustic" not in new.facets.avoid_takes
    f.acoustic, f.clean = kept or new.facets.acoustic, f.clean or new.facets.clean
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
        return max(5, min(int(count[1] or count[2]), 100))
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
    if _LESS.search(text) and asked:
        f.like = _union(f.like, asked)
        gone -= {norm(a) for a in asked}
    out.exclude_artists = [a for a in _union(i.exclude_artists, new.exclude_artists)
                           if norm(a) not in wanted and (norm(a) in gone or a in i.exclude_artists)]
    kept = [] if new.seed_artists and _ONLY.search(text) else i.seed_artists
    out.seed_artists = [a for a in _union(kept, new.seed_artists) if norm(a) not in gone]
    songs = [*i.reference_tracks, *new.reference_tracks]
    out.reference_tracks = songs
    alone = not set(i.seed_artists) - set(f.like) and not f.covers
    added = _NEXT_TO.search(text) and "instead" not in text.lower()
    if alone and added and new.seed_artists and not _LIKE.search(text) and f:
        f.beside = _ADDED
    elif _LIKE.search(text) or alone and not _ONLY.search(text):
        f.like = _union(f.like, new.seed_artists)
    elif added and (new.facets.asks or new.facets.sets) and not (
            alone or new.seed_artists or f.asks or f.sets):
        f.beside = 2 - _ADDED
    f.like = [a for a in f.like if norm(a) not in gone and a in out.seed_artists]


def _covers(out: Intent, new: Intent, text: str) -> None:
    """Whose songs others should sing: "covers of Queen instead". "Just the Beatles" ends that."""
    f, covers, named = out.facets, new.facets.covers, {*new.seed_artists}
    if covers:
        f.covers = _union(f.covers, covers) if _ADD.search(text) and "instead" not in text.lower() else covers
    elif new.facets.take == "cover" and not f.covers:
        f.covers, out.seed_artists = [a for a in out.seed_artists if a not in f.like], list(f.like)
    elif f.covers and (new.facets.take or "cover" in new.facets.avoid_takes or named & {*f.covers}):
        if not named:
            out.seed_artists = _union(out.seed_artists, f.covers)
        f.covers, f.take = [], new.facets.take


def _sounds(f: Facets, new: Facets, text: str) -> None:
    if new.asks:
        asks = [replace(a, era=a.era or (new.era if len(new.asks) == 1 else None)) for a in new.asks]
        instead = "instead" in text.lower() or _ONLY.search(text)
        tinged = _TINGE.search(text) and not any(a.also for a in asks)
        if f.asks and not instead and (tinged or f.asks[0].genres == ["holiday"]):
            more = [*new.genres, *(g for a in asks for g in a.also)]
            f.asks = [replace(a, also=[g for g in _union(a.also, more) if g not in a.genres]) for a in f.asks]
        elif _ADD.search(text) and not instead:
            if f.era and any(a.era for a in asks):
                f.asks, f.era = [replace(a, era=a.era or f.era) for a in f.asks], None
            had = {(*a.genres, a.style, *a.also) for a in f.asks}
            f.asks = [*f.asks, *(a for a in asks if (*a.genres, a.style, *a.also) not in had)]
        else:
            f.asks = asks
            f.era = new.era or f.era
        wanted = {g for a in new.asks for g in (*a.genres, *a.also)}
        f.avoid_genres = [g for g in f.avoid_genres if g not in wanted]
    elif new.era and f.asks and new.popularity == 1 and _THEN.search(text):
        years = f.era
        f.asks, f.era = [*(replace(a, era=a.era or years) for a in f.asks), Ask(["pop"], new.era)], None
    elif new.era:
        old = _years(f) if _ADD.search(text) and not _LATER.search(text) and not _ONLY.search(text) else None
        f.era = (min(old[0], new.era[0]), max(old[1], new.era[1])) if old else new.era
        f.asks = [_undated(a) for a in f.asks]
    f.avoid_genres = _union(f.avoid_genres, new.avoid_genres)
    refused = {*new.avoid_genres, *(["holiday"] if "holiday" in new.avoid_cues else [])}
    f.asks = [without(a, refused) for a in f.asks if not {*a.genres, *a.also} <= refused]
    f.genres = _union([], [g for a in f.asks for g in a.genres])


def without(a: Ask, refused: Set[str]) -> Ask:
    """A sound without the genres refused. If that is the main one, what was mixed into it stays."""
    genres, also = ([g for g in x if g not in refused] for x in (a.genres, a.also))
    return replace(a, genres=genres, also=also) if genres else Ask(also, a.era)


def _years(f: Facets) -> Span | None:
    """The years of a request, whether they were said or are part of a sound such as "60s soul"."""
    known = schools()
    spans = [f.era] if f.era else [a.era or a.style in known and known[a.style].years for a in f.asks]
    spans = [x for x in spans if x]
    return (min(a for a, _ in spans), max(b for _, b in spans)) if spans else None


def _undated(a: Ask) -> Ask:
    """"90s country" is a sound of its own. With other years asked for, it's country."""
    genres = [_DATED.sub("", g) for g in a.genres]
    known = [g if g in vocab.GENRES else "contemporary rnb" if g == "rnb" else "pop" for g in genres]
    style = _DATED.sub("", a.style)
    return replace(a, genres=known, era=None, style=style if style in schools() else "")


def _feeling(f: Facets, new: Facets, step: tuple[float, float, float] | None) -> None:
    against = {name for name in f.cues if any(vocab.opposite(name, other) for other in new.cues)}
    if step:
        f.before = f.before or Before(dict(f.cues), f.energy, f.shift)
        f.cues = {k: w * (0.5 if k in against else 1.0) for k, w in f.cues.items()}
        old = f.shift or (0.0, 0.0, 0.0)
        f.shift = tuple(round(max(-4.0, min(4.0, x + y)), 1) for x, y in zip(old, step, strict=True))
        if f.energy:
            f.energy = tuple(round(max(1.0, min(9.0, x + step[0])), 1) for x in f.energy)
        else:
            f.energy = new.energy
    else:
        f.cues = {k: w for k, w in f.cues.items() if k not in against}
        f.moments = {k: w for k, w in f.moments.items() if not against & {*moments()[k]}}
        implied = {t for k in against for t in vocab.CUE_TOPICS.get(k, {})}
        f.topics = {t: w for t, w in f.topics.items() if t not in implied}
        f.energy = new.energy or f.energy
        if f.before:
            cues = {k: w for k, w in f.before.cues.items() if k not in against} | new.cues
            f.before = replace(f.before, cues=cues, energy=new.energy or f.before.energy)
    for old, extra in ((f.cues, new.cues), (f.moments, new.moments)):
        for k, w in extra.items():
            old[k] = max(0.6 * w if step else w, old.get(k, 0))
    f.avoid_cues = [k for k in _union(f.avoid_cues, new.avoid_cues) if k not in new.cues]
    f.cues = {k: w for k, w in f.cues.items() if k not in new.avoid_cues}
    f.moments = {k: w for k, w in f.moments.items() if moments()[k][0] not in new.avoid_cues}
