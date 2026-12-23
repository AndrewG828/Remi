"""Say in plain words what a request was understood as, and what about a song answers it."""

from __future__ import annotations

import re
from datetime import date

import numpy as np

from . import songsets, vocab
from .facets import LANGUAGES
from .match import Matcher, Request
from .models import Ask, Intent, Track, norm

_LANGUAGE = {code: name.capitalize() for name, code in reversed(LANGUAGES.items())}
_SMALL = frozenset("a an and at by for from in of on or the to with".split())
_VOCALS = {"i": "Instrumental", "v": "Sung", "f": "Women singing", "m": "Men singing"}
_TAKE = {"duet": "Duets", "collab": "Songs with guests", "cover": "Covers", "live": "Live recordings",
         "remix": "Remixes", "drums": "Drums"}
_FROM = {"producer": "Produced by", "sound": "With", "list": "List"}
_SPELLED = {w.lower(): w for w in (
    "EDM IDM UK MPB OPM French German Italian Turkish Arabic Thai Indonesian Nordic Greek Balkan Latin "
    "Mexican Brazilian African Afro Caribbean Celtic Christian Indian Bollywood Punjabi Disney Tejano "
    "Americana").split()}
_SPELLED |= {"rnb": "R&B", "k-rnb": "K-R&B"}
_GOOD_FOR = {
    "late night": "late nights", "night": "the night", "morning": "mornings",
    "sunday morning": "Sunday mornings", "afternoon": "the afternoon", "sunset": "sunsets",
    "winter": "winter days", "autumn": "autumn days", "rainy": "rainy days", "workout": "workouts",
    "lifting": "lifting", "party": "parties", "club": "the club", "pregame": "getting ready",
    "danceable": "dancing", "road trip": "road trips", "night drive": "night drives",
    "commute": "commuting", "travel": "traveling", "focus": "focusing", "study": "studying",
    "work": "working", "sleep": "sleeping", "relax": "relaxing", "cookout": "cookouts",
    "pool": "the pool", "beach": "the beach", "rooftop": "rooftops", "date night": "date nights",
    "wedding": "weddings", "first dance": "first dances", "breakup": "breakups",
    "singalong": "singing along", "campfire": "campfires", "stadium": "stadiums",
    "celebration": "celebrating", "girls night": "a girls’ night", "family": "the whole family",
    "holiday": "the holidays", "line dance": "line dancing", "tailgate": "tailgates", "bath": "a bath",
    "shower": "the shower",
}
_STEPS = (("more energy", "less energy"), ("happier", "sadder"), ("more danceable", "less danceable"))


def heard(i: Intent) -> list[dict[str, str]]:
    """The request as short labeled facts, in the order a person would say them."""
    f = i.facets
    out: list[dict[str, str]] = []

    def add(kind: str, label: str, value: str) -> None:
        out.append({"kind": kind, "label": label, "value": value})

    for t in i.reference_tracks:
        add("seed", "Like", f"{t.name} by {t.artist}")
    of_song = {norm(t.artist) for t in i.reference_tracks}
    for name in i.seed_artists:
        if norm(name) not in of_song:
            add("seed", "Like" if name in f.like else "Artist", name)
    for name in f.sets:
        add("seed", _FROM.get(songsets.kind(name), "From"), title(name))
    for name in f.like_sets:
        add("seed", "Like", title(name))
    names = [_sound(a, a.era or f.era) for a in f.asks]
    for a, name in zip(f.asks, names, strict=True):
        said = " + ".join([name, *map(genre, a.also)])
        dated = a.era and not _dates(name, a.era)
        add("genre", "Genre", f"{said}, {years(a.era)}" if dated else said)
    if f.era and not any(_dates(name, f.era) for name in names):
        add("genre", "Years", years(f.era))
    for cue, weight in sorted(f.cues.items(), key=lambda x: -x[1]):
        if weight >= 0.5:
            add("mood", "Mood" if cue in vocab.DESCRIPTIVE else "For", cue)
    if f.energy and not f.cues and i.energy:
        add("energy", "Energy", i.energy)
    if f.shift:
        words = [names[x < 0] for names, x in zip(_STEPS, f.shift, strict=True) if abs(x) >= 0.7]
        add("energy", "But", ", ".join(words))
    subject = " ".join(f.about) or ", ".join(t for t, w in f.topics.items() if w >= 1)
    if subject:
        add("mood", "About", subject)
    for words in f.titled:
        add("mood", "Title has", words)
    for code in f.languages:
        add("genre", "Language", "no words" if code == "xx" else _LANGUAGE.get(code, code))
    if f.vocals:
        add("genre", "Voice", _VOCALS[f.vocals])
    if f.acoustic:
        add("genre", "Sound", "acoustic")
    if f.covers:
        add("genre", "Only", f"Covers of {', '.join(f.covers)}")
    elif f.take:
        add("genre", "Only", _TAKE[f.take])
    if f.popularity:
        add("genre", "Looking for", "hits" if f.popularity > 0 else "deep cuts")
    if f.clean:
        add("skip", "Skip", "explicit songs")
    if f.arc:
        add("energy", "Order", "builds up" if f.arc == "build" else "winds down")
    if f.minutes:
        hours, minutes = divmod(f.minutes, 60)
        add("meta", "Lasts", " ".join([f"{hours} h"] * bool(hours) + [f"{minutes} min"] * bool(minutes)))
    if f.seconds:
        low, high = f.seconds
        add("meta", "Each song", f"over {low // 60} min" if low else f"under {high // 60} min")
    if f.per_artist:
        add("meta", "Per artist", f"{f.per_artist} song{'s' * (f.per_artist > 1)}")
    if f.tempo:
        low, high = f.tempo
        about = f"around {low + 5}" if high - low == 10 else f"{low}–{high}"
        add("energy", "Tempo", f"{f'over {low}' if high >= 300 else about if low else f'under {high}'} bpm")
    for name in _skipped(i):
        add("skip", "Skip", name)
    return out


def _sound(ask: Ask, era: tuple[int, int] | None) -> str:
    """The style asked for, or its genre if the style is named after other years, as "2020s pop" is."""
    other = era and re.match(r"(?:\d\d)?\d0s ", ask.style) and not _dates(ask.style, era)
    return genre(ask.genres[0] if other else ask.style or ask.genres[0])


def _dates(name: str, era: tuple[int, int]) -> bool:
    return not {years(era), years(era)[2:]}.isdisjoint(name.split())


def _skipped(i: Intent) -> list[str]:
    f = i.facets
    topics = [f"songs about {t}" for t in (*f.avoid_topics, *f.avoid_about)]
    languages = [_LANGUAGE.get(x, x) for x in f.avoid_languages]
    moods = ["ballads" if c == "ballad" else c for c in f.avoid_cues]
    genres = map(genre, [*f.avoid_genres, *f.avoid_styles])
    takes = [_TAKE.get(t, "Acoustic versions").lower() for t in f.avoid_takes]
    years = [f"{a}s" if (a % 10, b - a) == (0, 9) else f"{a}" if a == b else f"{a}–{b}"
             for a, b in f.avoid_eras]
    songs = [" by ".join(filter(None, song)) for song in f.avoid_songs]
    named = [*i.exclude_artists, *songs, *genres, *years, *moods, *topics]
    return [*named, *languages, *takes, *map(title, f.avoid_sets)]


def title(name: str) -> str:
    """Collections are listed in lower case. Shown, they're names."""
    words = name.split()
    return " ".join(w if k and w in _SMALL else w[:1].upper() + w[1:] for k, w in enumerate(words))


def genre(name: str) -> str:
    """The usual spelling, such as "90s R&B" or "K-pop"."""
    words = [_SPELLED.get(w) or re.sub("^[kj]-", lambda m: m[0].upper(), w) for w in name.split()]
    return " ".join(words)


def years(era: tuple[int, int]) -> str:
    low, high = era
    if low <= 1900:
        return f"up to {high}"
    if high >= date.today().year:
        return f"{low} to now"
    if low == high:
        return str(low)
    return f"{low}s" if low % 10 == 0 and high == low + 9 else f"{low} to {high}"


def fits(matcher: Matcher, r: Request, track: Track) -> list[str]:
    """What about a song answers the request, most telling first. Empty for songs without facts."""
    a, f = matcher.atlas, r.facets
    i = a.find(track)
    if i is None:
        return []
    j, out = int(a.owner[i]), []
    for name in (*f.sets, *f.like_sets):
        if i in matcher.listed(name):
            kind = songsets.kind(name)
            out.append(f"from {title(name)}" if kind in songsets.WORKS or kind == "event" else
                       f"produced by {title(name)}" if kind == "producer" else title(name).lower())
    if f.asks:
        wanted = [x for ask in f.asks for x in ask.genres]
        near = a.wanted(wanted)[a.genres[i]] * (a.strength[i] >= 0.45)
        if near.max() >= 0.5:
            out.append(genre(vocab.GENRES[int(a.genres[i][int(np.argmax(near))])]))
    if not out or f.like or r.songs:
        compared = [*r.like, *(int(a.owner[k]) for k in r.songs)]
        close = {k: float(matcher.neighbors(k)[j]) for k in compared if k != j}
        best = max(close, key=close.get, default=None)
        if best is not None and close[best] >= 0.2:
            out.append(f"close to {a.artists[best].name}")
    cues = [c for c, w in sorted(f.cues.items(), key=lambda x: -x[1])
            if w >= 0.5 and a.feel_fit(vocab.CUES[c].feel, i) >= 0.7]
    out += [c for c in cues if c in vocab.DESCRIPTIVE][:2]
    out += [f"good for {_GOOD_FOR.get(c, c)}" for c in cues if c not in vocab.DESCRIPTIVE][:1]
    if f.about or any(w >= 0.8 for w in f.topics.values()):
        asked = {x for t, w in f.topics.items() if w >= 0.8 for x in _subjects(matcher, t)}
        words = {w.rstrip("s") for w in f.about}
        about = [s for s in a.about[i] if s in asked or words & {w.rstrip("s") for w in s.split()}]
        about += [t for t, w in f.topics.items() if w >= 1 and matcher.known_for(t)[i]]
        out += [f"about {s}" for s in about[:1]]
    if f.languages and str(a.language[i]) in _LANGUAGE:
        out.append(f"in {_LANGUAGE[str(a.language[i])]}")
    if (f.era or any(ask.era for ask in f.asks)) and a.years[i]:
        out.append(str(int(a.years[i])))
    return list(dict.fromkeys(out))


def _subjects(matcher: Matcher, topic: str) -> set[str]:
    fit = matcher.topic(topic)
    return {s for s, k in matcher.atlas.subjects.items() if fit[k] >= 0.6}
