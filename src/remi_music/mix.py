"""Turn scored songs into a playlist: Discovery, variety, named artists and running order.

Songs are chosen for how well they fit the request, and for being like the rest of the mix. Graded mixes
show how much an odd song hurts; see docs/atlas.md.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cache

import httpx
import numpy as np

from . import vocab
from .facets import read
from .match import OTHER_TAKE, TAKES, WEIGHTS, Matcher, Request, bare, contains
from .models import Ask, Candidate, Facets, Track, norm
from .names import tokens
from .songsets import WORKS, kind
from .wording import schools

_ESTIMATE = -0.6
_TOP = 4000
_TOGETHER, _UNLIKE, _CORE, _ROUNDS = 5.0, 0.4, 15, 3
_STAY = 0.5
_MOVEMENT = frozenset("""in no op the of for a and major minor sharp flat allegro andante adagio largo presto
moderato molto con non ma i ii iii iv v vi c d e f g b suite sonata concerto symphony piano string orchestra
violin""".split())


@dataclass
class Taste:
    """What the mix may know about a listener. The defaults describe a stranger.

    `affinity` takes a normalized artist name and gives 0 to 1. `songs` are their library and history, and
    `less` the feedback keys of songs they want less of.
    """

    known: Callable[[Track], bool] | None = None
    affinity: Callable[[str], float] | None = None
    songs: Sequence[Track] = ()
    less: frozenset[str] = frozenset()


@dataclass
class Pool:
    """Everything a mix can draw from, as parallel arrays: the atlas, then songs it doesn't have.

    `group` is the half of "X meets Y" a song belongs to, and `artists` has normalized names by owner.
    `estimate` turns one value per atlas song into values for the others.
    """

    matcher: Matcher
    parts: dict[str, np.ndarray]
    allowed: np.ndarray
    group: np.ndarray
    owner: np.ndarray
    sound: np.ndarray
    pop: np.ndarray
    extra: list[Track] = field(default_factory=list)
    artists: list[str] = field(default_factory=list)
    estimate: Callable[[np.ndarray], np.ndarray] | None = None

    def __post_init__(self) -> None:
        self.size = len(self.matcher.atlas)
        self.total = np.sum(list(self.parts.values()), axis=0)

    def find(self, t: Track) -> int | None:
        if (i := self.matcher.atlas.find(t)) is not None:
            return i
        return next((self.size + k for k, x in enumerate(self.extra) if x.key == t.key), None)

    def favor(self, tracks: Iterable[Track]) -> None:
        """Give songs of a mix that is being changed a head start, so the ones that still fit stay."""
        if here := [i for t in tracks if (i := self.find(t)) is not None]:
            self.parts["stay"] = np.zeros(len(self.total), dtype=np.float32)
            self.parts["stay"][here] = _STAY
            self.total = self.total + self.parts["stay"]

    def key(self, i: int) -> str:
        return self.matcher.atlas.key(i) if i < self.size else self.extra[i - self.size].key

    def track(self, i: int) -> Track:
        return self.matcher.atlas.track(i) if i < self.size else self.extra[i - self.size]

    def candidate(self, i: int) -> Candidate:
        a, j = self.matcher.atlas, int(self.owner[i])
        source = "atlas" if i < self.size else "catalog"
        return Candidate(self.track(i), sources={source}, score=float(self.total[i]),
                         artist_genres=list(a.artists[j].genres) if j < len(a.artists) else [],
                         features={k: float(x[i]) for k, x in self.parts.items() if abs(x[i]) > 1e-6})

    def title(self, i: int) -> tuple[str, ...]:
        return self.matcher.title(i if i < self.size else self.extra[i - self.size])

    def same_work(self, i: int, k: int) -> bool:
        songs = [x if x < self.size else self.extra[x - self.size] for x in (i, k)]
        return same_work(self.matcher, *songs, by_one=bool(self.owner[i] == self.owner[k]))


def same_work(m: Matcher, i: int | Track, k: int | Track, *, by_one: bool = False) -> bool:
    """The same song twice: by both duet partners, in a medley, or in another performance."""
    known = isinstance(i, int) and isinstance(k, int)
    one, other = sorted((m.title(i), m.title(k)), key=len)
    if by_one and len(one) > 1 and contains(other, one):
        return True
    together = known and abs(int(m.atlas.years[i]) - int(m.atlas.years[k])) <= 1
    if one and one == other and (len(one) > 1 or together):
        return True
    if one[:1] == other[:1] and m.plain(i) == m.plain(k) and not m.performers(i).isdisjoint(m.performers(k)):
        return True
    if known and m.classical[i] and m.classical[k]:
        both = set(one) & set(other) - _MOVEMENT
        return len(both) >= 2 and len(both) >= 0.5 * len(set(one) - _MOVEMENT)
    return False


@dataclass(frozen=True)
class Found:
    """A song from the library or the catalog.

    `part` says how an artist unknown to the atlas was found: "artist" if they're close to one the request
    names, and "genre" if they define the style asked for. `clean` means the catalog was asked for songs
    without explicit lyrics.
    """

    track: Track
    part: str = ""
    fit: float = 0.0
    clean: bool = False


def pool(matcher: Matcher, r: Request, taste: Taste, extra: Iterable[Found] = (), n: int = 25) -> Pool:
    """Score the atlas, and estimate songs it doesn't have from music close to them."""
    a, first = matcher.atlas, len(matcher.atlas.artists)
    parts, allowed, group = matcher.score(r, taste.affinity, n)
    extra, keeps = list(extra), title_limits(matcher, r)
    others = {norm(x.track.artist): x for x in extra if x.part}
    names = [*matcher.artist_keys, *(norm(g.name) for g in r.guests), *others]
    where = a.artist_index() | {names[j]: j for j in range(len(names) - 1, first - 1, -1)}
    guests = range(first, first + len(r.guests))
    added: dict[str, tuple[Found, int]] = {}
    for x in extra:
        key = norm(x.track.artist)
        if other := others.get(key):
            x = replace(x, part=other.part, fit=other.fit)
        free = x.part == "genre" or not r.atlas_only or r.halves and where.get(key) in {*r.artists, *guests}
        if (key in where and x.track.key not in added and free
                and a.find(x.track) is None and keeps(x.track)):
            added[x.track.key] = x, where[key]
    if not added:
        return Pool(matcher, parts, allowed, group, a.owner, a.sound, a.pop, artists=names)

    for name in ("artist", "genre", "certainty"):
        parts.setdefault(name, np.zeros(len(a), dtype=np.float32))
    rows, owner = [x for x, _ in added.values()], np.array([j for _, j in added.values()])
    average, own = _average(matcher, r, parts, rows, owner)
    rough = ~own & np.isin(owner, [*r.artists, *r.like, *guests])

    def fitting(side: Request) -> np.ndarray:
        fits = average(matcher.facts(side)) >= np.where(rough, 0.5, 0.9)
        fits &= average(matcher.usual(side)) >= 0.5
        return fits & (average(allowed) >= np.where(rough, 0.5, 0.6) * average(matcher.limits(side)))

    theirs = np.isin(owner, [*r.artists, *guests]) & r.halves
    fits = np.where(theirs, *map(fitting, r.sides())) if r.halves else fitting(r)
    fits |= [x.part == "genre" for x in rows]
    if r.clean:
        fits &= np.array([x.clean for x in rows]) | (average(~a.explicit) >= 0.9)
    estimate = {k: average(x) for k, x in parts.items()}
    for k in np.flatnonzero(owner >= first):
        part, fit = ("artist", 1.0) if owner[k] in guests else (rows[k].part, rows[k].fit)
        estimate[part][k] = fit * WEIGHTS[part]
    pop = np.array([min(1.0, (x.track.listeners or 0) / 1e6) for x in rows])
    estimate["certainty"] = np.full(len(rows), _ESTIMATE)
    estimate["popularity"] = estimate["popularity"] + matcher.popularity(r) * (pop - average(a.pop))
    sound = np.stack([average(a.sound[:, c]) for c in range(3)], axis=1)
    allowed = np.concatenate([allowed, fits])
    if any(x.part == "genre" for x in rows):
        fit = np.concatenate([parts["genre"], estimate["genre"]]) >= 0.7 * WEIGHTS["genre"]
        if (allowed & fit).sum() >= 2 * n:
            allowed &= fit
    return Pool(matcher, {k: np.concatenate([parts[k], estimate[k]]) for k in parts}, allowed,
                np.concatenate([group, np.where(theirs, 0, int(r.halves))]), np.concatenate([a.owner, owner]),
                np.concatenate([a.sound, sound]), np.concatenate([a.pop, pop]),
                [x.track for x in rows], names, average)


def _average(matcher: Matcher, r: Request, parts: dict[str, np.ndarray], rows: list[Found],
             owner: np.ndarray) -> tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]:
    """A function that averages a column over the atlas's songs most like each song it doesn't have.

    Those are by the same artist where the second result is true, and by artists close to it elsewhere.
    A holiday song says nothing about an artist's other songs, so the two are kept apart.
    """
    a = matcher.atlas
    side = 2 * owner + np.array([r.seasonal and matcher.seasonal(x.track.name) for x in rows])
    sides = 2 * a.owner + a.holiday
    size = 2 * max(len(a.artists), int(owner.max()) + 1)
    count = np.bincount(sides, minlength=size)[side]
    close = {at: _close(matcher, r, parts, at // 2, rows[k].part, seasonal=bool(at % 2))
             for at, k in {int(side[k]): k for k in np.flatnonzero(count == 0)}.items()}

    def average(x: np.ndarray) -> np.ndarray:
        mean = np.bincount(sides, weights=x, minlength=size)[side] / np.maximum(count, 1)
        for at, songs in close.items():
            mean[side == at] = x[songs].mean()
        return mean

    return average, count > 0


def _close(matcher: Matcher, r: Request, parts: dict[str, np.ndarray], j: int, part: str, *,
           seasonal: bool) -> np.ndarray:
    """The atlas's songs by artists close to one it has no such songs by. `part` is as in `Found`."""
    a, first = matcher.atlas, len(matcher.atlas.artists)
    if j < first:
        near = matcher.neighbors(j)[a.owner] >= 0.5
    elif j < first + len(r.guests):
        near = np.isin(a.owner, list(r.guests[j - first].near))
    else:
        fit = parts.get(part, np.zeros(len(a)))[:len(a)]
        near = fit >= max(0.3 * WEIGHTS[part], 0.8 * min(WEIGHTS[part], float(fit.max())))
    same = a.holiday == seasonal
    return next(x for x in (near & same, same, ~same) if x.any())


def title_limits(matcher: Matcher, r: Request) -> Callable[[Track], bool]:
    """`Matcher.limits` for a song the atlas doesn't have, as far as its title and artist can tell."""
    f, (names, telling) = r.facets, matcher.left_out(r)
    titled = [*filter(None, map(tokens, f.titled))]
    compared = [(matcher.title(x), matcher.performers(x)) for x in (*r.songs, *r.missing)]
    originals = matcher.originals(f.covers)

    def keeps(t: Track) -> bool:
        if not r.seasonal and matcher.seasonal(t.name) or matcher.avoids(f, t):
            return False
        if f.take and not (TAKES[f.take].search(t.name) and (not f.covers or bare(t.name) in originals)):
            return False
        if f.take in (None, "duet", "collab") and OTHER_TAKE.search(t.name):
            return False
        if any(x not in TAKES or TAKES[x].search(t.name) for x in f.avoid_takes):
            return False
        if not (names or titled or compared):
            return True
        title, who = tokens(t.name), matcher.performers(t)
        return (who.isdisjoint(names) and not any(contains(title, x) for x in telling)
                and all(contains(title, x) for x in titled)
                and not any(title[:len(x)] == x and who & by for x, by in compared))

    return keeps


def build(matcher: Matcher, r: Request, n: int, discovery: float = 1.0, taste: Taste | None = None, *,
          catalog=None, pinned: Iterable[Track] = (), exclude: Iterable[str] = (),
          stay: Iterable[Track] = (), loose: int = 0) -> list[Candidate]:
    """The final ordered mix. Returns fewer than `n` songs rather than padding with bad ones.

    `catalog` is only asked about artists in the request, when the atlas has too few songs by them
    or too few artists like them. `stay` lists songs of a mix that is being changed: the ones that still
    fit get a head start. `loose` gives a shortlist to choose that many songs from: best first, more per
    artist.
    """
    if n <= 0:
        return []
    taste, pinned = taste or Taste(), list(pinned)
    extra = [Found(t) for t in (*taste.songs, *pinned) if t.key]
    songs = pool(matcher, r, taste, extra, n)
    if catalog is not None and not r.facets.take:
        need = loose or n
        found = _more_by(songs, r, need + len(pinned), catalog)
        found += [*_more_like(songs, r, need, catalog), *_more_of_style(songs, r, need, catalog)]
        if found:
            extra += found
            songs = pool(matcher, r, taste, extra, n)
    stay = list(stay)
    if r.facets.arc and not loose and n >= 3:
        return _in_stages(matcher, r, n, discovery, taste, extra, pinned, set(exclude), stay)
    songs.favor(stay)
    choose = _pick if loose else _choose
    picks = choose(songs, r, n, _new(n, discovery), discovery, taste, pinned, set(exclude))
    return [songs.candidate(i) for i in (picks if loose else _order(songs, picks, r))]


def _new(n: int, discovery: float) -> int:
    """How many of the first `n` songs are new to the listener."""
    return math.floor(n * discovery + 0.5)


def _in_stages(matcher: Matcher, r: Request, n: int, discovery: float, taste: Taste, extra: list[Found],
               pinned: list[Track], exclude: set[str], stay: list[Track]) -> list[Candidate]:
    """A mix that builds up or winds down: songs for its start, then its middle, then its end."""
    out: list[Candidate] = []
    last: list[int] = []
    for k, facets in enumerate(stages := _stages(r.facets)):
        here = replace(r, facets=facets)
        songs = pool(matcher, here, taste, extra, n)
        songs.favor(stay)
        done, upto = (n * x // len(stages) for x in (k, k + 1))
        picks = _choose(songs, here, upto - done, _new(upto, discovery) - _new(done, discovery), discovery,
                        taste, [*pinned, *(c.track for c in out)], exclude)
        order = _order(songs, picks, here, last)
        out += [songs.candidate(i) for i in order]
        last = [int(songs.owner[i]) for i in order[-1:]] or last
    return out


def _stages(f: Facets) -> list[Facets]:
    """What the parts of a mix with an arc are for. The moods asked for go to the part they suit best."""
    cues = {c: weight for c, weight in f.cues.items() if weight >= 0.5}
    spans = {c: vocab.CUES[c].energy or (4.0, 7.0) for c in cues}
    low = min((span[0] for span in spans.values()), default=2.0)
    high = max((span[1] for span in spans.values()), default=8.5)
    if low + high >= 10:
        low = min(low, high - 4)
    else:
        high = max(high, low + 4)

    def side(name: str, loud: bool) -> dict[str, float]:
        return {c: w for c, w in cues.items() if (sum(spans[c]) >= 10) == loud} or cues or {name: 1.0}

    third = (high - low) / 3
    parts = [replace(f, cues=side("calm", False), energy=(low, low + third)),
             replace(f, cues=cues or {"uplifting": 1.0}, energy=(low + third, high - third)),
             replace(f, cues=side("energetic", True), energy=(high - third, high))]
    return parts if f.arc == "build" else parts[::-1]


def _ask(lookup: Callable[..., list], *args, **options) -> list:
    """A catalog answer, or nothing. The atlas can still fill most mixes."""
    try:
        return lookup(*args, **options)
    except (httpx.HTTPError, OSError, RuntimeError, ValueError, KeyError, TypeError):
        return []


def _songs_by(catalog, artists: list[tuple[str, int | None]], r: Request) -> list[list[Track]]:
    """Each artist's best-known songs, a few artists at a time. The client keeps to the catalog's pace."""
    def look(artist: tuple[str, int | None]) -> list[Track]:
        rows = _ask(catalog.artist_songs, *artist, clean=r.clean, seasonal=r.seasonal)
        return [replace(t, artist=artist[0]) for t in rows]

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="remi-catalog") as workers:
        return list(workers.map(look, artists))


def _more_by(songs: Pool, r: Request, n: int, catalog) -> list[Found]:
    """Songs by the artists a request names, when the atlas has too few that fit."""
    atlas = songs.matcher.atlas
    own = [*r.artists, *range(len(atlas.artists), len(atlas.artists) + len(r.guests))]
    if not own or r.atlas_only and not r.halves or not hasattr(catalog, "artist_songs"):
        return []
    acts = dict.fromkeys(atlas.leader.get(j, j) for j in own)
    have = Counter(atlas.leader.get(j, j) for j in songs.owner[songs.allowed].tolist())
    wanted: list[tuple[str, int | None]] = []
    for j in [j for j in acts if have[j] < math.ceil(1.5 * n / len(acts))][:5]:
        rows = [atlas.artists[k] for k in (j, *atlas.bands.get(j, ())) if k < len(atlas.artists)]
        known = max(rows, key=lambda a: a.fans, default=None)
        wanted.append((known.name, known.id) if known else (r.guests[j - len(atlas.artists)].name, None))
    return [Found(t, clean=r.clean) for rows in _songs_by(catalog, wanted, r) for t in rows]


def _usable(songs: Pool, r: Request, part: str, least: float = 0.9) -> bool:
    """Whether songs by artists looked up for a part of the request can keep its limits.

    Only their artist is known, so the atlas's songs closest to that part have to tell.
    """
    close = _close(songs.matcher, r, songs.parts, len(songs.artists), part, seasonal=r.seasonal)
    return bool(songs.matcher.facts(r)[close].mean() >= least)


def _suits(songs: Pool, r: Request, ask: Ask) -> bool:
    """Whether songs by the artists who define a style can keep the limits.

    A style has its own years and language, and is mostly sung or mostly played, so there it's enough when
    most of it fits. Who sings and how long songs are differs from artist to artist.
    """
    f, era, years = r.facets, ask.era or r.facets.era, schools()[ask.style].years
    named = _names(ask.style)
    dated = bool(era) and (era in [x.era for x in named] or bool(years) and _overlap(years, era) >= 0.5)
    if f.sets or ask.era and not dated:
        return False
    style = replace(f, era=None if dated else f.era, acoustic=False,
                    languages=[] if f.languages in [x.languages for x in named] else f.languages,
                    vocals=None if f.vocals in [x.vocals for x in named] else f.vocals)
    each = replace(style, era=None, languages=[], avoid_languages=[],
                   vocals=None if style.vocals == "i" else style.vocals)
    return (_usable(songs, replace(r, facets=style), "genre", 0.5)
            and _usable(songs, replace(r, facets=each), "genre"))


@cache
def _names(style: str) -> list[Facets]:
    """What each name of a style asks for. Its artists are known to answer that, as in "old russian songs"."""
    return [read(name)[0] for name, school in schools().items() if school.name == style]


def _overlap(one: tuple[int, int], other: tuple[int, int]) -> float:
    """How far two periods coincide, up to 1. The sixties are only the end of doo-wop's years."""
    shared = min(one[1], other[1]) - max(one[0], other[0]) + 1
    return 2 * shared / (one[1] - one[0] + other[1] - other[0] + 2)


def _more_like(songs: Pool, r: Request, n: int, catalog) -> list[Found]:
    """Songs by artists related to the ones a request compares to, when the atlas knows too few of them."""
    atlas = songs.matcher.atlas
    compared = [atlas.artists[j].name for j in r.like] + [g.name for g in r.guests if g.like]
    compared += [atlas.artists[int(atlas.owner[i])].name for i in r.songs]
    if not compared or r.atlas_only or not hasattr(catalog, "related"):
        return []
    close = songs.parts.get("artist", np.zeros(len(songs.owner))) >= 0.3 * WEIGHTS["artist"]
    if len(set(songs.owner[close & songs.allowed].tolist())) >= n or not _usable(songs, r, "artist"):
        return []
    related: dict[str, tuple[int | None, float]] = {}
    for name in compared[:3]:
        for rank, (other, key) in enumerate(_ask(catalog.related, name)):
            if songs.matcher.artist(other) is None and norm(other) not in r.banned:
                related.setdefault(other, (key, 0.95 - 0.025 * rank))
    nearest = sorted(related.items(), key=lambda x: -x[1][1])[:min(n, 12)]
    rows = _songs_by(catalog, [(name, key) for name, (key, _) in nearest], r)
    return [Found(t, "artist", closeness, r.clean)
            for (_, (_, closeness)), songs in zip(nearest, rows, strict=True) for t in songs[:10]]


def _more_of_style(songs: Pool, r: Request, n: int, catalog) -> list[Found]:
    """Songs by the artists who define a niche style, when the atlas has too few of them."""
    asks = [ask for ask in r.facets.asks if ask.style and not ask.also]
    if not asks or not hasattr(catalog, "artist_songs"):
        return []
    strong = songs.allowed & (songs.parts["genre"] >= 0.7 * WEIGHTS["genre"])
    if len(set(songs.owner[strong].tolist())) >= max(n, 15):
        return []
    find, found = songs.matcher.artist, []
    for ask in asks:
        if not _suits(songs, r, ask):
            continue
        artists = schools()[ask.style].artists
        missing = [(x, None) for x in artists if find(x) is None and norm(x) not in r.banned]
        for rank, rows in enumerate(_songs_by(catalog, missing[:min(n, 12)], r)):
            found += [Found(t, "genre", 1.0 - 0.02 * rank, r.clean) for t in rows[:8]]
    return found


def _named(songs: Pool, r: Request, *, like: bool = False) -> set[int]:
    """The artists a request wants to hear, or with `like`, wants to hear others like."""
    first = len(songs.matcher.atlas.artists)
    return {*(r.like if like else r.artists), *(first + k for k, g in enumerate(r.guests) if g.like == like)}


def _choose(songs: Pool, r: Request, n: int, new: int, discovery: float, taste: Taste, pinned: list[Track],
            exclude: set[str]) -> list[int]:
    """The best songs that also go together: what the best ones have in common counts for the others.

    One odd song spoils a mix more than its own score shows. In a blend, each half has its own sound.
    """
    def pick() -> list[int]:
        return _pick(songs, r, n, new, discovery, taste, pinned, exclude)

    matcher, alone, picks = songs.matcher, songs.total, pick()
    kept = [i for t in pinned if (i := matcher.atlas.find(t)) is not None]
    rows = np.arange(songs.size)
    if not songs.estimate:
        rows = np.argsort(-np.where(songs.allowed, alone, -np.inf))[:_TOP]
    for _ in range(0 if r.essentials else _ROUNDS):
        alike, before = np.zeros(len(alone), dtype=np.float32), picks
        mine = [i for i in (*kept, *picks) if i < songs.size]
        for g in {int(songs.group[i]) for i in mine}:
            half = [i for i in mine if songs.group[i] == g][:_CORE]
            if len(half) > 2:
                near = np.zeros(songs.size, dtype=np.float32)
                near[rows] = matcher.similar(matcher.profile(np.array(half)), rows)
                if songs.estimate:
                    near = np.append(near, songs.estimate(near))
                alike = np.where(songs.group == g, near - _UNLIKE, alike)
        songs.parts["together"] = _TOGETHER * alike
        songs.total = alone + songs.parts["together"]
        picks = pick()
        if set(picks) == set(before):
            break
    return picks


def _pick(songs: Pool, r: Request, n: int, new: int, discovery: float, taste: Taste, pinned: list[Track],
          exclude: set[str]) -> list[int]:
    """The best `n` songs, `new` of them new to the listener, that also make a varied mix."""
    a = songs.matcher.atlas
    own, like = _named(songs, r), _named(songs, r, like=True)
    only = bool(own) and not like and not r.songs and not r.halves and not r.facets.company
    score = np.where(songs.allowed, songs.total, -np.inf)
    if own:
        score = score + 100.0 * np.isin(songs.owner, list(own)) * only
    ranked = np.argsort(-score, kind="stable")[:_TOP]
    ranked = [int(i) for i in ranked if np.isfinite(score[i])]
    whole = n + len(pinned)
    most = r.facets.per_artist or whole
    cap = min(most, max(1, round(n / 10)) if n < 20 else 2 + n // 40)
    near = like | {int(a.owner[i]) for i in r.songs}
    acts = len({a.leader.get(j, j) for j in own})
    halves = int(songs.group.max()) + 1
    part = 1.0 if only else r.facets.company or 0.7
    if r.halves:
        part = min(2 / 3, r.facets.beside * acts / (acts + halves - 1))
    share = math.ceil(whole * part / acts) if own else 0
    rest = whole - share * acts
    cap_near = min(most, max(1, round(rest * (0.25 / len(like) if like else 0.1))))
    works = {i for s in r.facets.sets if kind(s) in WORKS and not r.facets.per_artist
             for i in songs.matcher.listed(s).tolist()}
    room = Counter({g: math.ceil(n / halves) for g in range(halves)})
    if r.halves:
        room = Counter({g: math.ceil(n * (1 - part) / (halves - 1)) for g in range(1, halves)})
        room[0] = round(n * part)
    seen, used = {t.key for t in pinned}, Counter(norm(t.artist) for t in pinned)
    outside = {t.key: songs.size + k for k, t in enumerate(songs.extra)}
    kept = [i for t in pinned if (i := a.find(t)) is not None or (i := outside.get(t.key)) is not None]
    quota = {True: n - new, False: new}
    fitting = np.sort(songs.total[songs.allowed])[::-1][:max(300, 12 * n)]
    floor = float(fitting[-1]) - 1.0 if len(fitting) else 0.0
    picks: list[int] = []
    albums: Counter[int] = Counter()
    titles = Counter(songs.title(i) for i in kept)
    per_album = max(2, math.ceil(0.3 * share))
    key, track = cache(songs.key), cache(songs.track)

    def act(j: int) -> str:
        return songs.artists[a.leader.get(j, j)]

    def usual(j: int) -> int:
        return share if j in own else cap_near if j in near else 0

    def at_most(j: int, usual: int) -> int:
        return usual if j in own else min(most, usual)

    def take(rows: list[int], limit: Callable[[int], int], *, strict: bool = False, fill: bool = False,
             again: bool = False, spread: bool = False) -> None:
        for i in rows:
            if len(picks) >= n:
                return
            j = int(songs.owner[i])
            if used[act(j)] >= limit(j) and i not in works:
                continue
            album = int(a.albums[i]) if i < songs.size and i not in works else -i
            if spread and albums[album] >= per_album:
                continue
            if key(i) in seen or (key(i) in exclude) != again or strict and room[int(songs.group[i])] <= 0:
                continue
            if taste.less and track(i).feedback_key in taste.less:
                continue
            known = bool(taste.known and taste.known(track(i)))
            if not fill and quota[known] <= 0:
                continue
            if known and 0 < discovery and j not in own and songs.total[i] < floor:
                continue
            if not r.facets.titled and (
                    titles[songs.title(i)] >= 2 or any(songs.same_work(i, k) for k in (*kept, *picks))):
                continue
            picks.append(i)
            titles[songs.title(i)] += 1
            seen.add(key(i))
            albums[album] += 1
            used[act(j)] += 1
            room[int(songs.group[i])] -= 1
            quota[known] -= 1

    sides = (False, True) if 0 < discovery < 1 else (False,)
    theirs = [i for i in ranked if int(songs.owner[i]) in own]
    for fill in sides if only else (False,):
        for turn in range(1, (whole if only else share) + 1):
            take(theirs, lambda j, turn=turn: turn, fill=fill, spread=True)
    take(ranked, lambda j: usual(j) or cap, strict=True)
    for fill in sides:
        for loose in (1, 3, whole):
            take(ranked, lambda j, loose=loose: at_most(j, max(usual(j), cap * loose)), fill=fill)
    take(ranked, lambda j: at_most(j, whole), fill=sides[-1], again=True)
    return picks


def _order(songs: Pool, picks: list[int], r: Request, before: Sequence[int] = ()) -> list[int]:
    """Open with a strong, recognizable match, then move between neighbors in energy and mood.

    `before` is whose song comes right before these.
    """
    sound, owner, total, own = songs.sound, songs.owner, songs.total, _named(songs, r)
    if arc := r.facets.arc:
        rising = sorted(picks, key=lambda i: (sound[i, 0], sound[i, 2]), reverse=arc == "fade")
        return separate(owner, rising, before)
    if len(picks) < 3:
        return picks
    low, spread = float(total[picks].min()), max(1e-6, float(np.ptp(total[picks])))

    def opening(i: int) -> float:
        return (total[i] - low) / spread + 0.8 * float(songs.pop[i]) + 5.0 * (int(owner[i]) in own)

    first = max(picks, key=opening)
    left = [i for i in picks if i != first]
    order = [first]
    while left:
        here = order[-1]

        def cost(i: int, here: int = here) -> float:
            step = np.abs(sound[i] - sound[here]) @ np.array([1.0, 0.6, 0.4])
            same = 6.0 if owner[i] == owner[here] else 0.0
            recent = 2.0 if len(order) > 1 and owner[i] == owner[order[-2]] else 0.0
            return float(step) + same + recent - 0.8 * (total[i] - low) / spread

        best = min(left, key=cost)
        left.remove(best)
        order.append(best)
    return separate(owner, order)


def in_place(mix: list[Candidate], before: Sequence[Track]) -> list[Candidate]:
    """A changed mix in the order it had `before`, if most of its songs stayed. New ones fill the gaps."""
    new = {c.track.key: c for c in mix}
    places = [new.pop(t.key, None) for t in before]
    if 2 * len(new) > len(mix):
        return mix
    rest = iter(new.values())
    order = [*filter(None, [c or next(rest, None) for c in places]), *rest]
    artists = [norm(c.track.artist) for c in order]
    return [order[k] for k in separate(artists, list(range(len(order))))]


def separate(owner: Sequence, order: list[int], before: Sequence = ()) -> list[int]:
    """No artist twice in a row when another order is possible. `before` may name the artist before these."""
    left, songs, done = list(order), Counter(owner[i] for i in order), []
    while left:
        last = owner[done[-1]] if done else next(iter(before), None)
        most = max(songs, key=songs.__getitem__)
        must = most != last and 2 * songs[most] > len(left)
        turn = (i for i in left if (owner[i] == most if must else owner[i] != last))
        done.append(next(turn, left[0]))
        left.remove(done[-1])
        songs[owner[done[-1]]] -= 1
    return done
