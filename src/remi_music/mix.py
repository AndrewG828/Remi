"""Turn scored songs into a playlist: Discovery, variety, named artists and running order."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace

import httpx
import numpy as np

from . import vocab
from .match import WEIGHTS, Matcher, Request
from .models import Candidate, Track, norm
from .names import tokens

# Songs known only by their artist are estimates, so a described song wins a close call.
_ESTIMATE = -0.6
_TOP = 4000  # nobody asks for more, and the tail never fits
_OTHER_TAKE = re.compile(r"\b(?:live|remix(?:ed)?|cover|tribute|demo|medley|karaoke|instrumental|sped up|"
                         r"slowed|reverb|acapella|a cappella|8d audio|nightcore|commentary|interlude|"
                         r"skit)\b", re.I)
# Words any classical title may share with another piece.
_MOVEMENT = frozenset("""in no op the of for a and major minor sharp flat allegro andante adagio largo presto
moderato molto con non ma i ii iii iv v vi c d e f g b suite sonata concerto symphony piano string orchestra
violin""".split())


@dataclass
class Taste:
    """What the mix may know about a listener. The defaults describe a stranger."""

    known: Callable[[Track], bool] | None = None
    affinity: Callable[[str], float] | None = None  # normalized artist name -> 0 to 1
    songs: Sequence[Track] = ()  # their library and history
    less: frozenset[str] = frozenset()  # feedback keys of songs they want less of


@dataclass
class Pool:
    """Everything a mix can draw from, as parallel arrays: the atlas, then songs it doesn't have."""

    matcher: Matcher
    parts: dict[str, np.ndarray]
    allowed: np.ndarray
    group: np.ndarray  # which half of "X meets Y" a song belongs to
    owner: np.ndarray
    sound: np.ndarray
    pop: np.ndarray
    extra: list[Track] = field(default_factory=list)
    artists: list[str] = field(default_factory=list)  # normalized names by owner

    def __post_init__(self) -> None:
        self.size = len(self.matcher.atlas)
        self.total = np.sum(list(self.parts.values()), axis=0)

    def key(self, i: int) -> str:
        return self.matcher.atlas.key(i) if i < self.size else self.extra[i - self.size].key

    def track(self, i: int) -> Track:
        return self.matcher.atlas.track(i) if i < self.size else self.extra[i - self.size]

    def title(self, i: int) -> tuple[str, ...]:
        return self.matcher.titles[i] if i < self.size else tokens(self.extra[i - self.size].name)

    def candidate(self, i: int) -> Candidate:
        a, j = self.matcher.atlas, int(self.owner[i])
        source = "atlas" if i < self.size else "catalog"
        return Candidate(self.track(i), sources={source}, score=float(self.total[i]),
                         artist_genres=list(a.artists[j].genres) if j < len(a.artists) else [],
                         features={k: float(x[i]) for k, x in self.parts.items() if abs(x[i]) > 1e-6})

    def same_work(self, i: int, k: int) -> bool:
        """The same song twice: by both duet partners, in a medley, or in another performance."""
        a = self.matcher.atlas
        one, other = sorted((self.title(i), self.title(k)), key=len)
        if self.owner[i] == self.owner[k] and len(one) > 1 and any(
                other[x:x + len(one)] == one for x in range(len(other) - len(one) + 1)):
            return True
        if max(i, k) >= self.size:
            return one == other and len(one) > 2
        if one == other and one:
            names = [{norm(c) for c in a.credits[x]} | {self.artists[self.owner[x]]} for x in (i, k)]
            return bool(names[0] & names[1]) or abs(int(a.years[i]) - int(a.years[k])) <= 1 or len(one) > 2
        if self.matcher.classical[i] and self.matcher.classical[k]:
            both = set(one) & set(other) - _MOVEMENT
            return len(both) >= 2 and len(both) >= 0.5 * len(set(one) - _MOVEMENT)
        return False


def pool(matcher: Matcher, r: Request, taste: Taste, extra: Iterable[Track] = (),
         others: dict[str, float] | None = None) -> Pool:
    """Score the atlas, and estimate songs it doesn't have from music close to them.

    `others` are artists it doesn't have either, with how close each is to the request.
    """
    a = matcher.atlas
    parts, allowed, group = matcher.score(r, taste.affinity)
    others = others or {}
    names = [*matcher.artist_keys, *(norm(g.name) for g in r.guests), *(norm(x) for x in others)]
    where = {name: j for j, name in reversed(list(enumerate(names)))} | a.artist_index()
    seasonal = _seasonal(r)
    added: dict[str, tuple[Track, int]] = {}
    for t in extra:
        j = where.get(norm(t.artist))
        if (j is not None and t.key not in added and a.find(t) is None and not _OTHER_TAKE.search(t.name)
                and (seasonal or not vocab.SEASONAL.search(t.name))):
            added[t.key] = t, j
    rows = list(added.values())
    if not rows:
        return Pool(matcher, parts, allowed, group, a.owner, a.sound, a.pop, artists=names)

    parts.setdefault("artist", np.zeros(len(a), dtype=np.float32))
    owner = np.array([j for _, j in rows])
    at = np.where(owner < len(a.artists), owner, 0)
    count = np.maximum(np.bincount(a.owner, minlength=len(a.artists)), 1)

    def average(x: np.ndarray) -> np.ndarray:
        return (np.bincount(a.owner, weights=x, minlength=len(a.artists)) / count)[at]

    fits = average(allowed.astype(float)) >= 0.6
    estimate = {k: average(x) for k, x in parts.items()}
    sound = np.stack([average(a.sound[:, c]) for c in range(3)], axis=1)
    for j in {j for j in owner.tolist() if j >= len(a.artists)}:  # stands on the artists close to it
        k, guest = owner == j, j - len(a.artists)
        if guest < len(r.guests):
            near, closeness = np.isin(a.owner, list(r.guests[guest].near)), 1.0
        else:
            near = parts["artist"] >= 0.3 * WEIGHTS["artist"]
            closeness = list(others.values())[guest - len(r.guests)]
        fits[k] = not near.any() or allowed[near].mean() >= 0.5
        for name, x in parts.items():
            estimate[name][k] = x[near].mean() if near.any() else 0.0
        estimate["artist"][k] = closeness * WEIGHTS["artist"]
        sound[k] = a.sound[near].mean(axis=0) if near.any() else 5.0
    pop = np.array([min(1.0, (t.listeners or 0) / 1e6) for t, _ in rows])
    estimate["certainty"] = np.full(len(rows), _ESTIMATE)
    estimate["popularity"] = estimate["popularity"] + matcher.popularity(r) * (pop - average(a.pop))
    return Pool(matcher, {k: np.concatenate([parts[k], estimate[k]]) for k in parts},
                np.concatenate([allowed, fits]),
                np.concatenate([group, np.zeros(len(rows), dtype=int)]), np.concatenate([a.owner, owner]),
                np.concatenate([a.sound, sound]), np.concatenate([a.pop, pop]), [t for t, _ in rows], names)


def _seasonal(r: Request) -> bool:
    return bool({"holiday", "halloween"} & {*r.facets.cues, *r.facets.genres})


def build(matcher: Matcher, r: Request, n: int, discovery: float = 1.0, taste: Taste | None = None, *,
          catalog=None, pinned: Iterable[Track] = (),
          exclude: Iterable[str] = ()) -> list[Candidate]:
    """The final ordered mix. Returns fewer than `n` songs rather than padding with bad ones.

    `catalog` is only asked about artists in the request, when the atlas has too few songs by them
    or too few artists like them.
    """
    if n <= 0:
        return []
    taste = taste or Taste()
    extra = [t for t in taste.songs if t.key]
    songs = pool(matcher, r, taste, extra)
    found = catalog is not None and [*_more_by(songs, r, n, catalog), *_more_like(songs, r, n, catalog)]
    if found:
        others = {t.artist: closeness for t, closeness in found if closeness}
        songs = pool(matcher, r, taste, [*extra, *(t for t, _ in found)], others)
    picks = _pick(songs, r, n, discovery, taste, list(pinned), set(exclude))
    return [songs.candidate(i) for i in _order(songs, picks, r)]


def _ask(lookup: Callable[..., list], *args, **options) -> list:
    """A catalog answer, or nothing. The atlas can still fill most mixes."""
    try:
        return lookup(*args, **options)
    except (httpx.HTTPError, OSError, RuntimeError, ValueError, KeyError, TypeError):
        return []


def _more_by(songs: Pool, r: Request, n: int, catalog) -> list[tuple[Track, float]]:
    """Songs by the artists a request names, when the atlas has too few that fit."""
    atlas = songs.matcher.atlas
    own = [*r.artists, *range(len(atlas.artists), len(atlas.artists) + len(r.guests))]
    if not own or not hasattr(catalog, "artist_songs"):
        return []
    have, found = Counter(songs.owner[songs.allowed].tolist()), []
    for j in [j for j in own if have[j] < math.ceil(1.5 * n / len(own))][:5]:
        known = atlas.artists[j] if j < len(atlas.artists) else None
        name = known.name if known else r.guests[j - len(atlas.artists)].name
        rows = _ask(catalog.artist_songs, name, known.id if known else None, clean=r.facets.clean,
                    seasonal=_seasonal(r))
        found += [(replace(t, artist=name), 0.0) for t in rows]
    return found


def _more_like(songs: Pool, r: Request, n: int, catalog) -> list[tuple[Track, float]]:
    """Songs by artists related to the ones a request compares to, when the atlas knows too few of them."""
    atlas = songs.matcher.atlas
    compared = [atlas.artists[j].name for j in r.like] + [g.name for g in r.guests if g.like]
    compared += [atlas.artists[int(atlas.owner[i])].name for i in r.songs]
    if not compared or not hasattr(catalog, "related"):
        return []
    close = songs.parts.get("artist", np.zeros(len(songs.owner))) >= 0.3 * WEIGHTS["artist"]
    if len(set(songs.owner[close & songs.allowed].tolist())) >= n:
        return []
    related: dict[str, tuple[int | None, float]] = {}
    for name in compared[:3]:
        for rank, (other, key) in enumerate(_ask(catalog.related, name)):
            if songs.matcher.names.find(other) is None:
                related.setdefault(other, (key, 0.95 - 0.025 * rank))
    nearest = sorted(related.items(), key=lambda x: -x[1][1])[:min(n, 12)]
    return [(replace(t, artist=name), closeness) for name, (key, closeness) in nearest
            for t in _ask(catalog.artist_songs, name, key, clean=r.facets.clean, seasonal=_seasonal(r))[:10]]


def _pick(songs: Pool, r: Request, n: int, discovery: float, taste: Taste, pinned: list[Track],
          exclude: set[str]) -> list[int]:
    a = songs.matcher.atlas
    # "X for a run" and "a mix of X and Y" mean those artists. "Like X" is mostly other artists.
    own = {*r.artists, *(len(a.artists) + k for k, g in enumerate(r.guests) if not g.like)}
    like = {*r.like, *(len(a.artists) + k for k, g in enumerate(r.guests) if g.like)}
    only = bool(own) and not like and not r.songs
    score = np.where(songs.allowed, songs.total, -np.inf)
    if own:
        score = score + 100.0 * np.isin(songs.owner, list(own)) * only
    ranked = np.argsort(-score, kind="stable")[:_TOP]
    ranked = [int(i) for i in ranked if np.isfinite(score[i])]
    cap = max(1, round(n / 10)) if n < 20 else 2 + n // 40
    near = like | {int(a.owner[i]) for i in r.songs}
    cap_near = max(1, round(n * (0.25 if like else 0.1)))
    share = math.ceil(n * (1.0 if only else 0.7) / len(own)) if own else 0
    halves = int(songs.group.max()) + 1
    room = Counter({g: math.ceil(n / halves) for g in range(halves)})
    seen, used = {t.key for t in pinned}, Counter(norm(t.artist) for t in pinned)
    want_new = math.floor(n * discovery + 0.5)
    quota = {True: n - want_new, False: want_new}  # keyed by "already known"
    # Something familiar still has to suit the request.
    fitting = np.sort(songs.total[songs.allowed])[::-1][:max(300, 12 * n)]
    floor = float(fitting[-1]) - 1.0 if len(fitting) else 0.0
    picks: list[int] = []

    def usual(j: int) -> int:
        return share if j in own else cap_near if j in near else 0

    def take(limit: Callable[[int], int], *, strict: bool = False, fill: bool = False,
             again: bool = False) -> None:
        for i in ranked:
            if len(picks) >= n:
                return
            j, key = int(songs.owner[i]), songs.key(i)
            if key in seen or used[songs.artists[j]] >= limit(j) or strict and room[int(songs.group[i])] <= 0:
                continue
            if (key in exclude) != again:
                continue
            track = songs.track(i)
            if track.feedback_key in taste.less:
                continue
            known = bool(taste.known and taste.known(track))
            if not fill and quota[known] <= 0:
                continue
            if known and 0 < discovery and j not in own and songs.total[i] < floor:
                continue
            if any(songs.same_work(i, k) for k in picks):
                continue
            picks.append(i)
            seen.add(key)
            used[songs.artists[j]] += 1
            room[int(songs.group[i])] -= 1
            quota[known] -= 1

    fill = 0 < discovery < 1
    if own:  # an even split first, then whoever has more songs that fit
        take(lambda j: share if j in own else 0)
        if only:
            take(lambda j: n if j in own else 0, fill=fill)
    take(lambda j: usual(j) or cap, strict=True)
    for loose in (1, 3, n):
        take(lambda j, loose=loose: max(usual(j), cap * loose))
    if fill:  # too few songs on one side of the Discovery split
        for loose in (1, 3):
            take(lambda j, loose=loose: max(usual(j), cap * loose), fill=True)
    # Songs just refreshed away come back only when nothing else is left.
    take(lambda j: n, fill=fill, again=True)
    return picks


def _order(songs: Pool, picks: list[int], r: Request) -> list[int]:
    """Open with a strong, recognizable match, then move between neighbors in energy and mood."""
    if len(picks) < 3:
        return picks
    sound, owner, total = songs.sound, songs.owner, songs.total
    if arc := r.facets.arc:
        rising = sorted(picks, key=lambda i: (sound[i, 0], sound[i, 2]), reverse=arc == "fade")
        return _separate(owner, rising)
    low, spread = float(total[picks].min()), max(1e-6, float(np.ptp(total[picks])))

    def opening(i: int) -> float:
        return (total[i] - low) / spread + 0.8 * float(songs.pop[i]) + 5.0 * (int(owner[i]) in r.artists)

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
    return _separate(owner, order)


def _separate(owner: np.ndarray, order: list[int]) -> list[int]:
    """No artist twice in a row when another order is possible."""
    def repeats(rows: list[int]) -> int:
        return sum(owner[x] == owner[y] for x, y in zip(rows, rows[1:], strict=False))

    for k in range(1, len(order)):
        if owner[order[k]] != owner[order[k - 1]]:
            continue
        for m in [*range(k + 1, len(order)), *range(k - 2, 0, -1)]:
            if owner[order[m]] == owner[order[k]]:
                continue
            trial = order[:]
            trial[k], trial[m] = trial[m], trial[k]
            if repeats(trial) < repeats(order):
                order = trial
                break
    return order
