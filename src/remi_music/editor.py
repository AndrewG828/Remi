"""Optional last step for a mix: a language model chooses and orders songs from a verified shortlist.

It runs only with an LLM key. It's sent the request and public song titles, and nothing about the
listener: songs they already know are placed locally and never listed. Titles it adds must exist in
the song facts or the catalog. Any failure leaves the local mix as it was.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import httpx

from .intent import extract_json
from .match import Matcher, Request
from .mix import OTHER_TAKE, Taste, build, separate
from .models import Candidate, Track, norm
from .names import tokens

_LOOKUPS = 8  # catalog searches for titles the song facts don't have
_REST = 5 * 60  # seconds without calls after the model fails twice in a row
_LONGEST = 50  # songs. Longer mixes stay local.

INSTRUCTIONS = """You edit playlists. You get a listener's request and a numbered shortlist of songs.
Choose the songs that belong and put them in playing order. Reply with JSON only:
{"picks": [numbers in playing order], "add": [{"title": "...", "artist": "..."}]}

- Every pick must fit all of the request: genre or scene, mood, energy, setting, era, language, and anything
  it rules out. One wrong song is worse than a safe choice, so leave out crossovers, novelty songs and near
  misses.
- "Songs like X" means songs by other artists that a fan of X would expect next, with at most one or two by X.
  "X for a run" or "a mix of X and Y" means songs by those artists.
- Keep to at most two songs per artist unless the request is about that artist.
- Open with a recognizable song that captures the request, keep the energy steady or moving the way the
  request asks, and don't put an artist twice in a row.
- "add" is for well-known songs the shortlist is missing. Only list real songs you are certain about, as
  released by that artist, and at most half the playlist. Include them only when they fit better than what's
  listed.
- An arrow (→) in the request marks a change the listener made later. The latest one wins.
- Return as many songs in total as asked for."""


@dataclass
class Choice:
    picks: list[int]  # positions in the shortlist
    add: list[Track]


class Editor:
    """One OpenAI-compatible endpoint. Answers are kept so moving a slider back costs nothing."""

    def __init__(self, api_key: str, base_url: str, model: str, *,
                 transport: httpx.BaseTransport | None = None, timeout: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.model = model
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport,
                                  headers={"Authorization": f"Bearer {api_key}"})
        self._clock = clock
        self._lock = threading.Lock()
        self._kept: OrderedDict[str, Choice] = OrderedDict()
        self._failures = 0
        self._rest_until = 0.0

    @property
    def resting(self) -> bool:
        return self._clock() < self._rest_until

    def choose(self, request: str, shortlist: Sequence[str], n: int) -> Choice | None:
        """What the model picked, or None if it's unavailable or its answer makes no sense."""
        listed = "\n".join(f"{k}. {song}" for k, song in enumerate(shortlist, 1))
        asked = f"Request: {request}\nSongs wanted: {n}\n\nShortlist:\n{listed}"
        with self._lock:
            if asked in self._kept:
                self._kept.move_to_end(asked)
                return self._kept[asked]
        if self.resting:
            return None
        try:
            response = self._http.post("/chat/completions", json={
                "model": self.model,
                "messages": [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": asked}],
                "response_format": {"type": "json_object"},
            })
            response.raise_for_status()
            choice = _read(response.json()["choices"][0]["message"]["content"], len(shortlist), n)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            with self._lock:
                self._failures += 1
                if self._failures >= 2:
                    self._rest_until = self._clock() + _REST
            return None
        with self._lock:
            self._failures = 0
            self._kept[asked] = choice
            if len(self._kept) > 32:
                self._kept.popitem(last=False)
        return choice


def _read(answer: str, size: int, n: int) -> Choice:
    data = extract_json(answer)
    picks = [int(k) - 1 for k in data.get("picks") or [] if str(k).isdigit() and 1 <= int(k) <= size]
    add = [Track(str(s["title"])[:200].strip(), str(s["artist"])[:200].strip())
           for s in data.get("add") or [] if isinstance(s, dict) and s.get("title") and s.get("artist")]
    if not picks and not add:
        raise ValueError("The model chose no songs")
    return Choice(list(dict.fromkeys(picks)), add[:n])


def edit(editor: Editor, matcher: Matcher, r: Request, request: str, mix: list[Candidate], n: int,
         taste: Taste, *, catalog=None, exclude: Collection[str] = ()) -> list[Candidate]:
    """The mix with its new songs chosen by the model. Familiar songs keep their places in the count."""
    known = [c for c in mix if taste.known and taste.known(c.track)]
    want = len(mix) - len(known)
    if want < 3 or n > _LONGEST:
        return mix
    stranger = Taste(less=taste.less)
    wide = build(matcher, r, min(150, max(60, 5 * want)), 1.0, stranger, catalog=catalog,
                 exclude=exclude, loose=True)
    listed = [c for c in wide if not (taste.known and taste.known(c.track)) and c.track.key not in exclude]
    if len(listed) < want:
        return mix
    choice = editor.choose(request, [describe(matcher, c.track) for c in listed], want)
    if choice is None:
        return mix
    added = _verified(choice.add, matcher, r, catalog, taste, {*exclude, *(c.track.key for c in known)})
    chosen: list[Candidate] = []
    used: Counter[str] = Counter()
    named = {matcher.artist_keys[j] for j in [*r.artists, *r.like]} | {norm(g.name) for g in r.guests}
    cap = max(2, math.ceil(n / 8))
    seen = {c.track.key for c in known}
    titles: set[tuple[str, ...]] = set()

    def take(c: Candidate) -> None:
        artist = norm(c.track.artist)
        fresh = c.track.key not in seen and (artist, *tokens(c.track.name)) not in titles
        if len(chosen) < want and fresh and (used[artist] < cap or artist in named):
            chosen.append(c)
            seen.add(c.track.key)
            titles.add((artist, *tokens(c.track.name)))
            used[artist] += 1

    for c in [*(listed[k] for k in choice.picks), *added, *mix]:  # the local mix fills what's left
        take(c)
    if len(chosen) < want:
        return mix
    for c in chosen:
        c.sources = {*c.sources, "editor"}
    if not known:
        artists = [norm(c.track.artist) for c in chosen]
        return [chosen[k] for k in separate(artists, list(range(len(chosen))))]
    return _weave(chosen, known)


def describe(matcher: Matcher, t: Track) -> str:
    i = matcher.atlas.find(t)
    year = f" ({matcher.atlas.years[i]})" if i is not None and matcher.atlas.years[i] else ""
    return f"{t.name} - {t.artist}{year}"


def _verified(songs: Sequence[Track], matcher: Matcher, r: Request, catalog, taste: Taste,
              avoid: set[str]) -> list[Candidate]:
    """Added titles that exist and respect the request's limits, looked up in the catalog if need be."""
    atlas, limits, found = matcher.atlas, matcher.limits(r), []
    parts = None
    lookups = 0
    for t in songs:
        i = atlas.find(t)
        if i is None and (j := matcher.names.find(t.artist)) is not None:
            i = matcher.names.song(t.name, j)
        if i is not None:
            track = atlas.track(i)
            if limits[i] and not atlas.alternate[i]:
                if parts is None:
                    parts, _, _ = matcher.score(r, taste.affinity)
                features = {k: float(x[i]) for k, x in parts.items() if abs(x[i]) > 1e-6}
                found.append(Candidate(track, {"atlas"}, features, sum(features.values()),
                                       atlas.artists[int(atlas.owner[i])].genres))
        elif lookups < _LOOKUPS and hasattr(catalog, "search") and not r.facets.era and not r.facets.clean:
            lookups += 1
            if (track := _search(catalog, t)) and norm(track.artist) not in r.banned:
                found.append(Candidate(track, {"catalog"}))
    return [c for c in found if c.track.key not in avoid and c.track.feedback_key not in taste.less
            and not (taste.known and taste.known(c.track))]


def _search(catalog, t: Track) -> Track | None:
    try:
        songs, _ = catalog.search(f"{t.name} {t.artist}", limit=5)
    except (httpx.HTTPError, OSError, RuntimeError, ValueError, KeyError, TypeError):
        return None
    return next((s for s in songs if norm(s.artist) == norm(t.artist) and tokens(s.name) == tokens(t.name)
                 and not OTHER_TAKE.search(s.name)), None)


def _weave(chosen: list[Candidate], known: list[Candidate]) -> list[Candidate]:
    """Spread familiar songs evenly through the model's order."""
    total, out, k = len(chosen) + len(known), [], 0
    for at in range(total):
        if k < len(known) and (at + 1) * len(known) >= (k + 0.5) * total or at - k >= len(chosen):
            out.append(known[k])
            k += 1
        else:
            out.append(chosen[at - k])
    artists = [norm(c.track.artist) for c in out]
    return [out[i] for i in separate(artists, list(range(total)))]
