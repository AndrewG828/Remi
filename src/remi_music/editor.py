"""Optional last step for a mix: a language model chooses and orders songs from a verified shortlist.

It runs only with an LLM key. It's sent the request and public song titles, and nothing about the
listener: songs they already know are placed locally and never listed. Titles it names must exist in
the song facts or the catalog. Any failure leaves the local mix as it was.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field

import httpx
import numpy as np

from .intent import extract_json
from .match import Matcher, Request
from .mix import Taste, build, same_work, separate, title_limits
from .models import Candidate, Track, norm
from .names import tokens

_LOOKUPS = 12
_SPARES = 10
_REST = 5 * 60
_LONGEST = 50

INSTRUCTIONS = """You are an expert music editor. You get a listener's request and a numbered shortlist of
songs. Make the best playlist for it, in playing order. Reply with JSON only:
{"sound": "...", "picks": [3, {"title": "...", "artist": "..."}, 14, ...], "weakest": [2, 9, ...]}

In "sound", say in one or two sentences what every song must have for this request and what would be wrong for
it. A pick is a number from the shortlist, or a title and artist for any other song. First think of what an
expert would play for this request, then use the shortlist for what it adds. Don't settle for a listed song
when you know a better one. Give as many songs as asked for, then 5 spares that fit as well, in case a song
can't be found. Then check each pick against "sound" and the request as a strict listener would, and list
in "weakest" the 5 places in "picks", counting from 1, that fit least.

- Every song must fit all of the request: genre or scene, mood, energy, setting, era, language, and anything
  it rules out. One wrong song is worse than a safe choice, so leave out crossovers, novelty songs, interludes
  and near misses.
- Weigh every word of the request. A detail such as "hopeful", "piano" or "not too slow" should be
  heard in each song, not only in some of them.
- What a song says matters as much as how it sounds. A breakup song is wrong for flirting or a wedding, and a
  love song for missing home, however well it sounds.
- When the request rules something out, leave out any song that might have it. The same goes for hard limits,
  such as no vocals, only duets or a tempo.
- "Songs like X" or "that X sound" means songs by other artists that a fan of X would expect next, with one
  or two by X. Match the sound of a song named, not only its genre. "Around X", "the world of X", "rooted in
  X" or "inspired by X" means about four songs by X among close peers of the same scene and time. "Give me
  X", "X for a run" or "a mix of X and Y" means songs by those artists only, the ones that suit the occasion.
- Otherwise use each artist once, counting features.
- Open with a recognizable song that captures the request, keep the energy steady or moving the way the
  request asks, and don't put an artist twice in a row unless they are the only one asked for.
- Brackets hold the year, main genre, energy from 1 to 9 and subjects of a song, as far as they are known.
  They can be wrong, so trust what you know about a song first.
- Only name real songs you are certain about, with the exact title and only the main artist, as released.
- An arrow (→) in the request marks a change the listener made later. The latest one wins. Keep songs marked
  "in the mix now" that still fit, unless it asks for other songs, and replace the rest."""


@dataclass
class Choice:
    """What the model picked, in playing order: positions in the shortlist and other songs.

    `weakest` has the places in `picks` to fill last."""

    picks: list[int | Track]
    weakest: set[int] = field(default_factory=set)


class Editor:
    """One OpenAI-compatible endpoint. Answers are kept so moving a slider back costs nothing."""

    def __init__(self, api_key: str, base_url: str, model: str, *,
                 transport: httpx.BaseTransport | None = None, timeout: float = 45.0,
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
    picks: list[int | Track] = []
    weakest = {str(x) for x in data.get("weakest") or []}
    weak = set()
    for place, pick in enumerate([*(data.get("picks") or []), *(data.get("add") or [])], 1):
        if str(place) in weakest:
            weak.add(len(picks))
        if isinstance(pick, dict) and pick.get("title") and pick.get("artist"):
            picks.append(Track(str(pick["title"])[:200].strip(), str(pick["artist"])[:200].strip()))
        elif str(pick).isdigit() and 1 <= int(pick) <= size:
            picks.append(int(pick) - 1)
    if not picks:
        raise ValueError("The model chose no songs")
    return Choice(picks[:2 * n + _SPARES], weak)


def edit(editor: Editor, matcher: Matcher, r: Request, request: str, mix: list[Candidate], n: int,
         taste: Taste, *, catalog=None, exclude: Collection[str] = (),
         stay: Sequence[Track] = ()) -> list[Candidate]:
    """The mix with its new songs chosen by the model. Familiar songs keep their places in the count.

    `stay` lists the songs of a mix that is being changed.
    """
    known = [c for c in mix if taste.known and taste.known(c.track)]
    want = len(mix) - len(known)
    if want < 3 or n > _LONGEST:
        return mix
    stranger = Taste(less=taste.less)
    wide = build(matcher, r, min(150, max(60, 5 * want)), 1.0, stranger, catalog=catalog,
                 exclude=exclude, stay=stay, loose=want)
    listed = [c for c in wide if not (taste.known and taste.known(c.track)) and c.track.key not in exclude]
    if len(listed) < want:
        return mix
    now = {t.key for t in stay}
    shortlist = [describe(matcher, c.track, now=c.track.key in now) for c in listed]
    choice = editor.choose(request, shortlist, want)
    if choice is None:
        return mix
    added = _verified([x for x in choice.picks if isinstance(x, Track)], matcher, r, catalog, taste,
                      {*exclude, *(c.track.key for c in known)})
    chosen: list[Candidate] = []
    songs: list[int | Track] = []
    used: Counter[str] = Counter()
    most = r.facets.per_artist
    named = {matcher.artist_keys[j] for j in (r.artists if most else [*r.artists, *r.like])}
    named |= {norm(g.name) for g in r.guests if not (most and g.like)}
    cap = most or max(2, math.ceil(n / 8))
    seen = {c.track.key for c in known}

    def take(c: Candidate, at: Callable[[int | Track], int]) -> None:
        artist, row = norm(c.track.artist), matcher.atlas.find(c.track)
        song = c.track if row is None else row
        if len(chosen) == want or c.track.key in seen or used[artist] >= cap and artist not in named:
            return
        if not r.facets.titled and any(same_work(matcher, song, x) for x in songs):
            return
        where = at(song)
        chosen.insert(where, c)
        songs.insert(where, song)
        seen.add(c.track.key)
        used[artist] += 1

    drafted = [listed[x] if isinstance(x, int) else added.get((x.name, x.artist)) for x in choice.picks]
    place: dict[str, int] = {}
    for k in sorted(range(len(drafted)), key=lambda k: k in choice.weakest):
        if c := drafted[k]:
            place.setdefault(c.track.key, k)
            take(c, lambda song, k=k: sum(place[x.track.key] < k for x in chosen))
    for c in mix:
        take(c, lambda song: _smoothest(matcher, songs, song))
    if len(chosen) < want:
        return mix
    for c in chosen:
        c.sources = {*c.sources, "editor"}
    if not known:
        artists = [norm(c.track.artist) for c in chosen]
        return [chosen[k] for k in separate(artists, list(range(len(chosen))))]
    return _weave(chosen, known)


def _smoothest(matcher: Matcher, songs: Sequence[int | Track], song: int | Track) -> int:
    """Where one more song changes the course of a mix least. It never opens it."""
    sound = matcher.atlas.sound
    if not isinstance(song, int) or not all(isinstance(x, int) for x in songs) or len(songs) < 2:
        return len(songs)
    near = np.abs(sound[songs] - sound[song]) @ np.array([1.0, 0.6, 0.4])
    steps = np.abs(np.diff(sound[songs], axis=0)) @ np.array([1.0, 0.6, 0.4])
    return int(np.argmin(np.append(near[:-1] + near[1:] - steps, near[-1]))) + 1


def describe(matcher: Matcher, t: Track, *, now: bool = False) -> str:
    """A song as the model sees it, with what the atlas knows about it and whether it's in the mix now."""
    a, known = matcher.atlas, []
    if (i := a.find(t)) is not None:
        known = [str(a.years[i])] * bool(a.years[i]) + a.genre_names(i)[:1] + [f"energy {a.sound[i, 0]:.0f}"]
        known += ["instrumental"] * bool(a.instrumental[i]) + [", ".join(a.about[i])] * bool(a.about[i])
    known += ["in the mix now"] * now
    return f"{t.name} - {t.artist}" + f" ({'; '.join(known)})" * bool(known)


def _verified(songs: Sequence[Track], matcher: Matcher, r: Request, catalog, taste: Taste,
              avoid: set[str]) -> dict[tuple[str, str], Candidate]:
    """Added titles that exist and respect the request's limits, looked up in the catalog if need be."""
    atlas, limits, keeps, found = matcher.atlas, matcher.within(r), title_limits(matcher, r), {}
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
                found[t.name, t.artist] = Candidate(track, {"atlas"}, features, sum(features.values()),
                                         atlas.artists[int(atlas.owner[i])].genres)
        elif lookups < _LOOKUPS and hasattr(catalog, "search") and not (r.atlas_only or r.clean):
            lookups += 1
            if track := _search(catalog, t, keeps):
                found[t.name, t.artist] = Candidate(track, {"catalog"})
    return {k: c for k, c in found.items() if c.track.key not in avoid
            and c.track.feedback_key not in taste.less and not (taste.known and taste.known(c.track))}


def _search(catalog, t: Track, keeps: Callable[[Track], bool]) -> Track | None:
    try:
        songs, _ = catalog.search(f"{t.name} {t.artist}", limit=5)
    except (httpx.HTTPError, OSError, RuntimeError, ValueError, KeyError, TypeError):
        return None
    return next((s for s in songs if norm(s.artist) == norm(t.artist) and tokens(s.name) == tokens(t.name)
                 and keeps(s)), None)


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
