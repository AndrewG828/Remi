"""The one place the web app touches the recommenders.

Requests are matched against the bundled song facts first (`match.py`, `mix.py`). Live catalog
lookups cover what those don't know, and "For you" mixes. For lookups the engine is picked once
per app: the best trained item model under its home/models (ALS first, then item2vec; see
`remi train`), else the heuristic ranker. Set REMI_ENGINE=heuristic|als|item2vec to force one,
or REMI_ATLAS=off to use lookups only.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections import Counter, OrderedDict
from collections.abc import Callable, Sequence, Set
from dataclasses import replace
from functools import cache
from itertools import islice
from pathlib import Path
from time import monotonic

import httpx
import numpy as np

from .. import vocab
from ..editor import Editor, edit
from ..embed import Embedder
from ..explain import fits
from ..facets import Ask
from ..history import TasteProfile
from ..itemmodel import ItemModel, load_item_model
from ..match import Matcher, Request
from ..mix import Taste, build, in_place
from ..models import Candidate, Intent, Track, norm
from ..names import tokens
from ..recommender import SKIP_TITLE, CandidatePool, Catalog, Recommender, Weights
from . import eval_ranker

_POOL_TTL = 5 * 60
_POOL_LIMIT = 12
_CHART = 500
_UNREACHABLE = (httpx.HTTPError, OSError, RuntimeError, ValueError)
_NOTES = re.compile(r"[(\[]|\s[-–—]\s|\s(?=(?:feat|ft|featuring)\b)", re.I)
_DUET = ("feat", "ft", "featuring", "with")


def _spaced(*names: str) -> str:
    """The words of these names with a space on either side, to find a name as whole words."""
    return "".join(f" {' '.join(words)} " for name in names if (words := tokens(name)))


def _notes(t: Track) -> str:
    """What a song's title says about guests and the kind of recording."""
    return _spaced(*_NOTES.split(getattr(t, "full_title", "") or t.name)[1:])


def _keeps_to(intent: Intent, matcher: Matcher | None, r: Request | None, catalog: Catalog,
              have: set[str]) -> Callable[[Track], bool] | None:
    """Whether a looked-up song can fill a gap: it's new to the mix and keeps to the request.

    A lookup tells how long a song is and whether it's explicit, but not its language or its genre. Those
    are judged by the artist's songs in the table. An artist the table doesn't have must be on the genre's
    own playlists, unless they're close to one the request names, and most songs of that genre must meet the
    limits. No lookup says when a song came out, how fast it is, or whose song it was first.

    The mix has passed over the songs that the table has, so they only come back at Discovery 0, where a
    listener may have more that are allowed. None if no song can qualify.
    """
    banned = [*filter(None, map(_spaced, intent.exclude_artists))]

    def left_out(t: Track) -> bool:
        credited = _spaced(t.artist, *getattr(t, "credits", ())) + _notes(t)
        title = _spaced(t.name)
        return any(name in credited or len(name.strip()) > 3 and name in title for name in banned)

    if matcher is None or r is None or not r.has_direction:
        return lambda t: not (banned and left_out(t))
    if r.halves:
        _, r = r.sides()

    a, f, titled = matcher.atlas, r.facets, [*filter(None, map(_spaced, r.facets.titled))]

    def of(asks: list[Ask]) -> np.ndarray:
        """The table's songs of these kinds, or all of them if no kind is asked for."""
        kinds = [] if asks else [np.ones(len(a), dtype=bool)]
        for ask in asks:
            first, last = ask.era or (0, 9999)
            labels = [ask.style] if ask.style in vocab.GENRES else ask.genres
            kinds.append((a.genre_fit(labels) >= 0.45) & (a.years >= first) & (a.years <= last))
        return np.any(kinds, axis=0)

    spare = np.zeros(len(a), dtype=bool) if intent.discovery else matcher.limits(r) & of(f.asks)
    asks = [ask for ask in f.asks if not ask.era]
    untold = f.era or f.covers or f.tempo or "drums" in f.avoid_takes or f.asks and not asks
    clean = f.clean or any(vocab.CUES[c].clean for c in f.cues if c in vocab.CUES)
    holiday = "holiday" in f.genres
    rest = replace(f, clean=False, cues={}, seconds=None, titled=[], take=None)
    rest = replace(rest, avoid_takes=[], avoid_songs=[])
    within = matcher.limits(replace(r, banned=set(), facets=rest)) & (not untold)
    kind = of([ask for ask in asks if ask.genres != ["holiday"]])
    songs = np.bincount(a.owner, minlength=len(a.artists))
    suits = np.bincount(a.owner, within, len(songs)) >= 0.8 * songs
    suits &= np.bincount(a.owner, kind, len(songs)) >= 0.5 * songs
    typical = (within & kind).sum() + within.mean() >= 0.8 * (kind.sum() + 1)
    anyone = not asks or bool(intent.seed_artists or intent.reference_tracks)

    @cache
    def makers() -> set[str]:
        """Artists on the playlists of the genres asked for, which the recommender reads anyway."""
        charts = [catalog.tag_top_tracks(ask.style or ask.genres[0], limit=_CHART) for ask in asks]
        return {norm(t.artist) for chart in charts for t in chart}

    def is_a(t: Track, take: str) -> bool:
        return any(f" {word} " in _notes(t) for word in (_DUET if take in ("duet", "collab") else [take]))

    def keeps(t: Track) -> bool:
        if t.key in have or banned and left_out(t):
            return False
        if (i := a.find(t)) is not None:
            return bool(spare[i])
        j = a.artist(t.artist)
        if not (suits[j] if j is not None else typical and (anyone or norm(t.artist) in makers())):
            return False
        festive = bool(vocab.SEASONAL.search(t.name))
        if holiday and not festive or festive and not (holiday or "holiday" in f.cues):
            return False
        if clean and getattr(t, "explicit", None) is not False:
            return False
        seconds = getattr(t, "seconds", None)
        if f.seconds and not (seconds and f.seconds[0] <= seconds <= f.seconds[1]):
            return False
        if matcher.avoids(f, t) or f.take and not is_a(t, f.take) or any(is_a(t, x) for x in f.avoid_takes):
            return False
        return all(words in _spaced(t.name) for words in titled)

    return keeps if typical or suits.any() or spare.any() else None


class _Sifted:
    """A catalog whose charts only list songs that can be used.

    The recommender looks up every artist it's shown, so this saves requests.
    """

    def __init__(self, catalog: Catalog, keeps: Callable[[Track], bool]):
        self.catalog, self.keeps = catalog, keeps

    def __getattr__(self, name: str):
        return getattr(self.catalog, name)

    def artist_top_tracks(self, artist: str, limit: int) -> list[Track]:
        songs = self.catalog.artist_top_tracks(artist, limit=max(limit, 50))
        return [*islice(filter(self.keeps, songs), limit)]

    def tag_top_tracks(self, tag: str, limit: int) -> list[Track]:
        songs = self.catalog.tag_top_tracks(tag, limit=limit)
        if not all(map(self.keeps, songs)):
            songs = islice(filter(self.keeps, self.catalog.tag_top_tracks(tag, limit=_CHART)), limit)
        return [*songs]


def _discovery_reserve(pool: CandidatePool, chosen: list[Candidate], intent: Intent,
                       lookup: Callable[[str], list[Track]], keeps: Callable[[Track], bool],
                       excluded_keys: tuple[str, ...], less_keys: frozenset[str]) -> CandidatePool:
    """Try only artists already selected. Never persist request-local additions."""
    seen = {c.track.key for c in pool.candidates + chosen}
    seen.update(t.key for t in intent.reference_tracks)
    seen.update(excluded_keys)
    artists = dict.fromkeys(c.track.artist for c in chosen if c.sources - {"history", "spotify"})
    extras = []
    floor = min((c.score for c in pool.candidates), default=0)
    for name in list(artists)[:10]:
        artist = norm(name)
        seed = pool.seed_sim.get(artist, 0.0)
        if intent.seed_artists and not seed:
            continue
        added = 0
        for t in lookup(name):
            if (t.key in seen or t.feedback_key in less_keys or norm(t.artist) != artist
                    or SKIP_TITLE.search(t.name) or not keeps(t)):
                continue
            seen.add(t.key)
            extras.append(Candidate(t, sources={"cached_chart"}, features={"known": 0.0, "seed": seed},
                                    score=floor - 2 - len(extras)))
            added += 1
            if len(extras) == 40 or added == 8:
                break
        if len(extras) == 40:
            break
    return replace(pool, candidates=pool.candidates + extras) if extras else pool


class Ranking:
    """An app's lazy model and candidate pools, never shared across account homes."""

    def __init__(self, home: Path, matcher: Callable[[], Matcher | None] | None = None,
                 editor: Editor | None = None):
        self.home = home
        self.editor = editor
        self._matcher = matcher or (lambda: None)
        self.lock = threading.Lock()
        self.pools: OrderedDict[tuple, tuple[float, CandidatePool]] = OrderedDict()
        self.generation = 0
        self._loaded = False
        self._model: ItemModel | None = None

    def matcher(self) -> Matcher | None:
        return None if os.getenv("REMI_ATLAS", "on").lower() in ("off", "0", "false") else self._matcher()

    def item_model(self) -> ItemModel | None:
        with self.lock:
            if not self._loaded:
                try:
                    engine = os.getenv("REMI_ENGINE") or os.getenv("THEMUSIC_ENGINE", "auto")
                    self._model = load_item_model(self.home, engine)
                except Exception:
                    self._model = None
                self._loaded = True
            return self._model

    def clear_pools(self) -> None:
        """Invalidate this app's Create pools after sync, including builds still in flight."""
        with self.lock:
            self.generation += 1
            self.pools.clear()

    def engine_name(self) -> str:
        m = self.item_model()
        return m.name if m is not None else "heuristic"

    def weights(self) -> Weights:
        return Weights.with_model() if self.item_model() is not None else Weights()

    def build_recommender(self, catalog: Catalog, embedder: Embedder, taste: TasteProfile) -> Recommender:
        return Recommender(catalog, embedder, taste, item_model=self.item_model())

    def playlist(self, catalog: Catalog, embedder: Embedder, taste: TasteProfile, intent: Intent,
                 seed_tracks: tuple[Track, ...] = (), in_library=None, *, pool_key: str = "",
                 pinned: tuple[Track, ...] = (), exclude_keys: tuple[str, ...] = (),
                 less_keys: frozenset[str] = frozenset(), library: Sequence[Track] = (),
                 stay: Sequence[Track] = ()) -> list[Candidate]:
        """Match the request to the song facts, then fill any gap with live lookups.

        With an LLM configured, the editor then picks the final songs from a wider shortlist. `stay` lists
        the songs of a mix that is being changed, which keep their place if they still fit.
        """
        if intent.length <= 0:
            return []
        if first := self._opening(intent, pinned, less_keys):
            rest = replace(intent, length=intent.length - 1, facets=replace(intent.facets, opening=""))
            stay = [t for t in stay if t.key != first.track.key]
            return [first, *self.playlist(
                catalog, embedder, taste, rest, seed_tracks, in_library, pool_key=pool_key, library=library,
                pinned=(*pinned, first.track), exclude_keys=exclude_keys, less_keys=less_keys, stay=stay)]
        note = getattr(catalog, "note", lambda *_: None)
        note(0.2, "Matching songs to your request")
        matcher, request, listener, chosen = self.matcher(), None, None, []
        if matcher and (request := matcher.request(intent, catalog)).has_direction:
            affinity = taste.normalized_artists()
            listener = Taste(lambda t: taste.knows(t) or bool(in_library and in_library(t)),
                             (lambda name: affinity.get(name, 0.0)) if affinity else None,
                             [*taste.tracks.values(), *library], less_keys)
            chosen = build(matcher, request, intent.length, intent.discovery, listener, catalog=catalog,
                           pinned=pinned, exclude=exclude_keys, stay=stay)
            if self.editor and len(chosen) == intent.length:
                note(0.5, "Choosing the final songs")
                chosen = edit(self.editor, matcher, request, intent.raw_prompt or intent.vibe_text(), chosen,
                              intent.length, listener, catalog=catalog,
                              exclude={*exclude_keys, *(t.key for t in pinned)}, stay=stay)
            if not intent.facets.arc:
                chosen = in_place(chosen, stay)
            for c in chosen:
                c.fits = fits(matcher, request, c.track)
            if len(chosen) == intent.length:
                return chosen
        have = {c.track.key for c in chosen}
        keeps = _keeps_to(intent, matcher, request, catalog, have)
        gap = replace(intent, length=intent.length - len(chosen))
        try:
            if keeps is None or listener and not intent.discovery and not any(map(keeps, listener.songs)):
                return chosen
            if chosen and 0 < intent.discovery < 1:
                familiar = intent.length - math.floor(intent.length * intent.discovery + 0.5)
                familiar -= sum(listener.known(c.track) for c in chosen)
                familiar = len([*islice(filter(keeps, listener.songs), max(familiar, 0))])
                gap.discovery = min(max(1 - familiar / gap.length, 0.001), 0.999)
            rest = self.look_up(catalog, embedder, taste, gap, seed_tracks, in_library, keeps=keeps,
                                pool_key=pool_key, pinned=pinned, exclude_keys=(*exclude_keys, *have),
                                less_keys=less_keys)
        except _UNREACHABLE:
            if not chosen:
                raise
            return chosen
        used = Counter(norm(c.track.artist) for c in chosen)
        for c in rest:
            artist, most = norm(c.track.artist), intent.facets.per_artist
            if c.track.key not in have and not (most and used[artist] >= most):
                chosen.append(c)
                used[artist] += 1
        return chosen

    def _opening(self, intent: Intent, pinned: Sequence[Track], less_keys: Set[str]) -> Candidate | None:
        """The song a mix was asked to start with, unless something else said about the mix rules it out."""
        f, matcher = intent.facets, self.matcher()
        song = next((t for t in intent.reference_tracks if t.key == f.opening), None)
        if not song or not matcher or (row := matcher.atlas.find(song)) is None:
            return None
        song = matcher.atlas.track(row)
        banned = song.feedback_key in less_keys or norm(song.artist) in map(norm, intent.exclude_artists)
        if banned or song.key in {t.key for t in pinned} or f.clean and matcher.atlas.explicit[row]:
            return None
        c = Candidate(song, sources={"request"})
        c.fits = ["the song you asked to start with"]
        return c

    def look_up(self, catalog: Catalog, embedder: Embedder, taste: TasteProfile, intent: Intent,
                seed_tracks: tuple[Track, ...] = (), in_library=None, *, keeps: Callable[[Track], bool],
                pool_key: str = "", pinned: tuple[Track, ...] = (), exclude_keys: tuple[str, ...] = (),
                less_keys: frozenset[str] = frozenset()) -> list[Candidate]:
        """Rank the live catalog results that `keeps` lets through. Scoring is reused across slider
        changes, never a previous account's final selection.

        pool_key is the authenticated owner (or explicit guest namespace). An empty key
        disables caching. The caller reserves pinned slots and adjusts intent accordingly.
        """
        if intent.length <= 0:
            return []
        rec = self.build_recommender(_Sifted(catalog, keeps), embedder, taste)
        ours = {k: t for k, t in taste.tracks.items() if keeps(t)}
        picker = self.build_recommender(catalog, embedder, replace(taste, tracks=ours))
        seed_tracks = tuple(filter(keeps, seed_tracks))

        def fitting(pool: CandidatePool) -> CandidatePool:
            """A copy, because the pool is kept and the next mix may have other songs."""
            return replace(pool, candidates=[c for c in pool.candidates if keeps(c.track)])

        if not (pool_key or pinned or exclude_keys or less_keys):
            return picker.select(fitting(rec.prepare(intent)), intent, seed_tracks, in_library)

        rec.cfg.strict_mix = True
        pool = None
        if pool_key:
            key = (pool_key, taste.spotify_derived, hash(tuple(taste.artist_weights.items())),
                   hash(tuple(taste.track_weights.items())), intent.raw_prompt, tuple(intent.seed_artists),
                   tuple(intent.moods), tuple(intent.genres), intent.energy, tuple(intent.exclude_artists),
                   tuple((t.feedback_key, t.deezer_id, tuple(t.tags)) for t in intent.reference_tracks),
                   repr(intent.facets), type(catalog), type(embedder), id(rec.item_model))
            pools = self.pools
            with self.lock:
                generation = self.generation
                now = monotonic()
                for k in [k for k, (expiry, _) in pools.items() if expiry <= now]:
                    del pools[k]
                if key in pools:
                    expiry, pool = pools[key]
                    pools.move_to_end(key)

        if pool is None:
            pool = rec.prepare(intent)
            expiry = monotonic() + _POOL_TTL

        def select(pool: CandidatePool) -> list[Candidate]:
            ranked = eval_ranker.current(fitting(pool), intent, rec, pinned, less_keys)
            return picker.select(ranked, intent, seed_tracks, in_library, pinned=pinned,
                                 exclude_keys=exclude_keys, less_keys=less_keys, mix=True)

        chosen = select(pool)
        if pool.expandable:
            target = math.floor(intent.length * intent.discovery + 0.5)
            fresh = sum(not (taste.knows(c.track) or (in_library and in_library(c.track))) for c in chosen)
            short = (fresh < target or (in_library and len(chosen) - fresh < intent.length - target)
                     or (intent.discovery > 0 and len(chosen) < intent.length))
            if short or any(c.track.key in exclude_keys for c in chosen):
                try:
                    pool = rec.refill(pool, intent)
                    chosen = select(pool)
                except _UNREACHABLE:
                    if not chosen:
                        raise

        lookup = getattr(catalog, "cached_artist_tracks", None)
        if (lookup and chosen and not pinned and rec.item_model is None
                and eval_ranker.ranker_mode() == "balanced"):
            target = math.floor(intent.length * intent.discovery + 0.5)

            def fulfilled(rows: list[Candidate]) -> int:
                fresh = sum(not (taste.knows(c.track) or (in_library and in_library(c.track))) for c in rows)
                return min(fresh, target) + min(len(rows) - fresh, intent.length - target)

            matched = fulfilled(chosen)
            if matched < intent.length and (len(chosen) < target or in_library or taste.tracks):
                expanded = _discovery_reserve(pool, chosen, intent, lookup, keeps, exclude_keys, less_keys)
                if expanded is not pool:
                    retry = select(expanded)
                    if len(retry) >= len(chosen) and fulfilled(retry) > matched:
                        chosen = retry

        if pool_key:
            with self.lock:
                if generation == self.generation:
                    pools[key] = (expiry, pool)
                    while len(pools) > _POOL_LIMIT:
                        pools.popitem(last=False)
        return chosen

    def recommend(self, catalog: Catalog, embedder: Embedder, taste: TasteProfile,
                  n: int, *, recent_keys: tuple[str, ...] = (), current_keys: tuple[str, ...] = (),
                  less_keys: frozenset[str] = frozenset()) -> list[Candidate]:
        return self.build_recommender(catalog, embedder, taste).recommend(
            n, recent_keys=recent_keys, current_keys=current_keys, less_keys=less_keys,
        )


FEATURE_LABELS = {
    "vibe": "Vibe match",
    "seed": "Close to your seeds",
    "reference": "Similar to your song",
    "emb": "Learned vibe (model)",
    "taste": "Your taste",
    "tag_hit": "Mood/genre playlists",
    "pop": "Popularity",
    "known": "Familiarity",
    "genre": "Genre",
    "sound": "Energy and tone",
    "mood": "Mood",
    "set": "From what you named",
    "artist": "Close to your artists",
    "theme": "What it's about",
    "popularity": "Popularity",
    "picked": "An expert's pick",
    "moment": "Suits the moment",
    "beside": "Goes well with your song",
    "together": "Goes with the rest of the mix",
    "stay": "Already in the mix",
    "unwanted": "What you're avoiding",
    "certainty": "Only its artist is known",
    "version": "Alternate version",
    "language": "Language",
}


def contributions(c: Candidate, discovery: float, prompt_mode: bool = True,
                  w: Weights | None = None) -> dict[str, float]:
    """Split a candidate's score into per-feature contributions (weight x feature).

    Whatever isn't explained by the weighted features (neighborhood penalties and
    their embedding refunds, untagged-track penalty) is reported as "adjust".
    """
    if c.sources & {"atlas", "catalog"}:
        return {k: round(v, 3) for k, v in c.features.items()}
    w = w or Weights()
    vibe_w, tag_w = (w.vibe, w.tag_hit) if prompt_mode else (0.0, 0.0)
    f = c.features
    parts = {
        "vibe": vibe_w * f.get("vibe", 0.0),
        "seed": w.seed * f.get("seed", 0.0),
        "emb": w.emb * f.get("emb", 0.0),
        "taste": w.taste * f.get("taste", 0.0),
        "tag_hit": tag_w * f.get("tag_hit", 0.0),
        "pop": w.pop * f.get("pop", 0.0),
        "known": w.familiarity * (0.5 - discovery) * 2 * f.get("known", 0.0),
    }
    if "reference" in f:
        parts["reference"] = w.reference * f["reference"]
    parts["adjust"] = c.score - sum(parts.values())
    return {k: round(v, 3) for k, v in parts.items()}
