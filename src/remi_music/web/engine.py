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
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from time import monotonic

from ..editor import Editor, edit
from ..embed import Embedder
from ..explain import fits
from ..history import TasteProfile
from ..itemmodel import ItemModel, load_item_model
from ..match import Matcher
from ..mix import Taste, build
from ..models import Candidate, Intent, Track, norm
from ..recommender import SKIP_TITLE, CandidatePool, Catalog, Recommender, Weights
from . import eval_ranker

_POOL_TTL = 5 * 60
_POOL_LIMIT = 12


def _discovery_reserve(pool: CandidatePool, chosen: list[Candidate], intent: Intent,
                       lookup: Callable[[str], list[Track]], excluded_keys: tuple[str, ...],
                       less_keys: frozenset[str]) -> CandidatePool:
    """Try only artists already selected. Never persist request-local additions."""
    seen = {c.track.key for c in pool.candidates + chosen}
    seen.update(t.key for t in intent.reference_tracks)
    seen.update(excluded_keys)
    banned = {norm(a) for a in intent.exclude_artists}
    artists = dict.fromkeys(c.track.artist for c in chosen if c.sources - {"history", "spotify"})
    extras = []
    floor = min((c.score for c in pool.candidates), default=0)
    for name in list(artists)[:10]:
        artist = norm(name)
        seed = pool.seed_sim.get(artist, 0.0)
        if artist in banned or (intent.seed_artists and not seed):
            continue
        added = 0
        for t in lookup(name):
            if (t.key in seen or t.feedback_key in less_keys or norm(t.artist) != artist
                    or SKIP_TITLE.search(t.name) or any(f" {a} " in f" {norm(t.name)} " for a in banned)):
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
                except Exception:  # a broken or partial model shouldn't take the app down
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
                 less_keys: frozenset[str] = frozenset(), library: Sequence[Track] = ()) -> list[Candidate]:
        """Match the request to the song facts, then fill any gap with live lookups.

        With an LLM configured, the editor then picks the final songs from a wider shortlist.
        """
        if intent.length <= 0:
            return []
        note = getattr(catalog, "note", lambda *_: None)
        note(0.2, "Matching songs to your request")
        matcher, chosen = self.matcher(), []
        if matcher and (request := matcher.request(intent, catalog)).has_direction:
            affinity = taste.normalized_artists()
            listener = Taste(lambda t: taste.knows(t) or bool(in_library and in_library(t)),
                             (lambda name: affinity.get(name, 0.0)) if affinity else None,
                             [*taste.tracks.values(), *library], less_keys)
            chosen = build(matcher, request, intent.length, intent.discovery, listener, catalog=catalog,
                           pinned=pinned, exclude=exclude_keys)
            if self.editor and len(chosen) == intent.length:
                note(0.5, "Choosing the final songs")
                chosen = edit(self.editor, matcher, request, intent.raw_prompt or intent.vibe_text(), chosen,
                              intent.length, listener, catalog=catalog,
                              exclude={*exclude_keys, *(t.key for t in pinned)})
            for c in chosen:
                c.fits = fits(matcher, request, c.track)
            if len(chosen) == intent.length:
                return chosen
        have = tuple(c.track.key for c in chosen)
        gap = replace(intent, length=intent.length - len(chosen))
        rest = self.look_up(catalog, embedder, taste, gap, seed_tracks, in_library, pool_key=pool_key,
                            pinned=pinned, exclude_keys=(*exclude_keys, *have), less_keys=less_keys)
        return chosen + [c for c in rest if c.track.key not in have]

    def look_up(self, catalog: Catalog, embedder: Embedder, taste: TasteProfile, intent: Intent,
                seed_tracks: tuple[Track, ...] = (), in_library=None, *, pool_key: str = "",
                pinned: tuple[Track, ...] = (), exclude_keys: tuple[str, ...] = (),
                less_keys: frozenset[str] = frozenset()) -> list[Candidate]:
        """Rank live catalog results. Scoring is reused across slider changes, never a previous
        account's final selection.

        pool_key is the authenticated owner (or explicit guest namespace). An empty key
        disables caching. The caller reserves pinned slots and adjusts intent accordingly.
        """
        if intent.length <= 0:
            return []
        rec = self.build_recommender(catalog, embedder, taste)
        if not (pool_key or pinned or exclude_keys or less_keys):
            return rec.playlist(intent, seed_tracks, in_library)

        rec.cfg.strict_mix = True
        pool = None
        if pool_key:
            # The profile is deserialized afresh per job. Fingerprint values, not object
            # identity or just counts; don't retain a copy of the user's full track list.
            key = (pool_key, taste.spotify_derived, hash(tuple(taste.artist_weights.items())),
                   hash(tuple(taste.track_weights.items())), intent.raw_prompt, tuple(intent.seed_artists),
                   tuple(intent.moods), tuple(intent.genres), intent.energy, tuple(intent.exclude_artists),
                   tuple((t.feedback_key, t.deezer_id, tuple(t.tags)) for t in intent.reference_tracks),
                   type(catalog), type(embedder), id(rec.item_model))
            pools = self.pools
            with self.lock:
                generation = self.generation
                now = monotonic()
                for k in [k for k, (expiry, _) in pools.items() if expiry <= now]:
                    del pools[k]
                if key in pools:
                    expiry, pool = pools[key]
                    pools.move_to_end(key)

        # Catalog/model work is deliberately outside the lock (web jobs already run serially).
        if pool is None:
            pool = rec.prepare(intent)
            expiry = monotonic() + _POOL_TTL

        def select(pool: CandidatePool) -> list[Candidate]:
            ranked = eval_ranker.current(pool, intent, rec, pinned, less_keys)
            return rec.select(ranked, intent, seed_tracks, in_library, pinned=pinned,
                              exclude_keys=exclude_keys, less_keys=less_keys, mix=True)

        chosen = select(pool)
        if pool.expandable:
            target = math.floor(intent.length * intent.discovery + 0.5)
            fresh = sum(not (taste.knows(c.track) or (in_library and in_library(c.track))) for c in chosen)
            # A deeper catalog can't find more familiar songs for an artist if all
            # qualifying history was already included and there's no separate library.
            short = (fresh < target or (in_library and len(chosen) - fresh < intent.length - target)
                     or (intent.discovery > 0 and len(chosen) < intent.length))
            if short or any(c.track.key in exclude_keys for c in chosen):
                pool = rec.refill(pool, intent)
                chosen = select(pool)

        # Keep the ordinary refill and all successful mixes unchanged. A reserve
        # can only help the familiar side if there is library membership data.
        lookup = getattr(catalog, "cached_artist_tracks", None)
        if (lookup and chosen and not pinned and rec.item_model is None
                and eval_ranker.ranker_mode() == "balanced"):
            target = math.floor(intent.length * intent.discovery + 0.5)

            def fulfilled(rows: list[Candidate]) -> int:
                fresh = sum(not (taste.knows(c.track) or (in_library and in_library(c.track))) for c in rows)
                return min(fresh, target) + min(len(rows) - fresh, intent.length - target)

            matched = fulfilled(chosen)
            if matched < intent.length and (len(chosen) < target or in_library or taste.tracks):
                expanded = _discovery_reserve(pool, chosen, intent, lookup, exclude_keys, less_keys)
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


# Human-readable names for the ranking features, in display order.
FEATURE_LABELS = {
    "vibe": "Vibe match",
    "seed": "Close to your seeds",
    "reference": "Similar to your song",
    "emb": "Learned vibe (model)",
    "taste": "Your taste",
    "tag_hit": "Mood/genre playlists",
    "pop": "Popularity",
    "known": "Familiarity",
    # Parts of the match with the song facts.
    "genre": "Genre",
    "sound": "Energy and tone",
    "mood": "Mood",
    "scene": "Setting",
    "crowd": "On playlists like this",
    "set": "From what you named",
    "artist": "Close to your artists",
    "theme": "What it's about",
    "popularity": "Popularity",
    "certainty": "How well it's known",
    "clash": "Wrong mood",
    "off topic": "Wrong subject",
    "version": "Alternate version",
    "language": "Language",
}


def contributions(c: Candidate, discovery: float, prompt_mode: bool = True,
                  w: Weights | None = None) -> dict[str, float]:
    """Split a candidate's score into per-feature contributions (weight x feature).

    Whatever isn't explained by the weighted features (neighborhood penalties and
    their embedding refunds, untagged-track penalty) is reported as "adjust".
    """
    if c.sources & {"atlas", "catalog"}:  # already a sum of weighted parts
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
