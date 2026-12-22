"""The one place the web app touches the recommender.

The engine is picked once per process: the best trained item model under
THEMUSIC_HOME/models (ALS first, then item2vec; see `themusic train`), else the
M1 heuristic ranker. Set THEMUSIC_ENGINE=heuristic|als|item2vec to force one.
"""

from __future__ import annotations

import math
import os
import threading
from collections import OrderedDict
from pathlib import Path
from time import monotonic

from ..embed import Embedder
from ..history import TasteProfile
from ..itemmodel import ItemModel, load_item_model
from ..models import Candidate, Intent, Track
from ..recommender import CandidatePool, Catalog, Recommender, Weights

_lock = threading.Lock()
_loaded: dict[tuple[str, str], ItemModel | None] = {}
_POOL_TTL = 5 * 60
_POOL_LIMIT = 12
_pools: OrderedDict[tuple, tuple[float, CandidatePool]] = OrderedDict()
_generation = 0


def _home() -> Path:
    return Path(os.getenv("THEMUSIC_HOME", "~/.themusic")).expanduser()


def _requested() -> str:
    return os.getenv("THEMUSIC_ENGINE", "auto")


def item_model() -> ItemModel | None:
    """The trained item model for this process (loaded once), or None."""
    key = (str(_home()), _requested())
    with _lock:
        if key not in _loaded:
            try:
                _loaded[key] = load_item_model(_home(), key[1])
            except Exception:  # a broken or partial model shouldn't take the app down
                _loaded[key] = None
        return _loaded[key]


def reset() -> None:
    """Forget the loaded model (e.g. after `themusic train`); tests use this too."""
    with _lock:
        _loaded.clear()
    clear_pools()


def clear_pools() -> None:
    """Invalidate all Create pools after sync, including builds still in flight."""
    global _generation
    with _lock:
        _generation += 1
        _pools.clear()


def engine_name() -> str:
    m = item_model()
    return m.name if m is not None else "heuristic"


def weights() -> Weights:
    return Weights.with_model() if item_model() is not None else Weights()


def build_recommender(catalog: Catalog, embedder: Embedder, taste: TasteProfile) -> Recommender:
    return Recommender(catalog, embedder, taste, item_model=item_model())


def playlist(catalog: Catalog, embedder: Embedder, taste: TasteProfile, intent: Intent,
             seed_tracks: tuple[Track, ...] = (), in_library=None, *, pool_key: str = "",
             pinned: tuple[Track, ...] = (), exclude_keys: tuple[str, ...] = ()) -> list[Candidate]:
    """Reuse scoring across slider changes, never a previous account's final selection.

    pool_key is the authenticated owner (or explicit guest namespace). An empty key
    disables caching. The caller reserves pinned slots and adjusts intent accordingly.
    """
    if intent.length <= 0:
        return []
    rec = build_recommender(catalog, embedder, taste)
    if not (pool_key or pinned or exclude_keys):
        return rec.playlist(intent, seed_tracks, in_library)

    pool = None
    if pool_key:
        # The profile is deserialized afresh per job. Fingerprint values, not object
        # identity or just counts; don't retain a copy of the user's full track list.
        key = (pool_key, taste.spotify_derived, hash(tuple(taste.artist_weights.items())),
               hash(tuple(taste.track_weights.items())), intent.raw_prompt, tuple(intent.seed_artists),
               tuple(intent.moods), tuple(intent.genres), intent.energy, tuple(intent.exclude_artists),
               type(catalog), type(embedder), id(rec.item_model))
        with _lock:
            generation = _generation
            now = monotonic()
            for k in [k for k, (expiry, _) in _pools.items() if expiry <= now]:
                del _pools[k]
            if key in _pools:
                expiry, pool = _pools[key]
                _pools.move_to_end(key)

    # Catalog/model work is deliberately outside the lock (web jobs already run serially).
    if pool is None:
        pool = rec.prepare(intent)
        expiry = monotonic() + _POOL_TTL

    def select(pool: CandidatePool) -> list[Candidate]:
        return rec.select(pool, intent, seed_tracks, in_library, pinned=pinned,
                          exclude_keys=exclude_keys, mix=True)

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

    if pool_key:
        with _lock:
            if generation == _generation:
                _pools[key] = (expiry, pool)
                while len(_pools) > _POOL_LIMIT:
                    _pools.popitem(last=False)
    return chosen


def recommend(catalog: Catalog, embedder: Embedder, taste: TasteProfile, n: int) -> list[Candidate]:
    return build_recommender(catalog, embedder, taste).recommend(n)


# Human-readable names for the ranking features, in display order.
FEATURE_LABELS = {
    "vibe": "Vibe match",
    "seed": "Close to your seeds",
    "emb": "Learned vibe (model)",
    "taste": "Your taste",
    "tag_hit": "Mood/genre playlists",
    "pop": "Popularity",
    "known": "Familiarity",
}


def contributions(c: Candidate, discovery: float, prompt_mode: bool = True,
                  w: Weights | None = None) -> dict[str, float]:
    """Split a candidate's score into per-feature contributions (weight x feature).

    Whatever isn't explained by the weighted features (neighborhood penalties and
    their embedding refunds, untagged-track penalty) is reported as "adjust".
    """
    w = w or weights()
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
    parts["adjust"] = c.score - sum(parts.values())
    return {k: round(v, 3) for k, v in parts.items()}
