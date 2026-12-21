"""The one place the web app touches the recommender.

The engine is picked once per process: the best trained item model under
THEMUSIC_HOME/models (ALS first, then item2vec; see `themusic train`), else the
M1 heuristic ranker. Set THEMUSIC_ENGINE=heuristic|als|item2vec to force one.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from ..embed import Embedder
from ..history import TasteProfile
from ..itemmodel import ItemModel, load_item_model
from ..models import Candidate, Intent, Track
from ..recommender import Catalog, Recommender, Weights

_lock = threading.Lock()
_loaded: dict[tuple[str, str], ItemModel | None] = {}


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


def engine_name() -> str:
    m = item_model()
    return m.name if m is not None else "heuristic"


def weights() -> Weights:
    return Weights.with_model() if item_model() is not None else Weights()


def build_recommender(catalog: Catalog, embedder: Embedder, taste: TasteProfile) -> Recommender:
    return Recommender(catalog, embedder, taste, item_model=item_model())


def playlist(catalog: Catalog, embedder: Embedder, taste: TasteProfile, intent: Intent,
             seed_tracks: tuple[Track, ...] = (), in_library=None) -> list[Candidate]:
    return build_recommender(catalog, embedder, taste).playlist(intent, seed_tracks, in_library)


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
