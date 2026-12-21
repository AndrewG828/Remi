"""The one place the web app touches the recommender.

Swapping in a different engine (e.g. an embedding-backed model from Milestone 2)
should be a change to `ENGINE` and `build_recommender` only.
"""

from __future__ import annotations

from ..embed import Embedder
from ..history import TasteProfile
from ..models import Candidate, Intent
from ..recommender import Catalog, Recommender, Weights

ENGINE = "baseline"


def build_recommender(catalog: Catalog, embedder: Embedder, taste: TasteProfile) -> Recommender:
    return Recommender(catalog, embedder, taste)


def playlist(catalog: Catalog, embedder: Embedder, taste: TasteProfile, intent: Intent) -> list[Candidate]:
    return build_recommender(catalog, embedder, taste).playlist(intent)


def recommend(catalog: Catalog, embedder: Embedder, taste: TasteProfile, n: int) -> list[Candidate]:
    return build_recommender(catalog, embedder, taste).recommend(n)


# Human-readable names for the ranking features, in display order.
FEATURE_LABELS = {
    "vibe": "Vibe match",
    "seed": "Close to your seeds",
    "taste": "Your taste",
    "tag_hit": "Mood/genre playlists",
    "pop": "Popularity",
    "known": "Familiarity",
}


def contributions(c: Candidate, discovery: float, prompt_mode: bool = True) -> dict[str, float]:
    """Split a candidate's score into per-feature contributions (weight x feature).

    Whatever isn't explained by the weighted features (neighborhood penalties,
    untagged-track penalty) is reported as "adjust".
    """
    w = Weights()
    vibe_w, tag_w = (w.vibe, w.tag_hit) if prompt_mode else (0.0, 0.0)
    f = c.features
    parts = {
        "vibe": vibe_w * f.get("vibe", 0.0),
        "seed": w.seed * f.get("seed", 0.0),
        "taste": w.taste * f.get("taste", 0.0),
        "tag_hit": tag_w * f.get("tag_hit", 0.0),
        "pop": w.pop * f.get("pop", 0.0),
        "known": w.familiarity * (0.5 - discovery) * 2 * f.get("known", 0.0),
    }
    parts["adjust"] = c.score - sum(parts.values())
    return {k: round(v, 3) for k, v in parts.items()}
