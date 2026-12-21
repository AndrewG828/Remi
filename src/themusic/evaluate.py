"""Offline evaluation: can each engine predict songs we hid from it?

Two tasks, both scored with recall@K and NDCG@K over the full song vocabulary:

1. Playlist continuation. Hold out ~10% of collected playlists. For each,
   show the model a random half and rank every other song; the hidden half is
   the ground truth. Half of the held-out playlists ("val") tune the hybrid
   ranker's weights, the other half ("test") are reported.
2. User-level. Hide your short-term top tracks (the first ones the synced
   profile recorded) and predict them from the rest of your history, excluding
   songs you already know.

Engines: popularity, the M1 signals (artist affinity + popularity: the parts of
the M1 ranker that don't need prompt text or live related-artist lookups),
implicit ALS, item2vec, and the hybrid (item2vec + artist affinity + a little
popularity) that the Recommender uses when a model is trained.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from .als import ALSConfig, ALSModel, train_als
from .collect import Playlist, history_sequences
from .history import TasteProfile
from .item2vec import Item2VecConfig, train_item2vec
from .itemmodel import ItemModel, artist_of

M1_TASTE, M1_POP = 0.6, 0.15  # the M1 Weights.taste / Weights.pop
ENGINES_ORDER = ["popularity", "m1_taste_pop", "als", "item2vec", "hybrid"]
METRIC_COLS = ("recall@10", "ndcg@10", "recall@50", "ndcg@50")


@dataclass
class EvalConfig:
    test_frac: float = 0.1
    max_test: int = 600
    hide_frac: float = 0.5
    holdout: int = 50  # user-level: number of short-term top tracks to hide
    ks: tuple[int, ...] = (10, 50)
    seed: int = 7


@dataclass(frozen=True)
class HybridWeights:
    emb: float = 1.0
    taste: float = 0.3
    pop: float = 0.05

    @property
    def label(self) -> str:
        return f"emb={self.emb:g},taste={self.taste:g},pop={self.pop:g}"


GRID = [HybridWeights(1.0, t, p) for t in (0.0, 0.15, 0.3, 0.6) for p in (0.0, 0.05, 0.15, 0.3)]


def _test_bucket(pid: str, frac: float) -> bool:
    return int(hashlib.md5(pid.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def split(playlists: Sequence[Playlist], frac: float) -> tuple[list[Playlist], list[Playlist]]:
    """Deterministic train/test split by playlist id (stable as more data is collected)."""
    train, test = [], []
    for p in playlists:
        (test if _test_bucket(p.id, frac) else train).append(p)
    return train, test


def metrics(scores: np.ndarray, hidden: set[int], exclude: Sequence[int], ks: Sequence[int]) -> dict:
    s = np.asarray(scores, dtype=np.float64).copy()
    if len(exclude):
        s[np.asarray(list(exclude), dtype=int)] = -np.inf
    kmax = min(max(ks), len(s) - 1)
    top = np.argpartition(-s, kmax)[:kmax]
    top = top[np.argsort(-s[top])]
    out = {}
    for k in ks:
        hits = [1.0 if int(i) in hidden else 0.0 for i in top[:k]]
        out[f"recall@{k}"] = sum(hits) / len(hidden)
        dcg = sum(h / math.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(1 / math.log2(r + 2) for r in range(min(k, len(hidden))))
        out[f"ndcg@{k}"] = dcg / idcg
    return out


def _mm(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


class Scorer:
    """Scores every vocabulary song for a query (seed songs + weights) under each engine."""

    def __init__(self, i2v: ItemModel, als: ALSModel):
        if als.item_model.keys != i2v.keys:
            raise ValueError("models must share a vocabulary")
        self.i2v, self.als = i2v, als
        logs = np.log1p(i2v.counts.astype(float))
        self.pop = _mm(logs)
        self.artist = [artist_of(k) for k in i2v.keys]
        self.by_artist: dict[str, list[int]] = defaultdict(list)
        for i, a in enumerate(self.artist):
            self.by_artist[a].append(i)

    def artist_affinity(self, artist_weights: dict[str, float]) -> np.ndarray:
        aff = np.zeros(len(self.artist))
        top = max(artist_weights.values(), default=0.0) or 1.0
        for a, w in artist_weights.items():
            if idx := self.by_artist.get(a):
                aff[idx] = w / top
        return aff

    def all(self, idx: Sequence[int], w: Sequence[float], artist_w: dict[str, float],
            emb_query: np.ndarray | None, hybrids: Sequence[HybridWeights]) -> dict[str, np.ndarray]:
        aff = self.artist_affinity(artist_w)
        if emb_query is None:
            emb_query = np.average(self.i2v.vectors[list(idx)], axis=0, weights=w)
            emb_query = emb_query / (np.linalg.norm(emb_query) or 1.0)
        emb = self.i2v.vectors @ emb_query
        u = self.als.fold_in(idx, np.asarray(w) / max(w))
        out = {
            "popularity": self.pop,
            "m1_taste_pop": M1_TASTE * aff + M1_POP * self.pop,
            "als": self.als.scores(u),
            "item2vec": emb,
        }
        emb_mm = _mm(emb)
        for h in hybrids:
            out[f"hybrid[{h.label}]"] = h.emb * emb_mm + h.taste * aff + h.pop * self.pop
        return out


def _mean(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}


def continuation(scorer: Scorer, test: Sequence[Playlist], cfg: EvalConfig,
                 hybrids: Sequence[HybridWeights]) -> dict[str, dict]:
    rng = random.Random(cfg.seed)
    idx_of = scorer.i2v.index
    per: dict[str, list[dict]] = defaultdict(list)
    n = 0
    for p in test:
        items = list(dict.fromkeys(idx_of[k] for k in p.keys if k in idx_of))
        if len(items) < 10:
            continue
        rng.shuffle(items)
        cut = max(1, int(len(items) * (1 - cfg.hide_frac)))
        seen, hidden = items[:cut], set(items[cut:])
        aw: dict[str, float] = defaultdict(float)
        for i in seen:
            aw[scorer.artist[i]] += 1.0
        for name, s in scorer.all(seen, [1.0] * len(seen), aw, None, hybrids).items():
            per[name].append(metrics(s, hidden, seen, cfg.ks))
        n += 1
    out: dict[str, dict] = {k: _mean(v) for k, v in per.items()}
    out["_n"] = {"playlists": n}
    return out


def user_holdout(taste: TasteProfile, n: int) -> tuple[TasteProfile, list[str]]:
    """Split the profile: first `n` recorded tracks (short-term top) vs. the rest.

    Artist weights are rebuilt from the remaining tracks only, so nothing leaks.
    """
    keys = list(taste.tracks)
    train = TasteProfile()
    for k in keys[n:]:
        train.add(taste.tracks[k], taste.track_weights.get(k, 0.0))
    return train, keys[:n]


def user_level(scorer: Scorer, train: TasteProfile, held: Sequence[str], cfg: EvalConfig,
               hybrids: Sequence[HybridWeights]) -> dict[str, dict]:
    idx_of = scorer.i2v.index
    hidden = {idx_of[k] for k in held if k in idx_of}
    known = [(idx_of[k], w) for k, w in train.track_weights.items() if k in idx_of and w > 0]
    if not hidden or not known:
        return {"_n": {"hidden_in_vocab": len(hidden), "history_in_vocab": len(known)}}
    idx, w = zip(*known, strict=True)
    query = scorer.i2v.taste_vector(train)
    scores = scorer.all(list(idx), list(w), train.normalized_artists(), query, hybrids)
    out: dict[str, dict] = {name: metrics(s, hidden, idx, cfg.ks) for name, s in scores.items()}
    out["_n"] = {"hidden": len(held), "hidden_in_vocab": len(hidden), "history_in_vocab": len(known)}
    return out


def run_eval(playlists: Sequence[Playlist], taste: TasteProfile | None, cfg: EvalConfig | None = None,
             i2v_cfg: Item2VecConfig | None = None, als_cfg: ALSConfig | None = None,
             log: Callable[[str], None] | None = None) -> dict:
    cfg = cfg or EvalConfig()
    log = log or (lambda _m: None)
    train, test = split(playlists, cfg.test_frac)
    test = test[: cfg.max_test]
    val, test = test[::2], test[1::2]
    user_train, held = (user_holdout(taste, cfg.holdout) if taste and taste.tracks
                        else (TasteProfile(), []))
    corpus = train + history_sequences(user_train)
    log(f"train playlists={len(train)} (+{len(corpus) - len(train)} from your history), "
        f"val={len(val)}, test={len(test)}, user hidden={len(held)}")
    i2v_cfg = i2v_cfg or Item2VecConfig()
    als_cfg = als_cfg or ALSConfig(min_count=i2v_cfg.min_count)
    scorer = Scorer(train_item2vec(corpus, i2v_cfg, log), train_als(corpus, als_cfg, log))

    log("tuning hybrid weights on validation playlists...")
    val_res = continuation(scorer, val, cfg, GRID)

    def objective(h: HybridWeights) -> float:
        m = val_res[f"hybrid[{h.label}]"]
        return m["ndcg@10"] + m["ndcg@50"]

    best = max(GRID, key=objective)
    log(f"best hybrid on val: {best.label}")

    def tidy(res: dict) -> dict:
        out = {k: v for k, v in res.items() if not k.startswith("hybrid")}
        if f"hybrid[{best.label}]" in res:
            out["hybrid"] = res[f"hybrid[{best.label}]"]
        return out

    cont = continuation(scorer, test, cfg, [best])
    usr = user_level(scorer, user_train, held, cfg, [best]) if held else {}
    return {
        "config": asdict(cfg), "item2vec_config": asdict(i2v_cfg), "als_config": asdict(als_cfg),
        "vocab": len(scorer.i2v), "train_playlists": len(corpus),
        "best_hybrid": asdict(best),
        "continuation": tidy(cont),
        "user": tidy(usr),
        "val_grid": {h.label: val_res[f"hybrid[{h.label}]"] for h in GRID},
    }


def table_rows(results: dict, task: str) -> list[list[str]]:
    res = results.get(task, {})
    return [[name] + [f"{res[name][c]:.3f}" for c in METRIC_COLS]
            for name in ENGINES_ORDER if res.get(name)]
