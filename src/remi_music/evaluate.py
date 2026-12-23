"""Offline evaluation: can each engine predict songs we hid from it?

Two tasks, both scored with recall@K and NDCG@K over the full song vocabulary:

1. Playlist continuation. Hold out ~10% of collected playlists. For each,
   show the model a random half and rank every other song; the hidden half is
   the ground truth. Half of the held-out playlists ("val") tune the
   multi-anchor exponent and the hybrid weights, the other half ("test") are
   reported. A second pass excludes every artist visible in the query.
2. User-level. 5 folds: each hides a random 20% of your profile's songs and
   predicts them from the other 80% (models are retrained per fold so the
   hidden songs never appear in the history pseudo-playlists). Reported twice:
   all hidden songs, and "new artists" only, where songs by your top artists
   are removed from both the hidden set and the ranking, i.e. can it find
   songs you like by artists you don't already play the most?

Engines: popularity; the M1 signals (artist affinity + popularity: the parts
of the M1 ranker that don't need prompt text or live related-artist lookups);
implicit ALS with fold-in; ALS and item2vec item vectors with *multi-anchor*
scoring; the item2vec centroid (the first M2 try); neighbors (songs that share
playlists with the query); the blend of neighbors and ALS, which is what the
Recommender's "emb" feature uses; and the hybrid (the best engine's score +
artist affinity + popularity). Blend share, exponents and hybrid weights are
tuned on validation playlists.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .als import ALSConfig, ALSModel, train_als
from .collect import Playlist, history_sequences
from .history import TasteProfile
from .item2vec import Item2VecConfig, train_item2vec
from .itemmodel import BLEND, ItemModel, artist_of, top_scaled
from .models import norm

M1_TASTE, M1_POP = 0.6, 0.15  # the M1 Weights.taste / Weights.pop
ENGINES_ORDER = ["popularity", "m1_taste_pop", "als", "als_knn", "item2vec", "item2vec_knn", "neighbors",
                 "blend", "hybrid"]
ENGINE_LABELS = {
    "popularity": "popularity", "m1_taste_pop": "M1 taste + popularity", "als": "ALS (fold-in)",
    "als_knn": "ALS multi-anchor", "item2vec": "item2vec centroid", "item2vec_knn": "item2vec multi-anchor",
    "neighbors": "shared playlists", "blend": "shared playlists + ALS", "hybrid": "hybrid (tuned)",
}
METRIC_COLS = ("recall@10", "ndcg@10", "recall@50", "ndcg@50")
P_GRID = (1.0, 2.0, 3.0, 5.0)
BLEND_GRID = (0.3, 0.6, 1.0, 1.5)


@dataclass
class EvalConfig:
    test_frac: float = 0.1
    max_test: int = 600
    hide_frac: float = 0.5
    user_folds: int = 5  # user-level: k folds, each hiding 1/k of your songs
    top_artists: int = 10  # "new artists" view excludes these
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


GRID = [HybridWeights(1.0, t, p) for t in (0.0, 0.1, 0.2, 0.4) for p in (0.0, 0.02, 0.05, 0.15)]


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
    kmax = min(max(ks), len(s))
    top = np.argpartition(-s, kmax - 1)[:kmax]
    top = top[np.argsort(-s[top])]
    out = {}
    for k in ks:
        hits = [1.0 if int(i) in hidden and np.isfinite(s[i]) else 0.0 for i in top[:k]]
        out[f"recall@{k}"] = sum(hits) / len(hidden)
        dcg = sum(h / math.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(1 / math.log2(r + 2) for r in range(min(k, len(hidden))))
        out[f"ndcg@{k}"] = dcg / idcg
    return out


def _mm(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


@dataclass
class Query:
    """What an engine sees: known songs (vocab indices + weights), artist weights, anchors."""

    idx: list[int]
    w: list[float]
    artist_w: dict[str, float]
    anchors: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # engine -> (A, w)


class Scorer:
    """Scores every vocabulary song for a query under each engine."""

    def __init__(self, i2v: ItemModel, als: ALSModel, p: dict[str, float] | None = None,
                 hybrid_engine: str = "blend", share: float = BLEND):
        if als.item_model.keys != i2v.keys:
            raise ValueError("models must share a vocabulary")
        self.i2v, self.als = i2v, als
        self.models = {"item2vec": i2v, "als": als.item_model}
        self.p = dict(p or {"item2vec": 3.0, "als": 3.0})  # multi-anchor exponent per engine
        self.hybrid_engine = hybrid_engine
        self.share = share  # of ALS in the blend
        self.pop = _mm(np.log1p(i2v.counts.astype(float)))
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

    def knn(self, engine: str, q: Query, p: float | None = None) -> np.ndarray:
        m = self.models[engine]
        a, w = q.anchors.get(engine) or (m.vectors[q.idx], np.asarray(q.w, np.float32))
        return m.anchor_scores(a, w, self.p[engine] if p is None else p)

    def all(self, q: Query, hybrids: Sequence[HybridWeights] = (),
            p_grid: Sequence[float] = (), shares: Sequence[float] = ()) -> dict[str, np.ndarray]:
        aff = self.artist_affinity(q.artist_w)
        w = np.asarray(q.w, float)
        centroid = np.average(self.i2v.vectors[q.idx], axis=0, weights=w)
        centroid /= np.linalg.norm(centroid) or 1.0
        out = {
            "popularity": self.pop,
            "m1_taste_pop": M1_TASTE * aff + M1_POP * self.pop,
            "als": self.als.scores(self.als.fold_in(q.idx, w / w.max())),
            "item2vec": self.i2v.vectors @ centroid,
            "als_knn": self.knn("als", q),
            "item2vec_knn": self.knn("item2vec", q),
        }
        baskets = self.als.item_model.baskets
        if baskets is not None:
            out["neighbors"] = baskets.scores(q.idx, w / w.max())
            near, factors = top_scaled(out["neighbors"]), top_scaled(out["als"])
            for share in (self.share, *shares):
                name = "blend" if share == self.share and "blend" not in out else f"blend[als={share:g}]"
                out[name] = near + share * factors
        for p in p_grid:
            for e in self.models:
                out[f"{e}_knn[p={p:g}]"] = self.knn(e, q, p)
        # A model saved without playlists has only the factor half of the blend.
        engine = {"item2vec": "item2vec_knn", "blend": "als" if baskets is None else "blend"}
        emb = _mm(out[engine.get(self.hybrid_engine, self.hybrid_engine)])
        for h in hybrids:
            out[f"hybrid[{h.label}]"] = h.emb * emb + h.taste * aff + h.pop * self.pop
        return out


def _mean(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}


def continuation(scorer: Scorer, test: Sequence[Playlist], cfg: EvalConfig,
                 hybrids: Sequence[HybridWeights] = (), p_grid: Sequence[float] = (),
                 unseen_artists: bool = False, shares: Sequence[float] = ()) -> dict[str, dict]:
    rng = random.Random(cfg.seed)
    idx_of = scorer.i2v.index
    per: dict[str, list[dict]] = defaultdict(list)
    n = 0
    available = total = 0
    for p in test:
        keys = dict.fromkeys(p.keys)
        items = [idx_of[k] for k in keys if k in idx_of]
        total += len(keys)
        available += len(items)
        if len(items) < 10:
            continue
        rng.shuffle(items)
        cut = max(1, int(len(items) * (1 - cfg.hide_frac)))
        seen, hidden = items[:cut], set(items[cut:])
        aw: dict[str, float] = defaultdict(float)
        for i in seen:
            aw[scorer.artist[i]] += 1.0
        q = Query(seen, [1.0] * len(seen), dict(aw))
        exclude = seen
        if unseen_artists:
            hidden = {i for i in hidden if scorer.artist[i] not in aw}
            if not hidden:
                continue
            exclude = [i for a in aw for i in scorer.by_artist[a]]
        for name, s in scorer.all(q, hybrids, p_grid, shares).items():
            per[name].append(metrics(s, hidden, exclude, cfg.ks))
        n += 1
    out: dict[str, dict] = {k: _mean(v) for k, v in per.items()}
    out["_n"] = {"playlists": n, "total_playlists": len(test),
                 "in_vocab": available, "total_tracks": total}
    return out


def user_folds(taste: TasteProfile, k: int, seed: int) -> list[tuple[TasteProfile, list[str]]]:
    """k random folds over your profile's songs: (profile without the fold, hidden keys).

    Artist weights are rebuilt from the remaining tracks only, so nothing leaks.
    """
    keys = list(taste.tracks)
    random.Random(seed).shuffle(keys)
    out = []
    for f in range(k):
        held = keys[f::k]
        hs = set(held)
        train = TasteProfile()
        for key in taste.tracks:
            if key not in hs:
                train.add(taste.tracks[key], taste.track_weights.get(key, 0.0))
        out.append((train, held))
    return out


def user_holdout(taste: TasteProfile, n: int) -> tuple[TasteProfile, list[str]]:
    """Split the profile: first `n` recorded tracks (short-term top) vs. the rest."""
    keys = list(taste.tracks)
    train = TasteProfile()
    for k in keys[n:]:
        train.add(taste.tracks[k], taste.track_weights.get(k, 0.0))
    return train, keys[:n]


def user_level(scorer: Scorer, train: TasteProfile, held: Sequence[str], cfg: EvalConfig,
               hybrids: Sequence[HybridWeights], top_artists: set[str]) -> dict[str, dict]:
    """Metrics for one fold: {"all": {engine: m}, "new_artists": {engine: m}, "_n": counts}."""
    idx_of = scorer.i2v.index
    hidden = {idx_of[k] for k in held if k in idx_of}
    known = [(idx_of[k], w) for k, w in train.track_weights.items() if k in idx_of and w > 0]
    counts = {"hidden": len(held), "hidden_in_vocab": len(hidden), "history_in_vocab": len(known)}
    if not hidden or not known:
        return {"_n": counts}
    idx, w = (list(x) for x in zip(*known, strict=True))
    q = Query(idx, w, train.normalized_artists(),
              anchors={e: m.taste_anchors(train) for e, m in scorer.models.items()})
    scores = scorer.all(q, hybrids)
    out: dict[str, dict] = {"all": {n: metrics(s, hidden, idx, cfg.ks) for n, s in scores.items()}}
    top_idx = [i for a in top_artists for i in scorer.by_artist.get(a, [])]
    new_hidden = {i for i in hidden if scorer.artist[i] not in top_artists}
    counts["hidden_new_artists"] = len(new_hidden)
    if new_hidden:
        excl = sorted(set(idx) | set(top_idx))
        out["new_artists"] = {n: metrics(s, new_hidden, excl, cfg.ks) for n, s in scores.items()}
    out["_n"] = counts
    return out


def _fold_mean(folds: list[dict], view: str) -> dict:
    rows = [f[view] for f in folds if view in f]
    if not rows:
        return {}
    out: dict = {}
    for name in rows[0]:
        vals = [r[name] for r in rows]
        out[name] = {m: float(np.mean([v[m] for v in vals])) for m in vals[0]}
        out[name]["_std"] = {m: float(np.std([v[m] for v in vals])) for m in vals[0]}
    out["_n"] = {"folds": len(rows), **{k: int(sum(f["_n"].get(k, 0) for f in folds))
                                         for k in folds[0]["_n"]}}
    return out


def _best(options: dict[Any, str], results: dict[str, dict], default: Any) -> Any:
    """The option whose result scored highest, or the default when no playlist could be scored."""
    scores = {x: m["ndcg@10"] + m["ndcg@50"] for x, name in options.items() if (m := results.get(name))}
    return max(scores, key=scores.get, default=default)


def train_models(corpus: Sequence[Playlist], i2v_cfg: Item2VecConfig, als_cfg: ALSConfig,
                 log: Callable[[str], None]) -> tuple[ItemModel, ALSModel]:
    return train_item2vec(corpus, i2v_cfg, log), train_als(corpus, als_cfg, log)


def run_eval(playlists: Sequence[Playlist], taste: TasteProfile | None, cfg: EvalConfig | None = None,
             i2v_cfg: Item2VecConfig | None = None, als_cfg: ALSConfig | None = None,
             log: Callable[[str], None] | None = None) -> dict:
    cfg = cfg or EvalConfig()
    log = log or (lambda _m: None)
    train, test = split(playlists, cfg.test_frac)
    test = test[: cfg.max_test]
    val, test = test[::2], test[1::2]
    taste = taste or TasteProfile()
    if taste.spotify_derived:
        raise ValueError("Use independent evaluation data, not a synced Spotify profile.")
    i2v_cfg = i2v_cfg or Item2VecConfig()
    als_cfg = als_cfg or ALSConfig(min_count=i2v_cfg.min_count)
    corpus = train + history_sequences(taste)
    log(f"train playlists={len(train)} (+{len(corpus) - len(train)} from your history), "
        f"val={len(val)}, test={len(test)}, profile songs={len(taste.tracks)}")
    scorer = Scorer(*train_models(corpus, i2v_cfg, als_cfg, log))

    log("tuning the multi-anchor exponent, blend and hybrid weights on validation playlists...")
    val_res = continuation(scorer, val, cfg, p_grid=P_GRID, shares=BLEND_GRID)
    best_p = {e: _best({p: f"{e}_knn[p={p:g}]" for p in P_GRID}, val_res, scorer.p[e]) for e in scorer.models}
    scorer.p = best_p
    best_share = _best({x: f"blend[als={x:g}]" for x in BLEND_GRID}, val_res, scorer.share)
    scorer.share = best_share
    engines = {"blend": f"blend[als={best_share:g}]", "als": "als",
               "item2vec": f"item2vec_knn[p={best_p['item2vec']:g}]"}
    best_engine = _best(engines, val_res, scorer.hybrid_engine)
    scorer.hybrid_engine = best_engine
    val_h = continuation(scorer, val, cfg, hybrids=GRID)
    best = _best({h: f"hybrid[{h.label}]" for h in GRID}, val_h, HybridWeights())
    log(f"val: p={best_p}, blend als={best_share:g}, engine={best_engine}, hybrid {best.label}")

    def tidy(res: dict) -> dict:
        out = {k: v for k, v in res.items() if not k.startswith("hybrid") and "[" not in k}
        if f"hybrid[{best.label}]" in res:
            out["hybrid"] = res[f"hybrid[{best.label}]"]
        return out

    cont = continuation(scorer, test, cfg, [best])
    discovery = continuation(scorer, test, cfg, [best], unseen_artists=True)

    folds = []
    top = {norm(a) for a in taste.top_artists(cfg.top_artists)}
    for f, (u_train, held) in enumerate(user_folds(taste, cfg.user_folds, cfg.seed) if taste.tracks else []):
        log(f"user fold {f + 1}/{cfg.user_folds}: retraining without {len(held)} hidden songs...")
        fs = Scorer(*train_models(train + history_sequences(u_train), i2v_cfg, als_cfg, lambda _m: None),
                    p=best_p, hybrid_engine=best_engine, share=best_share)
        r = user_level(fs, u_train, held, cfg, [best], top)
        folds.append({k: (tidy(v) if k != "_n" else v) for k, v in r.items()})

    return {
        "config": asdict(cfg), "item2vec_config": asdict(i2v_cfg), "als_config": asdict(als_cfg),
        "vocab": len(scorer.i2v), "train_playlists": len(corpus),
        "anchor_p": best_p, "blend": best_share, "default_engine": best_engine, "best_hybrid": asdict(best),
        "top_artists": sorted(top),
        "continuation": tidy(cont),
        "discovery": tidy(discovery),
        "user": _fold_mean(folds, "all"),
        "user_new_artists": _fold_mean(folds, "new_artists"),
        "val_p": {k: v for k, v in val_res.items() if "[p=" in k},
        "val_blend": {k: v for k, v in val_res.items() if k.startswith("blend[")},
        "val_grid": {h.label: val_h.get(f"hybrid[{h.label}]") for h in GRID},
    }


def table_rows(results: dict, task: str) -> list[list[str]]:
    res = results.get(task, {})
    return [[ENGINE_LABELS.get(name, name)] + [f"{res[name][c]:.3f}" for c in METRIC_COLS]
            for name in ENGINES_ORDER if res.get(name)]
