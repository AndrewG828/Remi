"""Implicit-feedback ALS (Hu, Koren & Volinsky, 2008) on the playlist x song matrix.

Every (playlist, song) membership is an observation with confidence
c = 1 + alpha; everything else is a weak zero. Alternating least squares finds
playlist factors X and song factors Y minimizing
    sum_ui c_ui (p_ui - x_u . y_i)^2 + reg (|X|^2 + |Y|^2).

Uses the `implicit` library when installed (`[ml]` extra), else a clean numpy
implementation (exact per-row solves using the YtY trick).

`fold_in` computes a vector for a new "user" (your listening history, or the
visible part of a test playlist) without retraining: one half-step of ALS.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .collect import Playlist
from .item2vec import vocabulary
from .itemmodel import ItemModel


@dataclass
class ALSConfig:
    factors: int = 64
    reg: float = 0.05
    alpha: float = 20.0
    iterations: int = 15
    min_count: int = 2
    seed: int = 7
    backend: str = "auto"  # "auto" | "implicit" | "numpy"


@dataclass
class ALSModel:
    """Raw factors (for dot-product scoring) plus the ItemModel view (cosine)."""

    item_factors: np.ndarray  # (n_items, f)
    reg: float
    alpha: float
    item_model: ItemModel

    def fold_in(self, item_idx: Sequence[int], weights: Sequence[float] | None = None) -> np.ndarray:
        y = self.item_factors
        f = y.shape[1]
        idx = np.asarray(item_idx, dtype=int)
        if len(idx) == 0:
            return np.zeros(f, np.float32)
        w = np.ones(len(idx)) if weights is None else np.asarray(weights, float)
        c = 1.0 + self.alpha * w
        yu = y[idx]
        a = y.T @ y + (yu.T * (c - 1)) @ yu + self.reg * np.eye(f)
        b = (yu.T * c).sum(axis=1)
        return np.linalg.solve(a, b).astype(np.float32)

    def scores(self, user_vec: np.ndarray) -> np.ndarray:
        return self.item_factors @ user_vec


def _csr(sentences: list[list[int]], n_items: int) -> tuple[np.ndarray, np.ndarray]:
    rows = [np.array(sorted(set(s)), dtype=np.int64) for s in sentences]
    indptr = np.zeros(len(rows) + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(r) for r in rows])
    indices = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    return indptr, indices


def _transpose(indptr: np.ndarray, indices: np.ndarray, n_cols: int) -> tuple[np.ndarray, np.ndarray]:
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    order = np.argsort(indices, kind="stable")
    t_indices = rows[order]
    t_indptr = np.zeros(n_cols + 1, np.int64)
    np.add.at(t_indptr, indices + 1, 1)
    return np.cumsum(t_indptr), t_indices


def _half_step(fixed: np.ndarray, indptr: np.ndarray, indices: np.ndarray, reg: float, alpha: float,
               out_rows: int) -> np.ndarray:
    f = fixed.shape[1]
    gram = fixed.T @ fixed + reg * np.eye(f)
    out = np.zeros((out_rows, f), np.float64)
    for u in range(out_rows):
        idx = indices[indptr[u]:indptr[u + 1]]
        if len(idx) == 0:
            continue
        yu = fixed[idx]
        a = gram + alpha * (yu.T @ yu)
        b = (1.0 + alpha) * yu.sum(axis=0)
        out[u] = np.linalg.solve(a, b)
    return out


def _train_numpy(sentences, n_items, cfg: ALSConfig, log) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed)
    indptr, indices = _csr(sentences, n_items)
    t_indptr, t_indices = _transpose(indptr, indices, n_items)
    y = rng.normal(0, 0.01, (n_items, cfg.factors))
    for it in range(cfg.iterations):
        x = _half_step(y, indptr, indices, cfg.reg, cfg.alpha, len(sentences))
        y = _half_step(x, t_indptr, t_indices, cfg.reg, cfg.alpha, n_items)
        log(f"  ALS iteration {it + 1}/{cfg.iterations}")
    return y.astype(np.float32)


def _train_implicit(sentences, n_items, cfg: ALSConfig) -> np.ndarray:
    import scipy.sparse as sp
    from implicit.als import AlternatingLeastSquares
    from threadpoolctl import threadpool_limits

    indptr, indices = _csr(sentences, n_items)
    data = np.full(len(indices), cfg.alpha, dtype=np.float32)  # implicit uses c = 1 + data
    m = sp.csr_matrix((data, indices, indptr), shape=(len(sentences), n_items))
    # implicit's own threads do the work; BLAS threads on top of them only thrash. Limiting
    # before construction also silences its "OpenBLAS is configured to use N threads" warning.
    with threadpool_limits(1, "blas"):
        model = AlternatingLeastSquares(factors=cfg.factors, regularization=cfg.reg, alpha=1.0,
                                        iterations=cfg.iterations, random_state=cfg.seed,
                                        calculate_training_loss=False)
        model.fit(m, show_progress=False)
    y = model.item_factors
    return np.asarray(y.to_numpy() if hasattr(y, "to_numpy") else y, dtype=np.float32)


def train_als(playlists: Sequence[Playlist], cfg: ALSConfig | None = None,
              log: Callable[[str], None] | None = None) -> ALSModel:
    cfg = cfg or ALSConfig()
    log = log or (lambda _m: None)
    keys, meta, counts = vocabulary(playlists, cfg.min_count)
    if not keys:
        raise ValueError("No songs appear in enough playlists to train on. Run `themusic collect`.")
    index = {k: i for i, k in enumerate(keys)}
    sentences = [[index[k] for k in p.keys if k in index] for p in playlists]
    sentences = [s for s in sentences if s]
    backend = cfg.backend
    if backend == "auto":
        try:
            import implicit  # noqa: F401

            backend = "implicit"
        except ImportError:
            backend = "numpy"
    log(f"ALS: {len(keys)} songs, {len(sentences)} playlists, backend={backend}")
    y = _train_implicit(sentences, len(keys), cfg) if backend == "implicit" else _train_numpy(
        sentences, len(keys), cfg, log)
    texts = [(f"{p.query} {p.title}", p.keys) for p in playlists]
    im = ItemModel.build("als", keys, y, [meta[k] for k in keys], counts, texts,
                         info={"backend": backend, "playlists": len(sentences), "dim": cfg.factors,
                               "alpha": cfg.alpha, "reg": cfg.reg})
    return ALSModel(item_factors=y, reg=cfg.reg, alpha=cfg.alpha, item_model=im)


def save_als(model: ALSModel, directory) -> None:
    model.item_model.save(directory)
    np.save(directory / "item_factors.npy", model.item_factors)
