"""item2vec: word2vec skip-gram with negative sampling where sentences are playlists.

Songs that keep showing up in the same playlists end up with similar vectors
(Barkan & Koenigstein, 2016). Playlists are mostly unordered, so each epoch
reshuffles them and uses a wide window.

Uses gensim when installed (`pip install -e ".[ml]"`), otherwise a small
vectorized numpy SGNS that's plenty for a few thousand playlists.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .collect import Playlist
from .itemmodel import ItemModel


@dataclass
class Item2VecConfig:
    # Defaults from scripts/exp_item2vec.py (validation playlists): a window as wide as
    # the playlist (order is mostly meaningless), more epochs, stronger downsampling
    # of mega hits and more negatives each helped a little; dim 64 vs 128 was a wash.
    dim: int = 128
    window: int = 50
    negative: int = 15
    epochs: int = 30
    min_count: int = 2
    sample: float = 1e-4  # downsample very frequent songs (mega hits)
    lr: float = 0.025
    seed: int = 7
    backend: str = "auto"  # "auto" | "gensim" | "numpy"


def vocabulary(playlists: Sequence[Playlist], min_count: int) -> tuple[list[str], dict, np.ndarray]:
    counts: Counter[str] = Counter()
    meta: dict[str, tuple[str, str, int]] = {}
    for p in playlists:
        for t in p.tracks:
            counts[t.key] += 1
            old = meta.get(t.key)
            if old is None or t.listeners > old[2]:
                meta[t.key] = (t.name, t.artist, t.listeners)
    keys = sorted((k for k, c in counts.items() if c >= min_count), key=lambda k: (-counts[k], k))
    return keys, meta, np.array([counts[k] for k in keys], dtype=np.int32)


def train_item2vec(playlists: Sequence[Playlist], cfg: Item2VecConfig | None = None,
                   log: Callable[[str], None] | None = None) -> ItemModel:
    cfg = cfg or Item2VecConfig()
    log = log or (lambda _m: None)
    keys, meta, counts = vocabulary(playlists, cfg.min_count)
    if not keys:
        raise ValueError("No songs appear in enough playlists to train on. Run `themusic collect`.")
    index = {k: i for i, k in enumerate(keys)}
    sentences = [[index[k] for k in p.keys if k in index] for p in playlists]
    sentences = [s for s in sentences if len(s) >= 2]

    backend = cfg.backend
    if backend == "auto":
        try:
            import gensim  # noqa: F401

            backend = "gensim"
        except ImportError:
            backend = "numpy"
    log(f"item2vec: {len(keys)} songs, {len(sentences)} playlists, backend={backend}")
    raw = _train_gensim(sentences, len(keys), cfg) if backend == "gensim" else _train_numpy(
        sentences, counts, cfg, log)

    texts = [(f"{p.query} {p.title}", p.keys) for p in playlists]
    return ItemModel.build("item2vec", keys, raw, [meta[k] for k in keys], counts, texts,
                           info={"backend": backend, "playlists": len(sentences), "dim": cfg.dim,
                                 "epochs": cfg.epochs})


class _Shuffled:
    """Re-iterable corpus that reshuffles song order inside each playlist every epoch."""

    def __init__(self, sentences: list[list[int]], seed: int):
        self.sentences = sentences
        self.rng = random.Random(seed)

    def __iter__(self):
        order = list(range(len(self.sentences)))
        self.rng.shuffle(order)
        for i in order:
            s = [str(x) for x in self.sentences[i]]
            self.rng.shuffle(s)
            yield s


def _train_gensim(sentences: list[list[int]], n: int, cfg: Item2VecConfig) -> np.ndarray:
    from gensim.models import Word2Vec

    m = Word2Vec(vector_size=cfg.dim, window=cfg.window, min_count=1, sg=1, negative=cfg.negative,
                 sample=cfg.sample, alpha=cfg.lr, seed=cfg.seed, workers=4, ns_exponent=0.75)
    corpus = _Shuffled(sentences, cfg.seed)
    m.build_vocab(corpus)
    m.train(corpus, total_examples=len(sentences), epochs=cfg.epochs)
    out = np.zeros((n, cfg.dim), np.float32)
    for i in range(n):
        if str(i) in m.wv.key_to_index:
            out[i] = m.wv[str(i)]
    return out


def _train_numpy(sentences: list[list[int]], counts: np.ndarray, cfg: Item2VecConfig,
                 log: Callable[[str], None], batch: int = 4096) -> np.ndarray:
    """Minibatch SGNS. Same objective as word2vec: log s(u.v) + sum log s(-u.v_neg)."""
    rng = np.random.default_rng(cfg.seed)
    n, d = len(counts), cfg.dim
    w_in = ((rng.random((n, d)) - 0.5) / d).astype(np.float32)
    w_out = np.zeros((n, d), np.float32)
    total = counts.sum()
    freq = counts / total
    keep = np.minimum(1.0, np.sqrt(cfg.sample / freq) + cfg.sample / freq) if cfg.sample else np.ones(n)
    noise = counts ** 0.75
    noise = noise / noise.sum()
    noise_cdf = np.cumsum(noise)

    def pairs() -> tuple[np.ndarray, np.ndarray]:
        cs, xs = [], []
        for s in sentences:
            arr = np.array(s)
            arr = arr[rng.random(len(arr)) < keep[arr]]
            if len(arr) < 2:
                continue
            rng.shuffle(arr)
            m = len(arr)
            for off in range(1, min(cfg.window, m - 1) + 1):
                cs += [arr[:-off], arr[off:]]
                xs += [arr[off:], arr[:-off]]
        if not cs:
            return np.zeros(0, int), np.zeros(0, int)
        return np.concatenate(cs), np.concatenate(xs)

    for epoch in range(cfg.epochs):
        center, ctx = pairs()
        perm = rng.permutation(len(center))
        center, ctx = center[perm], ctx[perm]
        lr = cfg.lr * (1 - epoch / cfg.epochs) + 1e-4
        loss = 0.0
        for b in range(0, len(center), batch):
            c, o = center[b:b + batch], ctx[b:b + batch]
            negs = np.searchsorted(noise_cdf, rng.random((len(c), cfg.negative)))
            targets = np.concatenate([o[:, None], negs], axis=1)  # (B, 1+k)
            labels = np.zeros(targets.shape, np.float32)
            labels[:, 0] = 1.0
            u = w_in[c]  # (B, d)
            v = w_out[targets]  # (B, 1+k, d)
            score = np.einsum("bd,bkd->bk", u, v)
            sig = 1.0 / (1.0 + np.exp(-np.clip(score, -10, 10)))
            g = (labels - sig) * lr  # gradient ascent on log-likelihood
            loss -= float(np.log(np.where(labels > 0, sig, 1 - sig) + 1e-7).sum())
            # Summed minibatch updates for a song that appears many times in one batch
            # act like one huge step (and diverge on small vocabularies). Scale each
            # row's total by 1/sqrt(occurrences): a middle ground between plain
            # summing (sequential SGD's speed) and averaging (stable but slow).
            _scaled_add(w_in, c, np.einsum("bk,bkd->bd", g, v))
            _scaled_add(w_out, targets.ravel(), (g[:, :, None] * u[:, None, :]).reshape(-1, d))
        log(f"  epoch {epoch + 1}/{cfg.epochs} loss/pair={loss / max(len(center), 1):.3f}")
    return w_in


def _scaled_add(w: np.ndarray, rows: np.ndarray, updates: np.ndarray) -> None:
    """w[r] += sum of updates for r / sqrt(#updates for r)."""
    uniq, inv, cnt = np.unique(rows, return_inverse=True, return_counts=True)
    acc = np.zeros((len(uniq), w.shape[1]), w.dtype)
    np.add.at(acc, inv, updates)
    w[uniq] += acc / np.sqrt(cnt)[:, None].astype(w.dtype)
