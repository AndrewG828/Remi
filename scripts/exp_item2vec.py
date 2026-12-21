"""item2vec hyperparameter sweep on validation playlists (continuation task).

Usage: python scripts/exp_item2vec.py   (needs THEMUSIC_HOME data; [ml] extra for gensim)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from themusic.als import train_als
from themusic.collect import history_sequences, read_playlists
from themusic.evaluate import EvalConfig, Scorer, continuation, split
from themusic.history import TasteProfile
from themusic.item2vec import Item2VecConfig, train_item2vec

home = Path(os.getenv("THEMUSIC_HOME", "~/.themusic")).expanduser()
pls = read_playlists(home / "data" / "playlists.jsonl")
taste = TasteProfile.load(home / "history.json")
train, test = split(pls, 0.1)
val = test[:600][::2]
corpus = train + history_sequences(taste)
als = train_als(corpus)
P = (1.0, 2.0, 3.0, 5.0)

CONFIGS = {
    "default (w10 e15 d64 s1e-3)": Item2VecConfig(),
    "w50 e30": Item2VecConfig(window=50, epochs=30),
    "w50 e30 s1e-4": Item2VecConfig(window=50, epochs=30, sample=1e-4),
    "w50 e30 s1e-4 d128": Item2VecConfig(window=50, epochs=30, sample=1e-4, dim=128),
    "w50 e30 s1e-4 d128 neg15": Item2VecConfig(window=50, epochs=30, sample=1e-4, dim=128, negative=15),
    "w50 e30 s1e-5 d128": Item2VecConfig(window=50, epochs=30, sample=1e-5, dim=128),
    "numpy w50 e5 s1e-4 d128": Item2VecConfig(window=50, epochs=5, sample=1e-4, dim=128, backend="numpy",
                                              lr=0.05),
}
only = sys.argv[1:]
for name, cfg in CONFIGS.items():
    if only and not any(o in name for o in only):
        continue
    t0 = time.time()
    m = train_item2vec(corpus, cfg)
    dt = time.time() - t0
    res = continuation(Scorer(m, als), val, EvalConfig(), p_grid=P)
    c = res["item2vec"]
    parts = [f"centroid {c['ndcg@10']:.3f}/{c['recall@50']:.3f}"]
    for p in P:
        r = res[f"item2vec_knn[p={p:g}]"]
        parts.append(f"p{p:g} {r['ndcg@10']:.3f}/{r['recall@50']:.3f}")
    print(f"{name:30s} {m.info['backend']:6s} {dt:5.0f}s | ndcg@10/R@50: " + " | ".join(parts), flush=True)
a = res["als"]
print(f"ALS fold-in reference: {a['ndcg@10']:.3f}/{a['recall@50']:.3f}; " + " | ".join(
    f"als p{p:g} {res[f'als_knn[p={p:g}]']['ndcg@10']:.3f}/{res[f'als_knn[p={p:g}]']['recall@50']:.3f}"
    for p in P))
