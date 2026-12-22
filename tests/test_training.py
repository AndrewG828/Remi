import numpy as np

from remi_music.als import ALSConfig, train_als
from remi_music.item2vec import Item2VecConfig, train_item2vec, vocabulary

from .synthetic import NIGHT, PARTY, corpus


def _separation(m) -> tuple[float, float]:
    n = np.stack([m.vector(t) for t in NIGHT])
    p = np.stack([m.vector(t) for t in PARTY])
    within = (float((n @ n.T).mean()) + float((p @ p.T).mean())) / 2
    across = float((n @ p.T).mean())
    return within, across


def test_vocabulary_min_count():
    keys, meta, counts = vocabulary(corpus(), min_count=2)
    assert len(keys) == 32 and counts.min() >= 2 and list(counts) == sorted(counts, reverse=True)


def test_numpy_item2vec_separates_clusters():
    cfg = Item2VecConfig(dim=16, epochs=8, window=8, sample=0, lr=0.1, backend="numpy")
    m = train_item2vec(corpus(), cfg)
    assert m.info["backend"] == "numpy" and len(m) == 32
    within, across = _separation(m)
    assert within > across + 0.3


def test_numpy_als_separates_clusters_and_folds_in():
    m = train_als(corpus(), ALSConfig(factors=8, iterations=6, backend="numpy"))
    within, across = _separation(m.item_model)
    assert within > across + 0.3
    idx = [m.item_model.index[t.key] for t in NIGHT[:4]]
    scores = m.scores(m.fold_in(idx))
    top = set(np.argsort(-scores)[:12].tolist())
    night = {m.item_model.index[t.key] for t in NIGHT}
    assert len(top & night) >= 10
