import numpy as np

from remi_music.als import ALSConfig
from remi_music.evaluate import (
    EvalConfig,
    HybridWeights,
    Query,
    Scorer,
    metrics,
    run_eval,
    split,
    table_rows,
    train_models,
    user_folds,
)
from remi_music.history import TasteProfile
from remi_music.item2vec import Item2VecConfig

from .synthetic import NIGHT, corpus

SMALL = (Item2VecConfig(dim=8, epochs=2, sample=0, backend="numpy"),
         ALSConfig(factors=8, iterations=2, backend="numpy"))


def test_metrics_perfect_and_miss():
    s = np.array([0.9, 0.8, 0.1, 0.0, 0.5])
    m = metrics(s, hidden={0, 1}, exclude=[], ks=(2,))
    assert m["recall@2"] == 1.0 and abs(m["ndcg@2"] - 1.0) < 1e-9
    m = metrics(s, hidden={3}, exclude=[0], ks=(2,))
    assert m["recall@2"] == 0.0 and m["ndcg@2"] == 0.0
    m = metrics(s, hidden={4}, exclude=[0, 1], ks=(1,))  # excluded songs don't take slots
    assert m["recall@1"] == 1.0


def test_split_is_deterministic():
    pls = corpus(200)
    a, b = split(pls, 0.2)
    a2, b2 = split(list(reversed(pls)), 0.2)
    assert {p.id for p in b} == {p.id for p in b2} and len(a) + len(b) == 200 and 0 < len(b) < 80


def test_user_folds_partition_without_leaks():
    taste = TasteProfile()
    for i, t in enumerate(NIGHT):
        taste.add(t, 1.0 + i)
    folds = user_folds(taste, 4, seed=1)
    held = [k for _, h in folds for k in h]
    assert sorted(held) == sorted(taste.tracks)
    for train, h in folds:
        assert not set(h) & set(train.track_weights)


def test_run_eval_end_to_end_numpy():
    taste = TasteProfile()
    for t in NIGHT[:12]:
        taste.add(t, 1.0)
    res = run_eval(corpus(160, size=12), taste, EvalConfig(test_frac=0.25, user_folds=3, top_artists=1),
                   Item2VecConfig(dim=8, epochs=3, window=8, sample=0, lr=0.1, backend="numpy"),
                   ALSConfig(factors=8, iterations=3, backend="numpy"))
    cont = res["continuation"]
    assert cont["_n"]["in_vocab"] <= cont["_n"]["total_tracks"]
    assert res["discovery"]["_n"]["playlists"] <= cont["_n"]["playlists"]
    assert cont["_n"]["playlists"] > 0
    assert cont["als"]["recall@10"] > cont["popularity"]["recall@10"]
    assert res["default_engine"] in ("als", "item2vec") and set(res["anchor_p"]) == {"als", "item2vec"}
    best = max(res["val_blend"].values(), key=lambda m: m["ndcg@10"] + m["ndcg@50"])
    assert res["val_blend"][f"blend[als={res['blend']:g}]"] == best
    assert res["user"]["_n"]["folds"] == 3
    assert "hybrid" in res["user"] and "new_artists" not in res["user"]
    rows = table_rows(res, "continuation")
    assert rows[0][0] == "popularity" and len(rows[0]) == 5


def test_a_model_saved_without_playlists_ranks_by_its_factors():
    i2v, als = train_models(corpus(60), *SMALL, print)
    query, only_emb = Query([0, 1], [1.0, 0.5], {}), HybridWeights(taste=0.0, pop=0.0)
    for engine in ("blend", "als"):
        scores = Scorer(i2v, als).all(query, [only_emb])
        low, high = scores[engine].min(), scores[engine].max()
        assert np.allclose(scores[f"hybrid[{only_emb.label}]"], (scores[engine] - low) / (high - low))
        als.item_model.baskets = None
    assert "blend" not in scores


def test_tuning_keeps_the_defaults_when_no_playlist_can_be_scored():
    res = run_eval(corpus(60, size=8), None, EvalConfig(test_frac=0.25), *SMALL)  # it takes 10 known songs
    assert res["val_p"] == res["val_blend"] == {}
    assert res["anchor_p"] == {"item2vec": 3.0, "als": 3.0} and res["blend"] == 0.6
    assert res["default_engine"] == "blend" and HybridWeights(**res["best_hybrid"]) == HybridWeights()


def test_synced_history_never_enters_training_or_evaluation():
    import pytest

    from remi_music.collect import history_sequences

    profile = TasteProfile.from_json({"artist_weights": {}, "track_weights": {}, "tracks": {}})
    with pytest.raises(ValueError, match="Spotify"):
        run_eval([], profile)
    with pytest.raises(ValueError, match="Spotify"):
        history_sequences(profile)


def test_full_vocabulary_cutoff_keeps_last_item():
    assert metrics(np.array([2., 1.]), {1}, [], (2,))["recall@2"] == 1.0
