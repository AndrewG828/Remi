import numpy as np

from remi_music.history import TasteProfile
from remi_music.itemmodel import ItemModel, engine_status, load_item_model
from remi_music.models import Track, norm

from .synthetic import NIGHT, PARTY, cluster_model


def test_save_load_roundtrip(tmp_path):
    m = cluster_model()
    m.save(tmp_path / "models" / "als")
    m2 = ItemModel.load(tmp_path / "models" / "als")
    assert m2.keys == m.keys and m2.name == "als"
    np.testing.assert_allclose(m2.vectors, m.vectors)
    assert set(m2.artist_vectors) == set(m.artist_vectors)
    assert set(m2.tag_vectors) == set(m.tag_vectors)
    assert m2.meta[0] == m.meta[0]


def test_load_item_model_and_engine_status(tmp_path):
    assert load_item_model(tmp_path) is None
    assert engine_status(tmp_path)["default"] == "heuristic"
    cluster_model("item2vec").save(tmp_path / "models" / "item2vec")
    assert load_item_model(tmp_path).name == "item2vec"
    cluster_model("als").save(tmp_path / "models" / "als")
    assert load_item_model(tmp_path, "auto").name == "als"  # ALS preferred
    assert load_item_model(tmp_path, "item2vec").name == "item2vec"
    assert load_item_model(tmp_path, "heuristic") is None
    st = engine_status(tmp_path)
    assert st["default"] == "als" and set(st["engines"]) == {"als", "item2vec"}


def test_neighbors_stay_in_cluster():
    m = cluster_model()
    q = m.vector(NIGHT[0])
    nb = m.neighbors(q, k=10, exclude={NIGHT[0].key})
    assert len(nb) == 10 and all(t.key in {n.key for n in NIGHT} for t, _ in nb)
    # anchor form and artist exclusion
    nb = m.neighbors(m.vectors[[0, 1]], k=5, exclude_artists={norm("Night Artist 2")})
    assert all(norm(t.artist) != "night artist 2" for t, _ in nb)


def test_vector_falls_back_to_artist():
    m = cluster_model()
    unseen = Track("brand new song", "Night Artist 1")
    v = m.vector(unseen)
    assert v is not None and float(v @ m.vector(NIGHT[1])) > 0.5
    assert m.vector(Track("x", "Nobody")) is None
    mat, found = m.matrix([unseen, Track("x", "Nobody")])
    assert found.tolist() == [True, False]


def test_tag_vectors_learned_from_playlist_titles():
    m = cluster_model()
    night = m.tags_centroid(["late night"])
    party = m.tags_centroid(["party"])
    assert night is not None and party is not None
    assert m.vector(NIGHT[3]) @ night > m.vector(PARTY[3]) @ night
    assert m.vector(PARTY[3]) @ party > m.vector(NIGHT[3]) @ party


def test_multi_anchor_keeps_each_corner_of_taste():
    m = cluster_model()
    taste = TasteProfile()
    for t in NIGHT[:3] + PARTY[:3]:
        taste.add(t, 1.0)
    anchors, w = m.taste_anchors(taste)
    assert anchors.shape == (6, m.dim)
    s = m.anchor_scores(anchors, w, p=3)
    # both clusters score well above zero, unlike a centroid that sits between them
    assert s[m.index[NIGHT[5].key]] > 0.2 and s[m.index[PARTY[5].key]] > 0.2
    assert m.anchor_scores(np.zeros((0, m.dim))).shape == (len(m),)


def test_als_factors_roundtrip_and_fold_in(tmp_path):
    from remi_music.als import ALSConfig, train_als

    from .synthetic import corpus

    m = train_als(corpus(), ALSConfig(factors=8, iterations=5, backend="numpy")).item_model
    assert m.factors is not None
    m.save(tmp_path / "als")
    m2 = ItemModel.load(tmp_path / "als")
    np.testing.assert_allclose(m2.factors, m.factors)
    taste = TasteProfile()
    for t in NIGHT[:4]:
        taste.add(t, 1.0)
    u = m2.fold_in(taste)
    scores = m2.factors @ u
    assert scores[m2.index[NIGHT[8].key]] > scores[m2.index[PARTY[8].key]]
    f = m2.factor_matrix([Track("unseen", "Night Artist 1"), Track("x", "Nobody")])
    assert f[0] @ u > 0 and not f[1].any()
    assert cluster_model().fold_in(taste) is None  # no factors -> no fold-in
