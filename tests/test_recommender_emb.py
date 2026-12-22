"""Recommender with a learned item model (M2), on the fake catalog."""

import random

from remi_music.als import ALSConfig, train_als
from remi_music.collect import Playlist
from remi_music.embed import HashingEmbedder
from remi_music.history import TasteProfile
from remi_music.models import Intent, Track, norm
from remi_music.recommender import Recommender, Weights, make_recommender

from .fakes import fake_catalog

NIGHT = [("Marvins Room", "Drake"), ("Wicked Games", "The Weeknd"), ("Passionfruit", "Drake"),
         ("Come and See Me", "PARTYNEXTDOOR"), ("Break From Toronto", "PARTYNEXTDOOR"),
         ("After Hours", "The Weeknd"), ("No Idea", "Don Toliver"), ("Lose My Mind", "Don Toliver")]
PARTY = [("God's Plan", "Drake"), ("SICKO MODE", "Travis Scott"), ("Hotline Bling", "Drake"),
         ("Starboy", "The Weeknd"), ("Mask Off", "Future"), ("XO Tour Llif3", "Lil Uzi Vert"),
         ("fukumean", "Gunna"), ("goosebumps", "Travis Scott")]


def _corpus() -> list[Playlist]:
    rng = random.Random(1)
    out = []
    for i in range(80):
        night = i % 2 == 0
        pool = NIGHT if night else PARTY
        picks = rng.sample(pool, 6)
        tracks = [Track(n, a, listeners=1000) for n, a in picks]
        title = "late night drive" if night else "party hype"
        out.append(Playlist(f"p{i}", title, title, tracks))
    return out


def _model():
    return train_als(_corpus(), ALSConfig(factors=8, iterations=8, backend="numpy")).item_model


def _taste():
    taste = TasteProfile()
    for n, a in [("Marvins Room", "Drake"), ("Wicked Games", "The Weeknd"), ("God's Plan", "Drake"),
                 ("SICKO MODE", "Travis Scott")]:
        taste.add(Track(n, a), 1.0)
    return taste


def test_engine_property_and_default_weights():
    plain = Recommender(fake_catalog(), HashingEmbedder())
    assert plain.engine == "heuristic" and plain.cfg.weights.emb == 0
    rec = Recommender(fake_catalog(), HashingEmbedder(), item_model=_model())
    assert rec.engine == "als"
    assert rec.cfg.weights == Weights.with_model() and rec.cfg.weights.pop == 0


def test_missing_seed_vector_does_not_fill_playlist_with_unrelated_history():
    rec = Recommender(fake_catalog(), HashingEmbedder(), _taste(), item_model=_model())
    seed = Track("car crash", "jigitz", spotify_uri="spotify:track:test")
    out = rec.playlist(Intent(seed_artists=["jigitz"], discovery=1), (seed,))
    assert [c.track.spotify_uri for c in out] == [seed.spotify_uri]


def test_unrecognized_artist_vibes_does_not_silently_become_for_you():
    import pytest

    rec = Recommender(fake_catalog(), HashingEmbedder(), _taste())
    with pytest.raises(ValueError, match="artist spelling"):
        rec.playlist(Intent(raw_prompt="zzzunknown vibes", discovery=1))


def test_discovery_enforces_requested_mix_after_ranking():
    from remi_music.models import Candidate

    taste = TasteProfile(spotify_derived=True)
    tracks = [Track(f"song {i}", "artist") for i in range(60)]
    for t in tracks[:10]:
        taste.add(t, 1)
    rec = Recommender(fake_catalog(), HashingEmbedder(), taste)
    archive = {t.key for t in tracks[10:30]}
    cands = [Candidate(t, score=float(i)) for i, t in enumerate(tracks)]
    for value, expected in [(0, 0), (.25, 6), (.5, 13), (.75, 19), (1, 25)]:
        intent = Intent(discovery=value, length=25)
        result = rec._discovery_mix(cands, intent, {}, (), lambda t: t.key in archive)
        assert len({c.track.key for c in result}) == 25
        assert sum(not taste.knows(c.track) and c.track.key not in archive for c in result) == expected


def test_without_model_scores_match_m1():
    intent = Intent(moods=["late night"], length=8)
    a = Recommender(fake_catalog(), HashingEmbedder(), _taste()).playlist(intent)
    b = Recommender(fake_catalog(), HashingEmbedder(), _taste(), item_model=None).playlist(intent)
    assert [(c.track.key, round(c.score, 6)) for c in a] == [(c.track.key, round(c.score, 6)) for c in b]
    assert all("emb" not in c.features for c in a)


def test_mood_only_prompt_demotes_party_hits_with_model():
    intent = Intent(moods=["late night"], length=10)
    rec = Recommender(fake_catalog(), HashingEmbedder(), _taste(), item_model=_model())
    out = rec.playlist(intent)
    names = [c.track.name for c in out]
    assert {"Marvins Room", "Wicked Games"} & set(names[:4])
    top5 = {c.track.name for c in sorted(out, key=lambda c: -c.score)[:5]}
    assert not top5 & {n for n, _ in PARTY}  # M1 alone ranks Starboy #2 here
    ranks = {c.track.name: i for i, c in enumerate(sorted(out, key=lambda c: -c.score))}
    night = [ranks[n] for n, _ in NIGHT if n in ranks]
    party = [ranks[n] for n, _ in PARTY if n in ranks]
    assert night and (not party or min(night) < min(party))
    assert sum(night) / len(night) < (sum(party) / len(party) if party else 99)
    assert any("emb" in c.sources for c in out)  # learned neighbors joined the pool
    assert all("emb" in c.features for c in out)


def test_seeded_prompt_stays_in_neighborhood_with_model():
    intent = Intent(seed_artists=["Don Toliver", "Drake"], moods=["late night"], length=10)
    out = Recommender(fake_catalog(), HashingEmbedder(), item_model=_model()).playlist(intent)
    assert "taylor swift" not in {norm(c.track.artist) for c in out}


def test_recommend_with_model_excludes_artists_and_runs():
    out = Recommender(fake_catalog(), HashingEmbedder(), _taste(), item_model=_model()).recommend(6)
    assert len(out) == 6


def test_make_recommender_engines(tmp_path):
    catalog, emb = fake_catalog(), HashingEmbedder()
    assert make_recommender(catalog, emb, None, tmp_path, "auto").engine == "heuristic"
    _model().save(tmp_path / "models" / "als")
    assert make_recommender(catalog, emb, None, tmp_path, "auto").engine == "als"
    assert make_recommender(catalog, emb, None, tmp_path, "heuristic").engine == "heuristic"
    for bad in ("item2vec", "nope"):
        try:
            make_recommender(catalog, emb, None, tmp_path, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
