"""Shared-playlist scores blended with ALS, and song facts answering a prompt before live lookups."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

from remi_music.als import ALSConfig, train_als
from remi_music.deezer import Deezer
from remi_music.embed import HashingEmbedder
from remi_music.evaluate import METRIC_COLS, EvalConfig, run_eval, split, table_rows
from remi_music.history import TasteProfile
from remi_music.intent import HeuristicIntentParser
from remi_music.item2vec import Item2VecConfig
from remi_music.itemmodel import Baskets, ItemModel, top_scaled
from remi_music.models import Candidate, Intent, Track
from remi_music.recommender import Recommender
from remi_music.web import language
from remi_music.web.engine import Ranking

from .fakes import FakeCatalog, fake_catalog
from .sample import sample_matcher
from .synthetic import NIGHT, PARTY, corpus

DAWN, MATE, TWIN, FAR = range(4)
NEW = Track("New", "Someone")


def small_model() -> ItemModel:
    """Playlists pair Dawn with Mate. The vectors and factors pair it with Twin instead."""
    songs = [("Dawn", "Band"), ("Mate", "Duo"), ("Twin", "Trio"), ("Far", "Choir")]
    raw = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], np.float32)
    m = ItemModel.build("als", [Track(*s).key for s in songs], raw, [(*s, 1000) for s in songs],
                        np.full(4, 3), center=False)
    m.factors, m.baskets = raw, Baskets.build([[DAWN, MATE]] * 3 + [[TWIN, FAR]] * 3, 4)
    return m


@pytest.mark.parametrize("playlists, played, weights, better, worse", [
    ([[0, 1], [2, 3]], [0], None, 1, 2),  # shares a playlist at all
    ([[0, 1], [0, 1], [0, 2], [2, 3]], [0], None, 1, 2),  # shares more of them
    ([[0, 1], [0, 2, 3, 4, 5, 6, 7]], [0], None, 1, 2),  # a short playlist is a closer link
    ([[0, 1], [0, 2], [2, 3], [2, 4], [2, 5]], [0], None, 1, 2),  # not just there because it's everywhere
    ([[0, 2], [1, 3]], [0, 1], [1.0, 0.2], 2, 3)])  # goes with the song you play most
def test_songs_score_by_the_company_they_keep(playlists, played, weights, better, worse):
    scores = Baskets.build(playlists, 8).scores(played, weights)
    assert len(scores) == 8 and scores[better] > scores[worse] >= 0


def test_scores_survive_empty_input_and_do_not_depend_on_units():
    for playlists, played in (([], [0]), ([[]], [1]), ([[0, 1]], [])):
        assert Baskets.build(playlists, 3).scores(played).tolist() == [0, 0, 0]
    once, loop = Baskets.build([[0, 1], [0, 2]], 3), Baskets.build([[0, 1, 1, 1], [0, 2]], 3)
    assert loop.scores([0]).tolist() == once.scores([0]).tolist()  # a song on repeat is still one song
    for nothing in (np.zeros(0), np.zeros(5), -np.ones(3)):
        assert top_scaled(nothing).tolist() == [0] * len(nothing)
    raw = np.array([4.0, 2.0, 1.0, -3.0])
    scaled = top_scaled(raw, top=2)
    np.testing.assert_allclose(scaled, top_scaled(1000 * raw, top=2))
    assert scaled[0] > scaled[1] > scaled[2] > scaled[3] == 0 and raw[3] == -3


def test_blend_adds_the_factor_model_to_shared_playlists():
    m, played = small_model(), [(DAWN, 1.0)]
    playlists, both = m.blend(played, factors=0), m.blend(played, factors=10)
    assert playlists[MATE] > playlists[TWIN] and both[TWIN] > both[MATE] > 0
    # Only relative weights count: a long history isn't a different taste.
    np.testing.assert_allclose(m.blend([(DAWN, 40.0), (FAR, 20.0)]), m.blend([(DAWN, 1.0), (FAR, 0.5)]))
    m.info["blend"] = 0.0  # the share chosen by `remi eval`
    np.testing.assert_allclose(m.blend(played), playlists)
    assert m.blend([]) is None
    m.baskets = None
    assert m.blend(played) is None


def test_history_counts_through_known_songs_and_their_artists():
    songs = [("Hit", "Band"), ("Single", "Band"), ("Album cut", "Band"), ("B-side", "Band"), ("Song", "Duo")]
    m = ItemModel.build("als", [Track(*s).key for s in songs], np.eye(5), [(*s, 1) for s in songs],
                        np.array([9, 7, 5, 3, 2]))
    taste = TasteProfile()
    for name, artist, weight in [("Song", "Duo", 4), ("Unreleased", "Band", 1), ("Demo", "Nobody", 2)]:
        taste.add(Track(name, artist), weight)
    rows = m.taste_rows(taste)
    assert rows[0] == (4, 4)  # a song you play keeps its weight
    assert {i for i, _ in rows[1:]} == {0, 1, 2} and all(0 < w < 4 for _, w in rows[1:])
    assert m.taste_rows(taste, max_songs=1) == rows[:1] and m.taste_rows(TasteProfile()) == []
    wanted = [Track("HIT", "band"), Track("Unreleased", "Band"), Track("Demo", "Nobody")]
    song, artist, unknown = m.lookup(np.array([8.0, 6.0, 4.0, 2.0, 1.0]), wanted)
    assert song == 8 and 2 < artist < 8 and unknown == 0


def test_saved_playlists_load_again_and_older_models_work_without_them(tmp_path):
    m, played = small_model(), [(DAWN, 1.0)]
    np.testing.assert_allclose(ItemModel.load(m.save(tmp_path / "new")).blend(played), m.blend(played))
    old = m.save(tmp_path / "old")
    with np.load(old / "vectors.npz") as saved:  # as written before playlists were kept
        arrays = {k: saved[k] for k in saved.files if not k.startswith("basket")}
    np.savez_compressed(old / "vectors.npz", vectors=m.vectors, **arrays)
    older = ItemModel.load(old)
    assert older.baskets is None and older.blend(played) is None
    np.testing.assert_allclose(older.vectors, m.vectors)


def test_als_training_keeps_its_playlists():
    m = train_als(corpus(60), ALSConfig(factors=8, iterations=2, backend="numpy")).item_model
    night, party = ([m.index[t.key] for t in side] for side in (NIGHT, PARTY))
    scores = m.baskets.scores(night[:2])
    assert len(scores) == len(m) and scores[night].min() > 0 and not scores[party].any()


@pytest.mark.parametrize("synced", [False, True])
@pytest.mark.parametrize("stored, partner", [(True, "Mate"), (False, "Twin")])
def test_recommender_follows_playlists_when_the_model_has_them(stored, partner, synced):
    model, taste = small_model(), TasteProfile(spotify_derived=synced)
    model.baskets = model.baskets if stored else None
    taste.add(Track("Dawn", "Band"), 1)
    rec = Recommender(fake_catalog(), HashingEmbedder(), taste, item_model=model)
    intent = Intent(seed_artists=["Band"], length=1, discovery=1)
    pool = rec.prepare(intent)
    assert [c.track.name for c in rec.select(pool, intent, mix=True)] == [partner]
    # History synced from Spotify never feeds the model, with or without playlists.
    assert any("emb_taste" in c.features for c in pool.candidates) is not synced


def test_blend_is_tuned_on_validation_playlists_only():
    cfg, playlists = EvalConfig(test_frac=0.25), corpus(160, size=12)
    i2v = Item2VecConfig(dim=8, epochs=2, sample=0, backend="numpy")
    als = ALSConfig(factors=8, iterations=3, backend="numpy")
    reported = {p.id for p in split(playlists, cfg.test_frac)[1][1::2]}
    scrambled = [replace(p, tracks=NIGHT[:6] + PARTY[:6]) if p.id in reported else p for p in playlists]
    result, other = (run_eval(x, None, cfg, i2v, als) for x in (playlists, scrambled))
    for choice in ("blend", "anchor_p", "default_engine", "best_hybrid", "val_blend"):
        assert result[choice] == other[choice]
    scores, tried = result["continuation"], result["val_blend"]
    assert scores["blend"] != other["continuation"]["blend"]  # only the report saw the difference
    chosen = tried[f"blend[als={result['blend']:g}]"]
    better = [m for m in tried.values() if m != chosen and all(m[c] >= chosen[c] for c in METRIC_COLS)]
    assert len(tried) > 1 and not better
    assert min(scores[e]["ndcg@10"] for e in ("neighbors", "blend")) > scores["popularity"]["ndcg@10"]
    assert {"shared playlists", "shared playlists + ALS"} <= {r[0] for r in table_rows(result, "discovery")}


def song(title, rank=100, artist=7, **extra):
    return {"id": rank, "title": title, "title_short": title.split(" (")[0], "rank": rank,
            "artist": {"id": artist, "name": "Band"}, **extra}


def deezer(**rows):
    """A client over canned rows, named by the last part of their path, and the paths it asked for."""
    asked, rows = [], {"artist": [{"id": 7, "name": "Band"}], **rows}

    def handler(request):
        asked.append(request.url.path)
        return httpx.Response(200, json={"data": rows.get(request.url.path.split("/")[-1], [])})

    return Deezer(transport=httpx.MockTransport(handler), min_interval=0), asked


@pytest.mark.parametrize("options, expected", [
    ({}, {"Hit", "Swear"}),
    ({"clean": True}, {"Hit"}),
    ({"seasonal": True}, {"Hit", "Swear", "Christmas Morning", "Snowed In"})])
def test_artist_songs_are_their_own_studio_recordings(options, expected):
    client, _ = deezer(top=[
        song("Hit (Live)", 900), song("Hit", 800), song("Swear", 700, explicit_lyrics=True),
        song("Christmas Morning", 600), song("Snowed In", 500, album={"title": "A Band Christmas"}),
        song("Another Band's Song", 400, artist=8), song("Club (Remix)", 300), song("Sketch (Demo)", 200),
        song("Encore", 100, album={"title": "Live in Paris"})])
    songs = client.artist_songs("Band", **options)
    assert {t.name for t in songs} == expected
    assert songs[0].deezer_id == 800  # the studio take, though the live one is more popular


def test_albums_are_read_only_for_a_short_chart():
    kinds = ["single", "album", "ep", "compilation", "album", "album", "album", "album"]
    albums = [{"id": n, "title": f"Record {n}", "record_type": kind} for n, kind in enumerate(kinds)]
    client, asked = deezer(top=[song(f"Song {i}", 100 + i) for i in range(40)], albums=albums)
    assert len(client.artist_songs("Band")) == 40 and not any("album" in path for path in asked)
    client, asked = deezer(top=[song("Hit", 500)], albums=albums,
                           tracks=[song("Deep", 50), song("Hit", 500), song("Sleeper", 700)])
    assert [t.name for t in client.artist_songs("Band")] == ["Sleeper", "Hit", "Deep"]
    read = [int(path.split("/")[2]) for path in asked if path.startswith("/album/")]
    assert 0 < len(read) <= 4 and {kinds[n] for n in read} <= {"album", "ep"}


def test_catalog_ids_tell_artists_with_the_same_name_apart():
    near = [{"id": 9, "name": "Band"}, {"id": 5, "name": "Friend"}, {"id": 6, "name": "Third"}]
    client, asked = deezer(top=[song("Ours", 900), song("Theirs", 800, artist=9)], related=near)
    assert [t.name for t in client.artist_songs("Band", 9)] == ["Theirs"]
    assert not any("search" in path for path in asked)  # the id was enough
    assert client.related("Band", limit=2) == [("Band", 9), ("Friend", 5)]
    assert client.artist_songs("Nobody") == client.related("Nobody") == []


@pytest.mark.parametrize("prompt", [
    "sad songs", "SAD SONGS!!! \N{LOUDLY CRYING FACE}", "songs like Drake", "80s disco for a party",
    "reggaeton en español", "sad " * 120])
def test_song_facts_read_a_prompt_without_the_old_parser(prompt):
    parser = Mock()
    intent, tracks = language.understand(prompt, sample_matcher(), fake_catalog(), parser, TasteProfile())
    assert intent.raw_prompt == prompt and tracks == [] and not parser.mock_calls


@pytest.mark.parametrize("prompt, matcher, seeds", [
    ("qzzzfxxxx", sample_matcher, []), ("Drake", lambda: None, ["Drake"])])
def test_old_parser_covers_the_rest_without_spotify(monkeypatch, prompt, matcher, seeds):
    parse, catalog = Mock(wraps=language.spotify_seeds), fake_catalog()
    monkeypatch.setattr(language, "spotify_seeds", parse)
    parser = HeuristicIntentParser(catalog.artist_exists)
    intent, _ = language.understand(prompt, matcher(), catalog, parser, TasteProfile())
    assert intent.seed_artists == seeds and intent.raw_prompt == prompt
    assert parse.call_count == 1 and parse.call_args.args[-1] is None  # where a Spotify client would go


def test_unknown_names_cost_few_lookups_and_an_outage_costs_only_the_name():
    matcher, catalog, taste = sample_matcher(), Mock(spec=["artist_exists"]), TasteProfile()
    catalog.artist_exists.return_value = None
    language.read("songs like Qwo Zub, Vex Oolu, Jaxo Pim, Zorb Nix and Quu Fex", matcher, catalog, taste)
    assert 0 < catalog.artist_exists.call_count <= 3
    catalog.artist_exists.side_effect = httpx.ConnectError("offline")
    assert "sad" in language.read("sad songs like Qwo Zub", matcher, catalog, taste).moods
    catalog.reset_mock()
    taste.add_artist("Qwo Zub", 1)  # an artist you already play needs no lookup
    assert language.read("songs like qwo zub", matcher, catalog, taste).seed_artists == ["Qwo Zub"]
    assert not catalog.mock_calls


def create(prompt, length, *found, matcher=sample_matcher, catalog=None, **options):
    """A mix where live lookups return the songs `found`, and what each lookup was asked for."""
    ranking, asked = Ranking(Path("unused"), matcher), []

    def look_up(catalog, embedder, taste, intent, *_, **options):
        asked.append((intent, options))
        return [Candidate(t, sources={"chart"}) for t in found]

    ranking.look_up = look_up
    intent = replace(sample_matcher().read(prompt), length=length, discovery=1.0)
    mix = ranking.playlist(catalog or fake_catalog(), HashingEmbedder(), TasteProfile(), intent, **options)
    return [c.track for c in mix], asked


def test_live_lookups_only_fill_what_the_song_facts_cannot(monkeypatch):
    monkeypatch.delenv("REMI_ATLAS", raising=False)
    catalog = Mock(spec=FakeCatalog)
    for length in (0, 1, 10):
        mix, asked = create("sad songs", length, catalog=catalog)
        assert len(mix) == length and not asked and not catalog.mock_calls
    facts, _ = create("trap songs", 40)  # more than the sample has
    mix, ((gap, options),) = create("trap songs", 40, facts[0], NEW, exclude_keys=("just::refreshed",))
    assert 0 < len(facts) < 40 and gap.length == 40 - len(facts)
    assert {"just::refreshed", *(t.key for t in facts)} <= set(options["exclude_keys"])
    assert mix == [*facts, NEW]


def test_filled_mix_has_no_repeats_or_excluded_artists(tmp_path, monkeypatch):
    monkeypatch.delenv("REMI_ATLAS", raising=False)
    intent = replace(sample_matcher().read("trap songs, no Drake"), length=25, discovery=1.0)
    ranking = Ranking(tmp_path, sample_matcher)
    mix = ranking.playlist(fake_catalog(), HashingEmbedder(), TasteProfile(), intent)
    facts = [bool(c.sources & {"atlas", "catalog"}) for c in mix]
    assert facts == sorted(facts, reverse=True) and 0 < sum(facts) < len(mix) <= 25
    assert len({c.track.key for c in mix}) == len(mix) and "Drake" not in {c.track.artist for c in mix}


@pytest.mark.parametrize("setting, prompt", [
    ("off", "sad songs"), ("OFF", "sad songs"), ("0", "sad songs"), ("on", "qzzzfxxxx")])
def test_lookups_answer_when_the_song_facts_are_off_or_no_help(monkeypatch, setting, prompt):
    monkeypatch.setenv("REMI_ATLAS", setting)
    load = Mock(side_effect=sample_matcher)
    for matcher in (load, None):  # None: a build without the song table
        mix, ((gap, _),) = create(prompt, 10, NEW, matcher=matcher)
        assert mix == [NEW] and gap.length == 10
    assert load.called is (setting == "on")
