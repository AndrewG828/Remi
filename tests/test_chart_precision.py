import httpx
import pytest

from remi_music.deezer import Deezer


def chart(titles, songs):
    calls = []

    def handler(req):
        calls.append(req.url.path)
        if req.url.path == "/search/playlist":
            rows = [{"id": pid, "title": title, "nb_tracks": count} for pid, title, count in titles]
        else:
            assert req.url.params["limit"] == "100"
            rows = [{"title": name, "rank": rank, "artist": {"name": "Artist"}}
                    for name, rank in songs]
        return httpx.Response(200, json={"data": rows})

    return Deezer(transport=httpx.MockTransport(handler), min_interval=0), calls


def test_conditioned_chart_requires_both_artist_and_mood_before_fetching():
    catalog, calls = chart([
        (1, "Late night", 300), (2, "Don Toliver", 250), (3, "Late night Don Toliverish", 100),
        (4, "Late-night Don Toliver mix", 12), (5, "Late night Don Toliver", 0),
        (4, "Late-night Don Toliver mix", 12),
    ], [("Song", 20)])
    assert catalog.tag_top_tracks("late night Don Toliver")[0].name == "Song"
    assert calls == ["/search/playlist", "/playlist/4/tracks"]


def test_no_verified_title_does_not_backfill_with_unrelated_charts():
    catalog, calls = chart([(1, "Chocolate night", 20), (2, "Night", 20)], [("Song", 1)])
    assert catalog.tag_top_tracks("late night") == []
    assert catalog.tag_top_tracks("!!!") == []
    assert catalog.tag_top_tracks("night", limit=0) == []
    assert calls == ["/search/playlist"]


@pytest.mark.parametrize(("tag", "title"), [
    ("hip-hop", "HIPHOP Classics"), ("rnb", "R&B"), ("lo-fi", "Lofi Beats"), ("k-pop", "Kpop"),
    ("electronic", "Top EDM"), ("drum and bass", "DnB"), ("dancehall", "Dance Hall"),
    ("東京", "東京 ポップ"),
])
def test_genre_spellings_preserve_positive_evidence(tag, title):
    catalog, calls = chart([(1, "Workout", 500), (2, title, 25)], [("Song", 1)])
    assert catalog.tag_top_tracks(tag, playlists=1)
    assert calls == ["/search/playlist", "/playlist/2/tracks"]


def test_repeats_within_one_playlist_do_not_outvote_popularity():
    catalog, _ = chart([(1, "Chill", 3)], [("Repeat", 1), ("Repeat", 1), ("Popular", 2)])
    assert [t.name for t in catalog.tag_top_tracks("chill")] == ["Popular", "Repeat"]


def test_quota_exhaustion_is_not_cached(monkeypatch):
    sleeps, calls = [], []
    monkeypatch.setattr("remi_music.deezer.time.sleep", sleeps.append)

    def handler(req):
        calls.append(req.url.path)
        if len(calls) <= 4:
            return httpx.Response(200, json={"error": {"code": 4, "message": "Quota exceeded"}})
        return httpx.Response(200, json={"data": []})

    catalog = Deezer(transport=httpx.MockTransport(handler), min_interval=0)
    with pytest.raises(RuntimeError, match="Quota exceeded"):
        catalog.tag_top_tracks("chill")
    assert sleeps == [1, 2, 3]
    assert catalog.tag_top_tracks("chill") == []
    assert catalog.tag_top_tracks("chill") == []
    assert calls == ["/search/playlist"] * 5
