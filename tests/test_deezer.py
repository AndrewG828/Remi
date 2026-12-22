import httpx

from remi_music.deezer import Deezer
from remi_music.embed import HashingEmbedder
from remi_music.models import Intent, Track, norm
from remi_music.recommender import Recommender

ARTISTS = {"drake": (1, "Drake"), "don toliver": (2, "Don Toliver"), "ed sheeran": (3, "Ed Sheeran")}


def _row(title, artist, rank=500_000):
    return {"title": title, "title_short": title, "rank": rank, "artist": {"name": artist}}


def handler(req: httpx.Request) -> httpx.Response:
    path, q = req.url.path, dict(req.url.params)
    if path == "/search/artist":
        hit = ARTISTS.get(q["q"].lower())
        return httpx.Response(200, json={"data": [{"id": hit[0], "name": hit[1], "nb_fan": 10**6}]
                                         if hit else []})
    if path == "/artist/2/related":
        return httpx.Response(200, json={"data": [{"name": "Drake"}, {"name": "Travis Scott"}]})
    if path.endswith("/related"):
        return httpx.Response(200, json={"data": []})
    if path == "/artist/1/top":
        return httpx.Response(200, json={"data": [_row("Passionfruit", "Drake"), _row("Fireworks", "Drake")]})
    if path == "/artist/2/top":
        return httpx.Response(200, json={"data": [_row("2AM", "Don Toliver")]})
    if path.endswith("/top"):
        return httpx.Response(200, json={"data": []})
    if path == "/genre":
        genres = [{"id": 0, "name": "All"}, {"id": 116, "name": "Rap/Hip Hop"}]
        return httpx.Response(200, json={"data": genres})
    if path.endswith("/albums"):
        return httpx.Response(200, json={"data": [{"genre_id": 116}, {"genre_id": 116}]})
    if path == "/search/playlist":
        return httpx.Response(200, json={"data": [
            {"id": 10, "title": "late night vibes", "nb_tracks": 100},
            {"id": 11, "title": "Late Night Drive", "nb_tracks": 100},
            {"id": 12, "title": "gym", "nb_tracks": 200}]})
    if path == "/playlist/10/tracks":
        return httpx.Response(200, json={"data": [_row("Fireworks", "Drake"),
                                                  _row("Perfect", "Ed Sheeran", 900_000)]})
    if path == "/playlist/11/tracks":
        return httpx.Response(200, json={"data": [_row("Fireworks", "Drake")]})
    if path == "/playlist/12/tracks":
        return httpx.Response(200, json={"data": [_row("Perfect", "Ed Sheeran", 900_000)]})
    return httpx.Response(200, json={"error": {"code": 800, "message": "no data"}})


def dz():
    return Deezer(transport=httpx.MockTransport(handler), min_interval=0)


def test_chart_reserve_requires_exact_unexpired_cache_and_never_fetches():
    cat = dz()
    cat.artist_top_tracks("Drake", 8)
    cat._http.close()
    assert not cat.cached_artist_tracks("Don Toliver")
    assert [t.name for t in cat.cached_artist_tracks("Drake")] == ["Passionfruit", "Fireworks"]
    cat.cache.set("dz:/artist/1/top?limit=16", {"data": [
        _row("Wrong artist", "Drake Band"), _row("Title (Remix)", "Drake"), _row("Original", "Drake"),
    ]})
    assert [t.name for t in cat.cached_artist_tracks("Drake")] == ["Original"]
    cat.cache.ttl = -1
    assert not cat.cached_artist_tracks("Drake")


def test_catalog_keys_retain_legacy_names_and_disambiguate_empty_keys():
    assert Track("Déjà Vu (Live)", "Beyoncé").key == "beyonce::deja vu"
    assert norm("宇多田ヒカル Hikaru") == "hikaru"
    assert norm("  ") == ""
    names = ["東京", "京都", "Би", "!!!", "???", "::", "%"]
    assert len({norm(n) for n in names} - {""}) == len(names)
    assert norm(" Би ") == norm("БИ")
    assert norm("東京 (Live)") == norm("東京")
    assert Track("::", ":").key.split("::") == [norm(":"), norm("::")]


def test_partial_or_lossy_artist_match_is_not_an_identity():
    def results(req):
        return httpx.Response(200, json={"data": [
            {"name": "Drake", "nb_fan": 10**6}, {"name": "東京", "nb_fan": 10**6},
        ]})

    catalog = Deezer(transport=httpx.MockTransport(results), min_interval=0)
    for query in ["dra", "Drake (Tribute)", "Drake東京", "京都", "!!!", " "]:
        assert catalog.artist_exists(query) is None
        assert catalog.artist_info(query) is None


def test_artist_search_preserves_full_queries_and_prefers_exact_spelling():
    calls = []

    def results(req):
        query = req.url.params["q"]
        calls.append(query)
        return httpx.Response(200, json={"data": [{"name": "A", "nb_fan": 10**6}, {"name": query}]})

    catalog = Deezer(transport=httpx.MockTransport(results), min_interval=0)
    for query in ["A東京", "A京都", "Á", "!!!", "???"]:
        assert catalog.artist_exists(query) == query
        assert catalog.artist_info(query)["name"] == query
    assert calls == ["A東京", "A京都", "Á", "!!!", "???"]


def test_exact_artist_does_not_need_five_thousand_fans():
    def small(req):
        return httpx.Response(200, json={"data": [{"name": "jigitz", "nb_fan": 955}]})
    catalog = Deezer(transport=httpx.MockTransport(small))
    assert catalog.artist_exists("Jigitz") == "jigitz"
    assert catalog.artist_exists("jig") is None


def test_track_lookup_checks_full_artist_name():
    def results(req):
        return httpx.Response(200, json={"data": [_row("Song", "A"), _row("Song", "A東京")]})

    catalog = Deezer(transport=httpx.MockTransport(results), min_interval=0)
    assert catalog.find_track("Song", "A東京").artist == "A東京"
    assert catalog.find_track("Song", "A京都") is None


def test_similar_artists_rank_to_score():
    sims = dz().similar_artists("Don Toliver")
    assert sims[0] == ("Drake", 1.0) and 0.4 <= sims[1][1] < 1.0


def test_artist_tags_from_album_genres():
    assert dz().artist_tags("Drake") == ["rap/hip hop"]


def test_mood_playlists_rank_by_agreement():
    tracks = dz().tag_top_tracks("late night")
    assert tracks[0].name == "Fireworks"  # in 2 playlists beats 1


def test_theme_requires_whole_phrase_and_nonempty_playlist():
    calls = []

    def results(req):
        assert req.url.path == "/search/playlist" and req.url.params["limit"] == "10"
        calls.append(req.url.params["q"])
        return httpx.Response(200, json={"data": [
            {"title": "Late-night vibes!", "nb_tracks": 1},
            {"title": "party", "nb_tracks": 0},
            {"title": "東京 ポップ", "nb_tracks": 2},
        ]})

    catalog = Deezer(transport=httpx.MockTransport(results), min_interval=0)
    for query in ["Late Night", "東京"]:
        assert catalog.match_theme(query) == query
    for query in ["ate", "party", "late vibes", "京都", " ", "!!!"]:
        assert catalog.match_theme(query) is None
    assert calls == ["Late Night", "東京", "ate", "party", "late vibes", "京都"]


def test_theme_reuses_playlist_search_for_tracks():
    searches = []

    def counting(req):
        if req.url.path == "/search/playlist":
            searches.append(req.url.params["q"])
        return handler(req)

    catalog = Deezer(transport=httpx.MockTransport(counting), min_interval=0)
    assert catalog.match_theme("late night") == "late night"
    assert catalog.tag_top_tracks("late night")
    assert searches == ["late night"]


def test_artist_exists_and_missing():
    assert dz().artist_exists("drake") == "Drake"
    assert dz().artist_exists("not a real artist") is None


def test_seeded_prompt_keeps_off_neighborhood_hits_out():
    rec = Recommender(dz(), HashingEmbedder())
    out = rec.playlist(Intent(seed_artists=["Don Toliver"], moods=["late night"], length=3))
    names = [norm(c.track.artist) for c in out]
    assert "ed sheeran" not in names
    assert out[0].track.name in {"Fireworks", "2AM"}
