import httpx
import pytest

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


def band(*titles, album="", albums=(), **row):
    """A client whose only artist has these titles, with ids from 1, and the paths it asked for."""
    asked, name = [], {"id": 7, "name": "Band"}
    rows = {"top": [{**_row(t, "Band"), "id": n, "title_short": t.split(" (")[0], "artist": name,
                     "album": {"title": album}, **row} for n, t in enumerate(titles, 1)],
            "albums": [{"id": n, "title": t, "record_type": "album"} for n, t in enumerate(albums, 1)]}

    def answer(req):
        asked.append(req.url.path)
        return httpx.Response(200, json={"data": rows.get(req.url.path.split("/")[-1], [])})

    return Deezer(transport=httpx.MockTransport(answer), min_interval=0), asked


@pytest.mark.parametrize("title", [
    "Live Forever", "Live and Let Die", "Long Live", "Cover Me", "Mix It Up", "Demo", "The Remix",
    "Hit (Version 2)", "Fearless (Taylor's Version)", "Hit (Remastered)", "Hit - 2012 Remaster",
    "Runnin' (Dying To Live)"])
def test_ordinary_words_do_not_make_a_title_another_take(title):
    assert [t.deezer_id for t in band(title)[0].artist_songs("Band", 7)] == [1]


@pytest.mark.parametrize("marker", [
    "(Live)", "[Live at Wembley]", "- Live", "- Live at Wembley", "(En Vivo)", "(Ao Vivo)", "(Unplugged)",
    "(Cover)", "(Someone Remix)", "(Remixed)", "(Demo)", "(Karaoke Version)", "(Instrumental)", "(Sped Up)",
    "(Slowed + Reverb)", "(Nightcore)", "(A Cappella)", "(Acapella)"])
def test_another_take_does_not_stand_in_for_the_song(marker):
    songs = band(f"Hit {marker}", "Hit")[0].artist_songs("Band", 7)
    assert [(t.name, t.deezer_id) for t in songs] == [("Hit", 2)]


def test_a_concert_recording_counts_when_there_is_no_studio_take():  # as with many Latin hits
    songs = band("Only (Ao Vivo)", "Both (En Vivo)", "Both", "Other (Live)")[0].artist_songs("Band", 7)
    assert {t.name: t.deezer_id for t in songs} == {"Only": 1, "Both": 3}


@pytest.mark.parametrize(("album", "kept"), [
    ("Live Through This", True), ("Version 2.0", True), ("LONG.LIVE.A$AP", True), ("Covers", True),
    ("Red (Taylor's Version)", True), ("Live", False), ("Live at Wembley", False), ("Alive (Live)", False),
    ("Night - Live in Paris", False), ("MTV en Vivo", True), ("A Very Merry Christmas", False)])
def test_songs_on_live_and_holiday_albums_are_left_out(album, kept):
    client, asked = band("Hit", album=album, albums=[album, "Studio"])  # one hit, so albums are read too
    assert bool(client.artist_songs("Band", 7)) is kept
    assert ("/album/1/tracks" in asked) is kept and "/album/2/tracks" in asked


def test_an_album_of_remixes_is_not_worth_a_request_but_its_plain_songs_count():
    client, asked = band("Hit", album="Hit (Remixes)", albums=["Hit (Remixes)", "Studio"])
    assert [t.name for t in client.artist_songs("Band", 7)] == ["Hit"]
    assert [path for path in asked if path.startswith("/album/")] == ["/album/2/tracks"]


@pytest.mark.parametrize("title", [
    "Holiday", "Santa Monica", "Santa Fe", "Santa Maria", "Holiday in Cambodia", "Joy to the World"])
def test_ordinary_songs_are_not_taken_for_carols(title):
    assert [t.name for t in band(title)[0].artist_songs("Band", 7)] == [title]


@pytest.mark.parametrize("title", [
    "O Holy Night", "Let It Snow! Let It Snow! Let It Snow!", "Frosty the Snowman", "Deck the Halls",
    "Little Drummer Boy", "Oh Santa!", "Santa Baby", "Santa's Coming", "Feliz Navidad", "Last Christmas",
    "Happy Holidays"])
def test_carols_wait_until_they_are_asked_for(title):
    client, _ = band(title, "Hit")
    assert [t.name for t in client.artist_songs("Band", 7)] == ["Hit"]
    assert {t.name for t in client.artist_songs("Band", 7, seasonal=True)} == {title, "Hit"}


def test_songs_keep_what_their_row_says_about_limits():
    facts = dict(explicit_lyrics=True, duration=215, contributors=[{"name": "Band"}, {"name": "Guest"}])
    (full,) = band("Hit (feat. Guest)", **facts)[0].artist_songs("Band", 7)
    assert (full.explicit, full.seconds, full.credits) == (True, 215, ("Band", "Guest"))
    assert (full.name, full.full_title) == ("Hit", "Hit (feat. Guest)")
    (bare,) = band("Hit")[0].artist_songs("Band", 7)
    assert (bare.explicit, bare.seconds, bare.credits) == (None, None, ())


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


def test_holiday_charts_come_from_christmas_playlists():  # "holiday" ones are often for the beach
    searches = []

    def answer(req):
        if req.url.path == "/search/playlist":
            searches.append(req.url.params["q"])
            return httpx.Response(200, json={"data": [{"id": 1, "title": "Holiday in Ibiza", "nb_tracks": 9},
                                                      {"id": 2, "title": "Christmas Hits", "nb_tracks": 9}]})
        assert req.url.path == "/playlist/2/tracks"
        return httpx.Response(200, json={"data": [_row("Silent Night", "Choir")]})

    catalog = Deezer(transport=httpx.MockTransport(answer), min_interval=0)
    assert [t.name for t in catalog.tag_top_tracks("holiday")] == ["Silent Night"]
    assert searches == ["christmas"]


def test_artist_exists_and_missing():
    assert dz().artist_exists("drake") == "Drake"
    assert dz().artist_exists("not a real artist") is None


def test_seeded_prompt_keeps_off_neighborhood_hits_out():
    rec = Recommender(dz(), HashingEmbedder())
    out = rec.playlist(Intent(seed_artists=["Don Toliver"], moods=["late night"], length=3))
    names = [norm(c.track.artist) for c in out]
    assert "ed sheeran" not in names
    assert out[0].track.name in {"Fireworks", "2AM"}
