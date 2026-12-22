import httpx

from remi_music.deezer import Deezer
from remi_music.embed import HashingEmbedder
from remi_music.models import Intent, norm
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
            {"id": 11, "title": "gym", "nb_tracks": 100}]})
    if path == "/playlist/10/tracks":
        return httpx.Response(200, json={"data": [_row("Fireworks", "Drake"),
                                                  _row("Perfect", "Ed Sheeran", 900_000)]})
    if path == "/playlist/11/tracks":
        return httpx.Response(200, json={"data": [_row("Fireworks", "Drake")]})
    return httpx.Response(200, json={"error": {"code": 800, "message": "no data"}})


def dz():
    return Deezer(transport=httpx.MockTransport(handler), min_interval=0)


def test_exact_artist_does_not_need_five_thousand_fans():
    def small(req):
        return httpx.Response(200, json={"data": [{"name": "jigitz", "nb_fan": 955}]})
    catalog = Deezer(transport=httpx.MockTransport(small))
    assert catalog.artist_exists("Jigitz") == "jigitz"
    assert catalog.artist_exists("jig") is None


def test_similar_artists_rank_to_score():
    sims = dz().similar_artists("Don Toliver")
    assert sims[0] == ("Drake", 1.0) and 0.4 <= sims[1][1] < 1.0


def test_artist_tags_from_album_genres():
    assert dz().artist_tags("Drake") == ["rap/hip hop"]


def test_mood_playlists_rank_by_agreement():
    tracks = dz().tag_top_tracks("late night")
    assert tracks[0].name == "Fireworks"  # in 2 playlists beats 1


def test_artist_exists_and_missing():
    assert dz().artist_exists("drake") == "Drake"
    assert dz().artist_exists("not a real artist") is None


def test_seeded_prompt_keeps_off_neighborhood_hits_out():
    rec = Recommender(dz(), HashingEmbedder())
    out = rec.playlist(Intent(seed_artists=["Don Toliver"], moods=["late night"], length=3))
    names = [norm(c.track.artist) for c in out]
    assert "ed sheeran" not in names
    assert out[0].track.name in {"Fireworks", "2AM"}
