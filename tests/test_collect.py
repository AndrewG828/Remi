import httpx

from remi_music.collect import Playlist, PlaylistCollector, history_sequences, read_playlists, seed_queries
from remi_music.deezer import Deezer
from remi_music.history import TasteProfile
from remi_music.models import Track


def _row(title, artist, rank=1000):
    return {"title": title, "title_short": title, "rank": rank, "artist": {"name": artist}}


PLAYLISTS = {
    "11": [_row(f"song {i}", "Drake") for i in range(10)],
    "12": [_row(f"tune {i}", "Don Toliver") for i in range(9)],
    "13": [_row("lonely", "Someone")],  # too short: skipped
}


def handler(req: httpx.Request) -> httpx.Response:
    path, q = req.url.path, dict(req.url.params)
    if path == "/search/playlist":
        rows = [{"id": int(k), "title": f"{q['q']} mix {k}", "nb_tracks": len(v)}
                for k, v in PLAYLISTS.items()]
        rows.append({"id": 14, "title": "huge", "nb_tracks": 5000})
        return httpx.Response(200, json={"data": rows})
    pid = path.split("/")[2]
    return httpx.Response(200, json={"data": PLAYLISTS.get(pid, [])})


def _collector(tmp_path):
    dz = Deezer(transport=httpx.MockTransport(handler), min_interval=0)
    c = PlaylistCollector(dz, tmp_path / "playlists.jsonl", per_query=10, workers=2)
    c._interval = 0
    return c


def test_collector_writes_resumable_jsonl(tmp_path):
    c = _collector(tmp_path)
    assert c.run(["late night"], max_playlists=10) == 2
    pls = read_playlists(c.path)
    assert {p.id for p in pls} == {"11", "12"}
    assert pls[0].tracks[0] == Track("song 0", "Drake", listeners=1000)
    assert pls[0].query == "late night"
    assert c.run(["late night", "chill"], max_playlists=10) == 0  # nothing new
    assert len(read_playlists(c.path)) == 2


def test_read_playlists_skips_partial_line(tmp_path):
    f = tmp_path / "p.jsonl"
    good = Playlist("1", "t", "q", [Track("a", "b", listeners=3)])
    import json

    f.write_text(json.dumps(good.to_json()) + "\n" + '{"id": "2", "tra')
    assert [p.id for p in read_playlists(f)] == ["1"]


def test_history_sequences_and_seed_queries():
    taste = TasteProfile()
    for i in range(120):
        taste.add(Track(f"s{i}", "Drake" if i % 2 else "Feng"), 1.0)
    seqs = history_sequences(taste, chunk=50)
    assert [len(s.tracks) for s in seqs] == [50, 50, 20]
    first = next(iter(taste.tracks))
    assert history_sequences(taste, exclude={first})[0].tracks[0].name == "s1"
    qs = seed_queries(taste)
    assert "Drake" in qs and "late night drive" in qs and len(qs) == len(set(qs))
