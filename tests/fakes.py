"""A small fake Last.fm world for offline tests."""

from __future__ import annotations

import httpx

from themusic.lastfm import LastFM

SIMILAR = {
    "don toliver": [("Travis Scott", 0.9), ("Gunna", 0.7), ("Lil Uzi Vert", 0.6)],
    "drake": [("PARTYNEXTDOOR", 0.95), ("The Weeknd", 0.7), ("Future", 0.6)],
    "the weeknd": [("PARTYNEXTDOOR", 0.8), ("Drake", 0.7)],
    "taylor swift": [("Olivia Rodrigo", 0.8)],
}
TOP_TRACKS = {
    "Don Toliver": ["No Idea", "After Party", "Lose My Mind"],
    "Drake": ["Passionfruit", "Marvins Room", "God's Plan", "Hotline Bling"],
    "Travis Scott": ["SICKO MODE", "goosebumps"],
    "Gunna": ["fukumean"],
    "Lil Uzi Vert": ["XO Tour Llif3"],
    "PARTYNEXTDOOR": ["Come and See Me", "Break From Toronto"],
    "The Weeknd": ["Starboy", "After Hours", "Wicked Games"],
    "Future": ["Mask Off"],
    "Taylor Swift": ["Shake It Off"],
    "Olivia Rodrigo": ["drivers license"],
}
ARTIST_TAGS = {
    "don toliver": ["melodic rap", "trap", "hip-hop"],
    "drake": ["hip-hop", "rnb", "rap"],
    "travis scott": ["trap", "hip-hop", "psychedelic"],
    "gunna": ["trap"],
    "lil uzi vert": ["trap", "emo rap"],
    "partynextdoor": ["rnb", "late night", "moody"],
    "the weeknd": ["rnb", "late night", "dark"],
    "future": ["trap"],
    "taylor swift": ["pop", "country"],
    "olivia rodrigo": ["pop", "sad"],
}
TRACK_TAGS = {
    "marvins room": ["late night", "sad", "rnb"],
    "passionfruit": ["chill", "late night"],
    "wicked games": ["dark", "late night", "moody"],
    "hotline bling": ["party", "pop"],
    "sicko mode": ["hype", "party"],
}
LISTENERS = {"God's Plan": 3_000_000, "Starboy": 4_000_000}


def _tags(names):
    return {"toptags": {"tag": [{"name": n, "count": 100} for n in names]}}


def handler(request: httpx.Request) -> httpx.Response:
    p = dict(request.url.params)
    m = p["method"]
    artist = p.get("artist", "")
    key = artist.lower()
    if m == "artist.getSimilar":
        sims = SIMILAR.get(key, [])
        return httpx.Response(200, json={"similarartists": {"artist": [
            {"name": n, "match": str(s)} for n, s in sims]}})
    if m == "artist.getTopTracks":
        canon = next((a for a in TOP_TRACKS if a.lower() == key), None)
        tracks = TOP_TRACKS.get(canon, []) if canon else []
        return httpx.Response(200, json={"toptracks": {"track": [
            {"name": t, "listeners": str(LISTENERS.get(t, 500_000)), "artist": {"name": canon}}
            for t in tracks]}})
    if m == "artist.getTopTags":
        return httpx.Response(200, json=_tags(ARTIST_TAGS.get(key, [])))
    if m == "track.getTopTags":
        return httpx.Response(200, json=_tags(TRACK_TAGS.get(p.get("track", "").lower(), [])))
    if m == "tag.getTopTracks":
        tag = p["tag"]
        hits = [(t, a) for a, ts in TOP_TRACKS.items() for t in ts
                if tag in TRACK_TAGS.get(t.lower(), []) or tag in ARTIST_TAGS.get(a.lower(), [])]
        return httpx.Response(200, json={"tracks": {"track": [
            {"name": t, "artist": {"name": a}} for t, a in hits]}})
    if m == "artist.getInfo":
        canon = next((a for a in TOP_TRACKS if a.lower() == key), None)
        if not canon:
            return httpx.Response(200, json={"error": 6, "message": "not found"})
        return httpx.Response(200, json={"artist": {"name": canon, "stats": {"listeners": "1000000"}}})
    return httpx.Response(200, json={"error": 3, "message": "bad method"})


def fake_lastfm() -> LastFM:
    return LastFM("test", transport=httpx.MockTransport(handler), min_interval=0)
