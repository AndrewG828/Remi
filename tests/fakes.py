"""A small in-memory catalog for offline tests."""

from __future__ import annotations

from remi_music.models import Track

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


class FakeCatalog:
    def artist_exists(self, artist: str) -> str | None:
        return next((name for name in TOP_TRACKS if name.casefold() == artist.casefold()), None)

    def similar_artists(self, artist: str, limit: int = 30) -> list[tuple[str, float]]:
        return SIMILAR.get(artist.lower(), [])[:limit]

    def artist_top_tracks(self, artist: str, limit: int = 15) -> list[Track]:
        name = self.artist_exists(artist)
        if not name:
            return []
        return [Track(title, name, listeners=LISTENERS.get(title, 500_000))
                for title in TOP_TRACKS[name][:limit]]

    def tag_top_tracks(self, tag: str, limit: int = 50) -> list[Track]:
        return [Track(title, artist) for artist, titles in TOP_TRACKS.items() for title in titles
                if tag in self.track_tags(artist, title) or tag in self.artist_tags(artist)][:limit]

    def track_tags(self, artist: str, track: str, limit: int = 12) -> list[str]:
        return TRACK_TAGS.get(track.lower(), [])[:limit]

    def artist_tags(self, artist: str, limit: int = 12) -> list[str]:
        return ARTIST_TAGS.get(artist.lower(), [])[:limit]


def fake_catalog() -> FakeCatalog:
    return FakeCatalog()
