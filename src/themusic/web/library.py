"""Account-bound local Spotify snapshot for browsing and exact membership checks."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from ..history import TasteProfile
from ..models import Track

FILES = ("saved", "recent", "tracks-short_term", "tracks-medium_term", "tracks-long_term",
         "artists-short_term", "artists-medium_term", "artists-long_term")


def account_path(home: Path, account: str) -> Path:
    return home / "library" / hashlib.sha256(account.encode()).hexdigest()


def exact_key(title: str, artist: str) -> tuple[str, str]:
    # Track.key strips mix/version qualifiers. Fine for familiarity, unsafe for playback.
    def clean(text):
        return " ".join(unicodedata.normalize("NFC", text).casefold().split())
    return clean(title), clean(artist)


def index_uri(index, title: str, artist: str, uri: str | None) -> None:
    if not uri or not re.fullmatch(r"spotify:track:[a-zA-Z0-9]{22}", uri):
        return
    key = exact_key(title, artist)
    if all(key) and index.setdefault(key, uri) != uri:
        index[key] = None  # ambiguous version; leave it to catalog search


def same_profile(profile: TasteProfile, owner: str, library: Library | None) -> bool:
    """Never merge an unbound legacy history into an unrelated account."""
    if profile.spotify_owner:
        return profile.spotify_owner == owner
    return bool(library and profile.tracks and
                all(t.spotify_uri in library.uris for t in profile.tracks.values()))


def local_index(profile: TasteProfile, owner: str, library: Library | None) -> dict:
    matches = library.matches.copy() if library else {}
    if same_profile(profile, owner, library):
        for t in profile.tracks.values():
            index_uri(matches, t.name, t.artist, t.spotify_uri)
    return matches


@dataclass
class Library:
    rows: list[dict]
    keys: set[str]
    uris: set[str]
    date: str
    matches: dict[tuple[str, str], str | None]
    tracks: list[Track] = field(default_factory=list)

    def contains(self, t: Track) -> bool:
        return t.spotify_uri in self.uris or t.key in self.keys

    @classmethod
    def read(cls, path: Path):
        rows = {}
        tracks = {}
        matches = {}
        keys = set()
        date = ""
        for source in FILES:
            file = path / f"{source}.json"
            if not file.exists():
                continue
            data = json.loads(file.read_text())
            date = max(date, data["retrieved_at"][:10])
            for rank, item in enumerate(data["items"], 1):
                uri = item.get("uri") or ""
                if not re.fullmatch(r"spotify:(artist|track):[a-zA-Z0-9]{22}", uri):
                    continue
                kind = uri.split(":")[1]
                if kind == "artist":
                    title, subtitle = item["artist"], "Artist"
                else:
                    title = item["title"]
                    artists = item["artists"]
                    subtitle = " · ".join(filter(None, [", ".join(artists), item.get("album")]))
                    if artists:
                        index_uri(matches, title, artists[0], uri)
                        track = tracks.setdefault(uri, Track(title, artists[0], uri))
                        key = track.key
                        if all(key.split("::")):
                            keys.add(key)
                row = rows.setdefault(uri, dict(uri=uri, kind=kind, title=title, subtitle=subtitle, ranks={}))
                row["ranks"].setdefault(source, rank)
        return cls(list(rows.values()), keys, set(rows), date, matches, list(tracks.values()))
