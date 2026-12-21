"""Account-bound local Spotify snapshot for browsing and exact membership checks."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..models import Track

FILES = ("saved", "recent", "tracks-short_term", "tracks-medium_term", "tracks-long_term",
         "artists-short_term", "artists-medium_term", "artists-long_term")


def account_path(home: Path, account: str) -> Path:
    return home / "library" / hashlib.sha256(account.encode()).hexdigest()


@dataclass
class Library:
    rows: list[dict]
    keys: set[str]
    uris: set[str]
    date: str

    def contains(self, t: Track) -> bool:
        return t.spotify_uri in self.uris or t.key in self.keys

    @classmethod
    def read(cls, path: Path):
        rows = {}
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
                        key = Track(title, artists[0]).key
                        if all(key.split("::")):
                            keys.add(key)
                row = rows.setdefault(uri, dict(uri=uri, kind=kind, title=title, subtitle=subtitle, ranks={}))
                row["ranks"].setdefault(source, rank)
        return cls(list(rows.values()), keys, set(rows), date)
