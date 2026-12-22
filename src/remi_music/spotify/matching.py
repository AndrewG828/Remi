"""Pick the right Spotify recording for a song, and remember every one a search has shown.

Search is the only way to turn a title and artist into something Spotify can play, and it
costs a request per question. So answers are kept, including the other songs that came with
them, and an artist with several songs in a playlist is looked up once for all of them.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher

from ..cache import Cache
from ..models import norm
from ..names import fold

KEEP = 90 * 24 * 3600  # a recording's address rarely changes
RETRY = 7 * 24 * 3600  # a song that wasn't there may be added
_MOST = 200  # songs remembered per artist

# How good a match is. Anything up to SAME is the recording that was asked for.
EXACT, SAME, OTHER_TAKE, NO = 0, 1, 2, 9
_TAKE = re.compile(r"\b(?:live|remix(?:ed)?|rmx|acoustic|instrumental|demo|sped up|speed up|slowed|reverb|"
                   r"cover|a ?cappella|unplugged|orchestral|piano version|reprise|nightcore|8d|rework|"
                   r"taylors version|bootleg|vip mix)\b")
_IMITATION = re.compile(r"\b(?:karaoke|tribute|made famous by|originally performed|in the style of|"
                        r"backing track|ringtone)\b", re.I)


@dataclass
class Recording:
    uri: str
    name: str
    artists: list[str]
    cover: str | None = None
    seen: float = 0.0


def recording(item: dict) -> Recording | None:
    """A search result, if it has what a playlist needs."""
    artists = [a["name"] for a in item.get("artists") or [] if a.get("name")]
    if not item.get("uri") or not item.get("name") or not artists:
        return None
    images = (item.get("album") or {}).get("images") or []
    cover = next((i["url"] for i in images if i and i.get("url")), None)
    return Recording(item["uri"], item["name"], artists, cover)


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]+", " ", fold(text)[0].replace("'", "")).split())


def _takes(title: str) -> set[str]:
    return set(_TAKE.findall(_plain(title)))


def same_artist(one: str, other: str) -> bool:
    return _plain(one) == _plain(other) if _plain(one) else one.casefold() == other.casefold()


def fit(row: Recording, title: str, artist: str) -> int:
    """How well a recording matches a song: EXACT, SAME, OTHER_TAKE or NO."""
    if not any(same_artist(a, artist) for a in row.artists):
        return NO
    if _IMITATION.search(row.name) and not _IMITATION.search(title):
        return NO
    if row.name.casefold() == title.casefold() or _plain(row.name) and _plain(row.name) == _plain(title):
        return EXACT
    one, other = norm(row.name), norm(title)
    for words in _takes(row.name) | _takes(title):  # "Pressure Live" without a dash or brackets
        one, other = (" ".join(re.sub(rf"\b{re.escape(words)}\b", " ", x).split()) or x for x in (one, other))
    if one != other and (min(len(one), len(other)) < 10 or SequenceMatcher(None, one, other).ratio() < 0.88):
        return NO
    return SAME if _takes(row.name) == _takes(title) else OTHER_TAKE


def best(rows: Iterable[Recording], title: str, artist: str) -> tuple[Recording | None, int]:
    """The closest recording. The artist's own release beats a guest spot, then search order decides."""
    ranked = [(fit(r, title, artist), not same_artist(r.artists[0], artist), k, r)
              for k, r in enumerate(rows)]
    grade, _, _, row = min(ranked, key=lambda x: x[:3], default=(NO, True, 0, None))
    return (row, grade) if grade < NO else (None, NO)


class Memory:
    """Recordings Spotify has already shown, by artist. Holds public catalog facts, never who asked."""

    def __init__(self, cache: Cache):
        self.cache = cache

    @staticmethod
    def _key(artist: str) -> str:
        return f"sp:recordings:v1:{_plain(artist) or artist.casefold()}"

    @staticmethod
    def _answer_key(title: str, artist: str) -> str:
        return f"sp:answer:v1:{artist.casefold()}::{title.casefold()}"

    def by(self, artist: str) -> list[Recording]:
        rows = self.cache.get(self._key(artist), KEEP) or []
        return [Recording(**r) for r in rows if time.time() - r["seen"] <= KEEP]

    def learn(self, rows: Iterable[Recording]) -> None:
        by_artist: dict[str, list[Recording]] = {}
        for r in rows:
            for artist in r.artists:
                by_artist.setdefault(artist, []).append(r)
        now = time.time()
        for artist, new in by_artist.items():
            merged = {r.uri: r for r in self.by(artist)}
            merged.update({r.uri: Recording(r.uri, r.name, r.artists, r.cover, now) for r in new})
            keep = sorted(merged.values(), key=lambda r: -r.seen)[:_MOST]
            self.cache.set(self._key(artist), [asdict(r) for r in keep])

    def recall(self, title: str, artist: str) -> tuple[bool, Recording | None]:
        """(whether the answer is known, the recording or None when Spotify doesn't have it)."""
        row, grade = best(self.by(artist), title, artist)
        if grade <= SAME:
            return True, row
        asked = self.cache.get(self._answer_key(title, artist), RETRY)
        return asked is not None, row if asked is not None else None

    def settle(self, title: str, artist: str) -> Recording | None:
        """Call after a search for this song. Remembers that it was asked, and returns the best match."""
        self.cache.set(self._answer_key(title, artist), True)
        return self.recall(title, artist)[1]
