"""Local search: precompute normalized fields once per account and snapshot version."""

import re
import unicodedata
from dataclasses import replace
from heapq import nlargest
from operator import itemgetter

from ..history import TasteProfile
from ..models import Track
from .library import Library, exact_key, same_profile

LIMIT = 20


def empty() -> dict:
    return {"tracks": [], "artists": [], "playlists": []}


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", plain.replace("'", "").replace("’", "")))


def build_index(owner: str, profile: TasteProfile | None, library: Library | None, playlists: list[dict]):
    index = empty()
    tracks: dict[str, Track] = {}
    artists: dict[str, str] = {}
    if profile and same_profile(profile, owner, library):
        tracks.update(profile.tracks)
        for name in profile.top_artists(len(profile.artist_weights)):
            artists.setdefault(fold(name), name)
    if library:
        for track in library.tracks:
            tracks.setdefault(track.key, track)
        for row in library.rows:
            if row["kind"] == "artist":
                artists.setdefault(fold(row["title"]), row["title"])

    for playlist in playlists:
        items = playlist["tracks"]
        summary = {key: playlist[key] for key in ("id", "title", "saved")}
        summary["count"] = len(items)
        summary["image_url"] = next((t["image_url"] for t in items if t.get("image_url")), None)
        title = fold(playlist["title"])
        index["playlists"].append((title, title.split(), summary))
        for row in items:
            track = Track(row["name"], row["artist"], row.get("spotify_uri"),
                          image_url=row.get("image_url"), deezer_id=row.get("deezer_id"))
            key = track.key
            existing = tracks.setdefault(key, track)
            # Track.key collapses versions; never attach a remix preview to the original.
            if existing is not track and exact_key(existing.name, existing.artist) == exact_key(
                    track.name, track.artist):
                tracks[key] = replace(existing, image_url=existing.image_url or track.image_url,
                                      deezer_id=existing.deezer_id or track.deezer_id)

    for track in tracks.values():
        title, artist = fold(track.name), fold(track.artist)
        artists.setdefault(artist, track.artist)
        index["tracks"].append((title, title.split() + artist.split(), track))
    for artist, name in artists.items():
        index["artists"].append((artist, artist.split(), {"name": name, "image_url": None}))
    return index


def one_edit_apart(a: str, b: str) -> bool:
    """One insertion, deletion, substitution or swap of neighboring letters."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    for i, char in enumerate(a):
        if char != b[i]:
            if len(a) != len(b):
                return a[i:] == b[i + 1:]
            return (a[i + 1:] == b[i + 1:] or
                    (a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:]))
    return True


def _partial_score(term: str, word: str) -> int:
    if word.startswith(term):
        return 3
    if len(term) >= 3 and term in word:
        return 2
    if len(term) >= 4 and one_edit_apart(term, word):
        return 1
    return 0


def _score(terms: list[tuple[str, dict[str, int]]], words: list[str]) -> int:
    score = 0
    for term, cache in terms:
        if term in words:
            score += 4
            continue
        best = 0
        for word in words:
            hit = cache.get(word)
            if hit is None:
                hit = cache[word] = _partial_score(term, word)
            if hit > best:
                best = hit
                if best == 3:  # No exact match, so a prefix wins.
                    break
        if not best:
            return 0
        score += best
    return score


def lookup(index: dict, query: str) -> dict:
    phrase = fold(query)
    # Reuse word scores across tracks, artists and playlists only for this lookup.
    terms = [(term, {}) for term in phrase.split()]
    padded = f" {phrase} "
    results = empty()
    for group, entries in index.items():
        matches = []
        for title, words, value in entries:
            score = _score(terms, words)
            if score:
                # Preserve the exact-title advantage when the query also names the artist.
                rank = (title == phrase, title.startswith(phrase), score, f" {title} " in padded)
                matches.append((rank, value))
        results[group] = [value for _, value in nlargest(LIMIT, matches, key=itemgetter(0))]
    return results
