"""Bounded catalog recovery when a free-text prompt has no usable seeds."""

import re

from ..models import Intent, Track
from .search import fold, one_edit_apart

_INTRO = re.compile(
    r"^(?:(?:please|make|create|build|give|me|a|an|some|playlist|mix|songs?|tracks?|music|"
    r"inspired by|similar to|based on|like|with|for|around|that sounds like)\s+)+", re.I,
)
_PERSONAL = re.compile(
    r"\b(my (?:taste|favorites?|favourites?|history|top|library)|for me|surprise me)\b", re.I,
)


def has_direction(intent: Intent) -> bool:
    return bool(intent.seed_artists or intent.moods or intent.genres or intent.facets)


def personal_request(intent: Intent) -> bool:
    return bool(_PERSONAL.search(intent.raw_prompt))


def recover(intent: Intent, catalog) -> list[Track]:
    """Accept evidence, not the catalog's first result. Never guess between covers."""
    if has_direction(intent) or personal_request(intent) or intent.exclude_artists:
        return []
    text = " ".join(intent.raw_prompt.split())
    query = _INTRO.sub("", re.sub(r"\s+vibes?[.!?]*$", "", text, flags=re.I))
    query = query.strip(" .!?“”\"")
    key = fold(query)
    if not query or len(query) > 200 or not hasattr(catalog, "search"):
        return []
    tracks, artists = catalog.search(query, limit=12)
    if not key:
        exact = next((a["name"] for a in artists if a["name"].strip() == query), None)
        if exact:
            intent.seed_artists = [exact]
        return []
    names = {fold(a["name"]): a["name"] for a in artists}
    if key in names:
        intent.seed_artists = [names[key]]
        return []
    matches = {}
    for track in tracks:
        title, artist = fold(track.name), fold(track.artist)
        if key in {title, f"{artist} {title}", f"{title} {artist}", f"{title} by {artist}"}:
            matches.setdefault(artist, track)
    if len(matches) == 1:
        song = next(iter(matches.values()))
        intent.seed_artists = [song.artist]
        return [song]
    if matches:
        return []
    close = [name for k, name in names.items() if len(key) >= 5 and one_edit_apart(key, k)]
    if len(close) == 1:
        intent.seed_artists = close
    elif not close and hasattr(catalog, "match_theme") and catalog.match_theme(query):
        intent.moods = [query]
    return []
