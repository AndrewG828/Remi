from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_BRACKETS = re.compile(r"\(.*?\)|\[.*?\]")
_AFTER_DASH = re.compile(r"\s-\s.*$")
_OTHER = re.compile(r"[^a-z0-9 ]+")


def _without_version(s: str) -> str:
    """Without "(feat. X)", "[Remastered]" and " - Remastered 2011"."""
    s = _BRACKETS.sub(" ", s)
    return _AFTER_DASH.sub(" ", s)


def norm(s: str) -> str:
    """Preserve nonempty historical keys used by saved profiles and trained models."""
    ascii_name = s if s.isascii() else unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    base = _without_version(ascii_name.lower().replace("'", ""))
    legacy = " ".join(_OTHER.sub(" ", base).split())
    if legacy:
        return legacy

    original = unicodedata.normalize("NFC", s.casefold())
    fallback = _without_version(original).strip() or original
    return " ".join(fallback.split()).replace("%", "%25").replace(":", "%3A")


@dataclass
class Track:
    name: str
    artist: str
    spotify_uri: str | None = None
    tags: list[str] = field(default_factory=list)
    listeners: int = 0
    image_url: str | None = None
    preview_url: str | None = None
    deezer_id: int | None = None

    @property
    def key(self) -> str:
        return f"{norm(self.artist)}::{norm(self.name)}"

    @property
    def feedback_key(self) -> str:
        """Unlike the discovery key, retain versions and non-Latin characters."""
        def clean(value: str) -> str:
            return " ".join(unicodedata.normalize("NFC", value).casefold().split())

        artist = clean(self.artist)
        return f"{len(artist)}:{artist}:{clean(self.name)}"

    def profile_text(self) -> str:
        tags = ", ".join(self.tags[:12]) if self.tags else "unknown"
        return f"{self.name} by {self.artist}. Tags: {tags}"


@dataclass
class Ask:
    """One sound in a request. "80s synthpop and modern indie" is two, each with its own years.

    `style` is an entry in resources/schools.tsv, when particular artists define the sound. `also` has the
    genres mixed into it, as in "country with a trap beat".
    """

    genres: list[str]
    era: tuple[int, int] | None = None
    style: str = ""
    also: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Before:
    """The mood of a request before somebody asked for a mix that is "calmer" or "more upbeat"."""

    cues: dict[str, float]
    energy: tuple[float, float] | None
    shift: tuple[float, float, float] | None


@dataclass
class Facets:
    """Details of a request in the words of `vocab.py`. Empty means the request didn't say.

    asks: one entry per sound named, with the same genres as `genres`
    beside: 1 for "some Drake and 90s r&b", an artist's songs next to that sound, less if they're just added
    cues, moments: moods and scenes, and the situations in moments.tsv, each with a weight
    energy: from 1 to 9
    vocals: "i" (instrumental), "v" (sung), "f" or "m"
    take: "cover", "live", "remix", "duet" or "collab" (with a guest), for only that kind of recording
    popularity: 1 for hits, -1 for deep cuts
    arc: "build" or "fade"
    minutes, seconds: how long the whole mix is, and each song
    tempo: in beats per minute
    per_artist: the most songs by one artist
    topics, about: what the songs should be about, by name with a weight, and what no topic covers
    apart: whether those are several subjects, "love and war", or two sides of one, "leaving a small town"
    avoid_takes, avoid_styles: as in `take`, or "acoustic", and as in `Ask.style`
    avoid_songs: titles, each with its artist if one was said
    words: what nothing else explained
    like: the artists to sound like, rather than play
    sets, like_sets: entries in collections.tsv, "from Shrek" and "like the Shrek soundtrack"
    company: the share of a mix for the artists asked for when others like them belong in it too, or 0
    opening: the key of the song a mix should start with
    covers: the artists whose songs others should play
    titled: words the title should have
    shift: "but slower", as steps in energy, positivity and danceability from what `before` has
    """

    genres: list[str] = field(default_factory=list)
    asks: list[Ask] = field(default_factory=list)
    beside: float = 0.0
    company: float = 0.0
    opening: str = ""
    cues: dict[str, float] = field(default_factory=dict)
    moments: dict[str, float] = field(default_factory=dict)
    energy: tuple[float, float] | None = None
    era: tuple[int, int] | None = None
    languages: list[str] = field(default_factory=list)
    vocals: str | None = None
    acoustic: bool = False
    clean: bool = False
    take: str | None = None
    popularity: int = 0
    arc: str | None = None
    minutes: int | None = None
    seconds: tuple[int, int] | None = None
    tempo: tuple[int, int] | None = None
    per_artist: int | None = None
    topics: dict[str, float] = field(default_factory=dict)
    about: list[str] = field(default_factory=list)
    apart: bool = False
    avoid_genres: list[str] = field(default_factory=list)
    avoid_cues: list[str] = field(default_factory=list)
    avoid_topics: list[str] = field(default_factory=list)
    avoid_about: list[str] = field(default_factory=list)
    avoid_languages: list[str] = field(default_factory=list)
    avoid_eras: list[tuple[int, int]] = field(default_factory=list)
    avoid_takes: list[str] = field(default_factory=list)
    avoid_styles: list[str] = field(default_factory=list)
    words: list[str] = field(default_factory=list)
    like: list[str] = field(default_factory=list)
    sets: list[str] = field(default_factory=list)
    like_sets: list[str] = field(default_factory=list)
    avoid_sets: list[str] = field(default_factory=list)
    avoid_songs: list[tuple[str, str]] = field(default_factory=list)
    covers: list[str] = field(default_factory=list)
    titled: list[str] = field(default_factory=list)
    shift: tuple[float, float, float] | None = None
    before: Before | None = None

    def __bool__(self) -> bool:
        return self != Facets(words=self.words, like=self.like, company=self.company, opening=self.opening)


@dataclass
class Intent:
    """Structured version of a natural-language playlist request."""

    seed_artists: list[str] = field(default_factory=list)
    moods: list[str] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    energy: str | None = None
    length: int = 25
    discovery: float = 0.5
    exclude_artists: list[str] = field(default_factory=list)
    title: str = ""
    raw_prompt: str = ""
    reference_tracks: list[Track] = field(default_factory=list)
    facets: Facets = field(default_factory=Facets)

    def vibe_text(self) -> str:
        """Text describing the vibe, embedded and compared with track tag profiles."""
        parts = []
        if self.moods:
            parts.append(", ".join(self.moods))
        if self.genres:
            parts.append(", ".join(self.genres))
        if self.energy:
            parts.append(f"{self.energy} energy")
        if self.seed_artists:
            parts.append("like " + ", ".join(self.seed_artists))
        return ". ".join(parts) or self.raw_prompt


@dataclass
class Candidate:
    track: Track
    sources: set[str] = field(default_factory=set)
    features: dict[str, float] = field(default_factory=dict)
    score: float = 0.0
    artist_genres: tuple[str, ...] = ()
    reference_match: float = 0.0
    fits: list[str] = field(default_factory=list)
