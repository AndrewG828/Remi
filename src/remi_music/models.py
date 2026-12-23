from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_BRACKETS = re.compile(r"\(.*?\)|\[.*?\]")
_AFTER_DASH = re.compile(r"\s-\s.*$")
_OTHER = re.compile(r"[^a-z0-9 ]+")


def _without_version(s: str) -> str:
    s = _BRACKETS.sub(" ", s)  # drop "(feat. X)", "[Remastered]"
    return _AFTER_DASH.sub(" ", s)  # drop " - Remastered 2011"


def norm(s: str) -> str:
    """Preserve nonempty historical keys used by saved profiles and trained models."""
    ascii_name = s if s.isascii() else unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    base = _without_version(ascii_name.lower().replace("'", ""))
    legacy = " ".join(_OTHER.sub(" ", base).split())
    if legacy:
        return legacy

    # Only formerly empty keys need a fallback. Escape the Track.key separator.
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
    # Display extras from the catalog (Deezer); optional and never used for ranking.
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
    """One sound in a request. "80s synthpop and modern indie" is two, each with its own years."""

    genres: list[str]
    era: tuple[int, int] | None = None
    style: str = ""  # an entry in resources/schools.tsv, when particular artists define the sound
    also: list[str] = field(default_factory=list)  # genres mixed into it: "country with a trap beat"


@dataclass(frozen=True)
class Before:
    """The mood of a request before somebody asked for a mix that is "calmer" or "more upbeat"."""

    cues: dict[str, float]
    energy: tuple[float, float] | None
    shift: tuple[float, float, float] | None


@dataclass
class Facets:
    """Details of a request in the words of `vocab.py`. Empty means the request didn't say."""

    genres: list[str] = field(default_factory=list)
    asks: list[Ask] = field(default_factory=list)  # the same genres, one entry per sound named
    cues: dict[str, float] = field(default_factory=dict)  # mood or scene -> weight
    moments: dict[str, float] = field(default_factory=dict)  # everyday situations in moments.tsv -> weight
    energy: tuple[float, float] | None = None  # 1-9
    era: tuple[int, int] | None = None
    languages: list[str] = field(default_factory=list)
    vocals: str | None = None  # "i" (instrumental), "v" (sung), "f" or "m"
    acoustic: bool = False
    clean: bool = False
    take: str | None = None  # "cover", "live", "remix" or "duet": only that kind of recording
    popularity: int = 0  # 1 = hits, -1 = deep cuts
    arc: str | None = None  # "build" or "fade"
    minutes: int | None = None  # playing time of the whole mix
    seconds: tuple[int, int] | None = None  # length of each song
    tempo: tuple[int, int] | None = None  # beats per minute
    topics: dict[str, float] = field(default_factory=dict)  # what the songs should be about -> weight
    about: list[str] = field(default_factory=list)  # subjects asked for that aren't a topic
    apart: bool = False  # "love and war" is two subjects. "Leaving a small town" is one with two sides.
    avoid_genres: list[str] = field(default_factory=list)
    avoid_cues: list[str] = field(default_factory=list)
    avoid_topics: list[str] = field(default_factory=list)
    avoid_about: list[str] = field(default_factory=list)
    avoid_languages: list[str] = field(default_factory=list)
    avoid_eras: list[tuple[int, int]] = field(default_factory=list)
    avoid_takes: list[str] = field(default_factory=list)  # as in `take`, or "acoustic"
    avoid_styles: list[str] = field(default_factory=list)  # as in `Ask.style`
    words: list[str] = field(default_factory=list)  # content words nothing else explained
    like: list[str] = field(default_factory=list)  # artists to sound like, rather than play
    sets: list[str] = field(default_factory=list)  # entries in resources/collections.tsv: "from Shrek"
    like_sets: list[str] = field(default_factory=list)  # "like the Shrek soundtrack"
    avoid_sets: list[str] = field(default_factory=list)
    # Each title, and its artist if one was said: "no Hello by Adele".
    avoid_songs: list[tuple[str, str]] = field(default_factory=list)
    covers: list[str] = field(default_factory=list)  # artists whose songs others should play
    titled: list[str] = field(default_factory=list)  # "with moon in the title"
    shift: tuple[float, float, float] | None = None  # "but slower": energy, positivity, danceability
    before: Before | None = None  # what later steps in `shift` are measured from

    def __bool__(self) -> bool:
        return self != Facets(words=self.words, like=self.like)


@dataclass
class Intent:
    """Structured version of a natural-language playlist request."""

    seed_artists: list[str] = field(default_factory=list)
    moods: list[str] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    energy: str | None = None  # "low" | "medium" | "high"
    length: int = 25
    discovery: float = 0.5  # 0 = only songs I know, 1 = only new songs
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
    fits: list[str] = field(default_factory=list)  # what about it answers the request, in plain words
