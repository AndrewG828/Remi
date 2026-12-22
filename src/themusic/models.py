from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


def norm(s: str) -> str:
    """Normalize a name for matching across Spotify and Deezer."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower().replace("'", "").replace("\u2019", "")
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)  # drop "(feat. X)", "[Remastered]"
    s = re.sub(r"\s-\s.*$", " ", s)  # drop " - Remastered 2011"
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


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
