"""Deterministic prompt regression scenarios, not a trained-model benchmark."""

from dataclasses import dataclass, replace

from .embed import HashingEmbedder
from .history import TasteProfile
from .intent import HeuristicIntentParser
from .models import Track
from .recommender import Recommender

LENGTH = 12
DISCOVERY = (0, 0.25, 0.5, 0.75, 1)

# Fixture metadata, not claims about the artists' real catalogs. The last
# neighbor in each chart crosses genres and dominates the synthetic history.
GENRE = {
    "Jigitz": "electronic", "Arc": "house", "Pulse": "electronic", "Halo": "house",
    "Loop": "house", "Fader": "electronic", "Don Toliver": "melodic rap", "Drake": "rnb",
    "Cove": "rnb", "North": "melodic rap", "Jet": "melodic rap", "Dusk": "rnb",
    "Block": "rap", "Flash": "pop",
}
RELATED = {
    "Jigitz": ("Arc", "Pulse", "Halo", "Loop", "Fader", "Block"),
    "Don Toliver": ("Jet", "North", "Cove", "Block"),
    "Drake": ("Cove", "Dusk", "North", "Flash"),
}
PARTY_CUTS = ("Cut 2", "Cut 3")


class SyntheticCatalog:
    def __init__(self):
        self.tracks = {
            artist: [Track(f"Cut {i}", artist, listeners=100000 if artist in ("Block", "Flash") else 100)
                     for i in range(8)]
            for artist in GENRE
        }

    def similar_artists(self, artist: str, limit: int = 15) -> list[tuple[str, float]]:
        return [(name, 0.95 - i * 0.1) for i, name in enumerate(RELATED.get(artist, ())[:limit])]

    def artist_top_tracks(self, artist: str, limit: int = 8) -> list[Track]:
        return self.tracks.get(artist, [])[:limit]

    def artist_tags(self, artist: str, limit: int = 5) -> list[str]:
        return [GENRE[artist]][:limit]

    def track_tags(self, artist: str, track: str, limit: int = 12) -> list[str]:
        # Same mood across genres. Every artist also has off-mood tracks.
        return (["party"] if track in PARTY_CUTS else ["late night", "driving"])[:limit]

    def tag_top_tracks(self, tag: str, limit: int = 40) -> list[Track]:
        return [t for artist, tracks in self.tracks.items() for t in tracks
                if tag in self.artist_tags(artist) + self.track_tags(artist, t.name)][:limit]


@dataclass(frozen=True)
class Scenario:
    prompt: str
    seeds: tuple[str, ...]
    relevant: tuple[str, ...]
    genres: tuple[str, ...]
    night_drive: bool = False


# Expectations are fixed, never inferred from retrieved neighbors or intent.
DANCE = Scenario("jigitz vibes", ("Jigitz",), ("Jigitz", "Arc", "Pulse", "Halo", "Loop", "Fader"),
                 ("house", "electronic"))
DRIVE = Scenario("Don Toliver and Drake late night drive", ("Don Toliver", "Drake"),
                 ("Don Toliver", "Drake", "Jet", "North", "Cove", "Dusk"), ("melodic rap", "rnb"),
                 night_drive=True)
SCENARIOS = (DANCE, replace(DANCE, prompt="familiar jigitz vibes, house/EDM but not rap"),
             DRIVE, replace(DRIVE, prompt="new tracks like Don Toliver & Drake for a late-night drive"))


def measure(case: Scenario, tracks: list[Track], known: set[str], target: int) -> dict:
    """Score original fixture labels, not the ranking pipeline's merged tags."""
    artists = {t.artist for t in tracks}
    fresh = sum(t.key not in known for t in tracks)
    return {
        "returned": len(tracks),
        "genre_hits": sum(GENRE[t.artist] in case.genres for t in tracks),
        "neighborhood_hits": sum(t.artist in case.relevant for t in tracks),
        "seed_hits": sum(t.artist in case.seeds for t in tracks),
        "seeds_played": sorted(artists.intersection(case.seeds)),
        "mood_hits": sum(t.name not in PARTY_CUTS for t in tracks) if case.night_drive else None,
        "new_target": target,
        "new_actual": fresh,
        "target_met": len(tracks) == LENGTH and fresh == target,
    }


def run_prompt_eval() -> dict:
    catalog = SyntheticCatalog()
    taste = TasteProfile()
    for artist, tracks in catalog.tracks.items():
        for track in tracks[::2]:
            taste.add(track, 10 if artist in ("Block", "Flash") else 1)
    known = set(taste.tracks)
    parser = HeuristicIntentParser({a.casefold(): a for a in GENRE}.get)
    rec = Recommender(catalog, HashingEmbedder(), taste)
    results = []
    for case in SCENARIOS:
        intent = replace(parser.parse(case.prompt), length=LENGTH)
        pool = rec.prepare(intent)
        rows = []
        for discovery in DISCOVERY:
            chosen = rec.select(pool, replace(intent, discovery=discovery), mix=True)
            metrics = measure(case, [c.track for c in chosen], known, int(LENGTH * discovery + 0.5))
            rows.append({"discovery": discovery, **metrics})
        results.append({"prompt": case.prompt, "expected_seeds": case.seeds,
                        "parsed_seeds": intent.seed_artists, "moods": intent.moods,
                        "genres": intent.genres, "runs": rows})
    return {"catalog": "synthetic", "engine": rec.engine, "requested": LENGTH, "scenarios": results}
