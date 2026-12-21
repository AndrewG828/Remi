"""Retrieve -> rank -> sequence pipeline.

1. Candidate generation: seed artists + Last.fm similar artists, mood/genre tag
   charts, and the user's taste neighborhood. Wide net, cheap.
2. Ranking: a weighted score over interpretable features (vibe similarity,
   seed similarity, taste affinity, tag hits, popularity, familiarity).
   Milestone 2 replaces the hand-set weights with a learned ranker.
3. Sequencing: artist caps for diversity, then a greedy ordering that keeps
   neighboring tracks similar so the playlist flows.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .embed import Embedder
from .history import TasteProfile
from .models import Candidate, Intent, Track, norm


class Catalog(Protocol):
    """Music metadata source (Deezer by default, Last.fm if you have Pro)."""

    def similar_artists(self, artist: str, limit: int = ...) -> list[tuple[str, float]]: ...
    def artist_top_tracks(self, artist: str, limit: int = ...) -> list[Track]: ...
    def tag_top_tracks(self, tag: str, limit: int = ...) -> list[Track]: ...
    def track_tags(self, artist: str, track: str, limit: int = ...) -> list[str]: ...
    def artist_tags(self, artist: str, limit: int = ...) -> list[str]: ...

SKIP_TITLE = re.compile(
    r"\b(instrumental|karaoke|sped up|slowed|reverb|acapella|a cappella|8d audio|nightcore)\b", re.I
)


@dataclass
class Weights:
    vibe: float = 1.0
    seed: float = 0.9
    taste: float = 0.6
    tag_hit: float = 0.5
    pop: float = 0.15
    familiarity: float = 0.4  # scaled by (0.5 - discovery) * 2


@dataclass
class RecommenderConfig:
    similar_per_seed: int = 15
    similar_per_taste_artist: int = 10
    taste_artists: int = 25
    tracks_per_artist: int = 8
    tag_tracks: int = 40
    max_artists: int = 50
    max_tagged_candidates: int = 200
    weights: Weights = field(default_factory=Weights)


class Recommender:
    def __init__(self, catalog: Catalog, embedder: Embedder, taste: TasteProfile | None = None,
                 config: RecommenderConfig | None = None):
        self.catalog = catalog
        self.embedder = embedder
        self.taste = taste or TasteProfile()
        self.cfg = config or RecommenderConfig()

    # ---- public ----------------------------------------------------------
    def playlist(self, intent: Intent) -> list[Candidate]:
        cands, seed_sim, taste_aff = self._generate(intent)
        self._tag(cands)
        self._score(cands, intent, seed_sim, taste_aff)
        return sequence(cands, intent.length, self.embedder, set(map(norm, intent.seed_artists)))

    def recommend(self, n: int = 30) -> list[Candidate]:
        """Pure taste-based discovery: new songs near what you already play."""
        intent = Intent(length=n, discovery=0.9)
        cands, seed_sim, taste_aff = self._generate(intent)
        self._tag(cands)
        w = self.cfg.weights
        saved = (w.vibe, w.tag_hit)
        w.vibe, w.tag_hit = 0.0, 0.0  # no prompt to match against
        try:
            self._score(cands, intent, seed_sim, taste_aff)
        finally:
            w.vibe, w.tag_hit = saved
        return sequence(cands, n, self.embedder, set())

    # ---- stage 1: candidates --------------------------------------------
    def _generate(self, intent: Intent):
        cfg = self.cfg
        excluded = {norm(a) for a in intent.exclude_artists}
        pool: dict[str, Candidate] = {}

        def add(track: Track, source: str) -> None:
            if norm(track.artist) in excluded or SKIP_TITLE.search(track.name):
                return
            c = pool.get(track.key)
            if c is None:
                pool[track.key] = c = Candidate(track=track)
            elif track.listeners > c.track.listeners:
                c.track.listeners = track.listeners
            c.sources.add(source)

        # Seed artists and their neighbors. seed_sim[artist] in [0, 1].
        names: dict[str, str] = {norm(a): a for a in self.taste.artist_weights}
        seed_sim: dict[str, float] = {}
        for seed in intent.seed_artists:
            seed_sim[norm(seed)] = 1.0
            names[norm(seed)] = seed
            for name, match in self.catalog.similar_artists(seed, limit=cfg.similar_per_seed):
                k = norm(name)
                names.setdefault(k, name)
                seed_sim[k] = max(seed_sim.get(k, 0.0), match)

        # Taste neighborhood: your artists plus artists similar to them.
        user_artists = self.taste.normalized_artists()
        taste_aff: dict[str, float] = dict(user_artists)
        for artist in self.taste.top_artists(cfg.taste_artists):
            w = user_artists.get(norm(artist), 0.0)
            for name, match in self.catalog.similar_artists(artist, limit=cfg.similar_per_taste_artist):
                k = norm(name)
                names.setdefault(k, name)
                taste_aff[k] = max(taste_aff.get(k, 0.0), 0.8 * w * match)

        # Choose which artists to pull tracks from.
        if seed_sim:
            artists = sorted(seed_sim.items(), key=lambda kv: -(kv[1] + 0.3 * taste_aff.get(kv[0], 0)))
        else:
            artists = sorted(taste_aff.items(), key=lambda kv: -kv[1])
            if intent.moods or intent.genres:
                artists = artists[: cfg.max_artists // 2]  # leave room for tag charts
        for k, _ in artists[: cfg.max_artists]:
            for t in self.catalog.artist_top_tracks(names.get(k, k), limit=cfg.tracks_per_artist):
                add(t, "artist")

        for tag in intent.moods + intent.genres:
            for t in self.catalog.tag_top_tracks(tag, limit=cfg.tag_tracks):
                add(t, f"tag:{tag}")
            # Mood conditioned on each seed ("late night drake") finds tracks that are both.
            for seed in intent.seed_artists[:3]:
                for t in self.catalog.tag_top_tracks(f"{tag} {seed}", limit=cfg.tag_tracks // 2):
                    add(t, f"tag:{tag}")

        # Songs you already love by in-scope artists (familiar anchors).
        in_scope = {k for k, _ in artists[: cfg.max_artists]}
        for t in self.taste.tracks.values():
            if norm(t.artist) in in_scope:
                add(Track(name=t.name, artist=t.artist, spotify_uri=t.spotify_uri), "history")

        return list(pool.values()), seed_sim, taste_aff

    # ---- tagging ---------------------------------------------------------
    def _tag(self, cands: list[Candidate]) -> None:
        artist_tags: dict[str, list[str]] = {}
        # Prioritize multi-source candidates for the (slower) per-track tag lookups.
        cands.sort(key=lambda c: -len(c.sources))
        for i, c in enumerate(cands):
            a = norm(c.track.artist)
            if a not in artist_tags:
                artist_tags[a] = self.catalog.artist_tags(c.track.artist)
            track_tags = (
                self.catalog.track_tags(c.track.artist, c.track.name)
                if i < self.cfg.max_tagged_candidates else []
            )
            # Mood/genre charts the track came from count as tags (playlist co-occurrence).
            chart_tags = sorted(s[4:] for s in c.sources if s.startswith("tag:"))
            merged = list(dict.fromkeys(chart_tags + track_tags + artist_tags[a]))
            c.track.tags = merged[:15]

    # ---- stage 2: ranking -----------------------------------------------
    def _score(self, cands: list[Candidate], intent: Intent,
               seed_sim: dict[str, float], taste_aff: dict[str, float]) -> None:
        if not cands:
            return
        w = self.cfg.weights
        vibe = np.zeros(len(cands))
        if w.vibe > 0:
            q = self.embedder.encode([intent.vibe_text()])[0]
            docs = self.embedder.encode([c.track.profile_text() for c in cands])
            vibe = docs @ q
            lo, hi = float(vibe.min()), float(vibe.max())
            vibe = (vibe - lo) / (hi - lo) if hi > lo else np.zeros_like(vibe)

        wanted = {t for t in intent.moods + intent.genres}
        logs = [math.log1p(c.track.listeners) for c in cands]
        lo_pop, hi_pop = min(logs), max(logs)
        fam_sign = (0.5 - intent.discovery) * 2  # +1 familiar ... -1 discovery
        for i, c in enumerate(cands):
            a = norm(c.track.artist)
            tags = set(c.track.tags)
            f = {
                "vibe": float(vibe[i]),
                "seed": seed_sim.get(a, 0.0) if seed_sim else 0.0,
                "taste": taste_aff.get(a, 0.0),
                "tag_hit": (len(wanted & tags) / len(wanted)) if wanted else 0.0,
                "pop": (logs[i] - lo_pop) / (hi_pop - lo_pop) if hi_pop > lo_pop else 0.0,
                "known": 1.0 if self.taste.knows(c.track) else 0.0,
            }
            c.features = f
            c.score = (
                w.vibe * f["vibe"] + w.seed * f["seed"] + w.taste * f["taste"]
                + w.tag_hit * f["tag_hit"] + w.pop * f["pop"]
                + w.familiarity * fam_sign * f["known"]
            )
            # With seed artists, the mood is a modifier, not a license to leave the
            # neighborhood: an Ed Sheeran "late night" hit shouldn't beat a Drake deep cut.
            if seed_sim and f["seed"] == 0.0:
                c.score -= w.seed
            # Without seeds, your taste plays the same role: a mood-only prompt should
            # sound like *your* late night, not whatever is in the most popular playlists.
            elif not seed_sim and taste_aff and f["taste"] == 0.0:
                c.score -= w.taste
            # Tracks we couldn't tag at all are risky picks for a vibe request.
            if wanted and not c.track.tags:
                c.score -= 0.3


# ---- stage 3: sequencing ----------------------------------------------------

def sequence(cands: list[Candidate], length: int, embedder: Embedder,
             seed_artists: set[str]) -> list[Candidate]:
    ranked = sorted(cands, key=lambda c: -c.score)
    cap = max(2, length // 10)
    per_artist: dict[str, int] = {}
    chosen: list[Candidate] = []
    seen_titles: set[str] = set()
    for c in ranked:
        a = norm(c.track.artist)
        limit = cap + 1 if a in seed_artists else cap
        title = norm(c.track.name)
        if per_artist.get(a, 0) >= limit or (a, title) in seen_titles:
            continue
        chosen.append(c)
        per_artist[a] = per_artist.get(a, 0) + 1
        seen_titles.add((a, title))
        if len(chosen) >= length:
            break
    return order_for_flow(chosen, embedder)


def order_for_flow(chosen: list[Candidate], embedder: Embedder) -> list[Candidate]:
    """Greedy walk: each next track is similar to the previous one and still strong."""
    if len(chosen) <= 2:
        return chosen
    vecs = embedder.encode([c.track.profile_text() for c in chosen])
    scores = np.array([c.score for c in chosen])
    span = scores.max() - scores.min()
    scores = (scores - scores.min()) / span if span > 0 else np.zeros_like(scores)
    remaining = list(range(len(chosen)))
    order = [remaining.pop(int(np.argmax(scores)))]
    while remaining:
        prev = order[-1]
        prev_artist = norm(chosen[prev].track.artist)

        def value(j: int, prev: int = prev, prev_artist: str = prev_artist) -> float:
            v = 0.6 * float(vecs[prev] @ vecs[j]) + 0.4 * float(scores[j])
            if norm(chosen[j].track.artist) == prev_artist:
                v -= 1.0  # avoid back-to-back same artist
            return v

        nxt = max(remaining, key=value)
        remaining.remove(nxt)
        order.append(nxt)
    return [chosen[i] for i in order]
