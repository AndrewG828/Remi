"""Retrieve -> rank -> sequence pipeline.

1. Candidate generation: seed artists + related artists, mood/genre tag
   charts, and the user's taste neighborhood. Wide net, cheap.
   With a trained item model (M2), nearest neighbors in the learned song space
   join the pool (source "emb").
2. Ranking: a weighted score over interpretable features (vibe similarity,
   seed similarity, taste affinity, tag hits, popularity, familiarity, and with
   a model the learned-embedding similarity "emb").
3. Sequencing: artist caps for diversity, then a greedy ordering that keeps
   neighboring tracks similar so the playlist flows.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from .embed import Embedder
from .history import TasteProfile
from .itemmodel import ItemModel
from .models import Candidate, Intent, Track, norm


class Catalog(Protocol):
    """Music metadata interface used by the ranking pipeline."""

    def similar_artists(self, artist: str, limit: int = ...) -> list[tuple[str, float]]: ...
    def artist_top_tracks(self, artist: str, limit: int = ...) -> list[Track]: ...
    def tag_top_tracks(self, tag: str, limit: int = ...) -> list[Track]: ...
    def track_tags(self, artist: str, track: str, limit: int = ...) -> list[str]: ...
    def artist_tags(self, artist: str, limit: int = ...) -> list[str]: ...

SKIP_TITLE = re.compile(
    r"\b(instrumental|karaoke|sped up|slowed|reverb|acapella|a cappella|8d audio|nightcore)\b", re.I
)


def _genre_family(tag: str) -> str:
    # Catalog genres vary in granularity. Keep subgenres close without treating
    # broad mood tags (e.g. "late night") as evidence of an artist's sound.
    label = norm(tag)
    if label in {"dance", "edm", "house", "deep house", "techno", "electronica", "electronic"}:
        return "electronic"
    if label in {"hip hop", "hip hop rap", "rap hip hop", "rap", "hiphop"}:
        return "hip hop"
    if label in {"r b", "rnb", "r b soul"}:
        return "rnb"
    return label


@dataclass
class Weights:
    vibe: float = 1.0
    seed: float = 0.9
    taste: float = 0.6
    tag_hit: float = 0.5
    pop: float = 0.15
    familiarity: float = 0.4  # scaled by (0.5 - discovery) * 2
    emb: float = 0.0  # learned song-embedding similarity; 0 = M1 behavior
    reference: float = 1.4

    @classmethod
    def with_model(cls) -> Weights:
        """Defaults when a trained item model is present.

        The embedding carries "sounds like" (it knows which songs share
        playlists), so popularity drops to ~0 and the artist-level taste prior
        shrinks: offline, the tuned hybrid wanted pop ~0 and a small taste term.
        """
        return cls(vibe=0.6, seed=0.7, taste=0.3, tag_hit=0.4, pop=0.0, familiarity=0.4, emb=1.0)


@dataclass
class EmbConfig:
    p: float = 3.0  # multi-anchor exponent (tuned offline)
    neighbors: int = 120  # candidates pulled from the item model
    max_taste_anchors: int = 150
    # Mix of the three similarities (each z-scored over the vocabulary first).
    seed_mix: float = 0.5
    tag_mix: float = 0.3
    taste_mix: float = 0.2
    # ALS taste score = (y_i . u) / |y_i|^norm_power. 0 = raw dot product (best at
    # predicting held-out songs, but it loves mega hits); 1 = cosine.
    norm_power: float = 0.5


@dataclass
class RecommenderConfig:
    # Only enable for requests using the strict artist gate in _discovery_mix.
    # The CLI's sequence() can still use out-of-neighborhood chart tracks.
    strict_mix: bool = field(default=False, kw_only=True)
    joint_charts: bool = field(default=False, kw_only=True)
    # Only for an explicit artist request, never for "sounds like" prompts.
    artist_focus: bool = field(default=False, kw_only=True)
    similar_per_seed: int = 15
    similar_per_taste_artist: int = 10
    taste_artists: int = 25
    tracks_per_artist: int = 8
    tag_tracks: int = 40
    max_artists: int = 50
    max_tagged_candidates: int = 200
    weights: Weights = field(default_factory=Weights)
    emb: EmbConfig = field(default_factory=EmbConfig)


@dataclass
class CandidatePool:
    """Discovery-neutral scores. No request-local library, pins, or Spotify search results."""

    candidates: list[Candidate]
    seed_sim: dict[str, float]
    taste_aff: dict[str, float]
    # (source, query) for charts that returned a full page and might have more.
    expandable: list[tuple[str, str]] = field(default_factory=list)


class Recommender:
    """Prompt-to-playlist and taste recommendations.

    `item_model` (from `itemmodel.load_item_model`) switches on the learned
    engine; without one this is exactly the M1 heuristic ranker. When a model is
    given and no config is, the weights default to `Weights.with_model()`.
    """

    def __init__(self, catalog: Catalog, embedder: Embedder, taste: TasteProfile | None = None,
                 config: RecommenderConfig | None = None, item_model: ItemModel | None = None):
        self.catalog = catalog
        self.embedder = embedder
        self.taste = taste or TasteProfile()
        self.item_model = item_model
        if config is None:
            config = RecommenderConfig(weights=Weights.with_model() if item_model else Weights())
        self.cfg = config
        if item_model is not None:
            p = item_model.info.get("anchor_p")
            if p and self.cfg.emb.p == EmbConfig.p:
                self.cfg.emb.p = float(p)
        self._anchors: tuple[np.ndarray, np.ndarray] | None = None
        self._user: np.ndarray | None = None
        self._target_factors: np.ndarray | None = None
        self._taste_scores: np.ndarray | None = None

    @property
    def engine(self) -> str:
        """"heuristic" (M1) or the item model's name ("als", "item2vec")."""
        return self.item_model.name if self.item_model is not None else "heuristic"

    # ---- public ----------------------------------------------------------
    def playlist(self, intent: Intent, seed_tracks: tuple[Track, ...] = (),
                 in_library=None) -> list[Candidate]:
        pool = self.prepare(intent)
        return self.select(pool, intent, seed_tracks, in_library)

    def prepare(self, intent: Intent) -> CandidatePool:
        if (not (intent.reference_tracks or intent.seed_artists
                 or intent.moods or intent.genres or intent.energy)
                and re.search(r"\S+\s+vibes?\s*[.!?]*$", intent.raw_prompt, re.I)
                and not re.search(r"\b(my|new|favorites?|discover)\b", intent.raw_prompt, re.I)):
            raise ValueError("Could not match this vibe. Check the artist spelling or add a genre.")
        expandable = []
        cands, seed_sim, taste_aff = self._generate(intent, expandable)
        self._tag_prompt(cands, intent, seed_sim)
        self._add_joint_chart(cands, intent)
        return self._score_pool(CandidatePool(cands, seed_sim, taste_aff, expandable), intent)

    def _add_joint_chart(self, cands: list[Candidate], intent: Intent) -> None:
        """Add one specific chart after tagging, without new artist or track lookups."""
        if (not self.cfg.strict_mix or not self.cfg.joint_charts or self.item_model is not None
                or intent.seed_artists or intent.reference_tracks or not intent.genres or not intent.moods):
            return
        fetch = getattr(self.catalog, "joint_top_tracks", None)
        if not fetch:
            return
        genre, mood = intent.genres[0], intent.moods[0]
        tracks = fetch(genre, mood, limit=min(40, self.cfg.tag_tracks))
        if not tracks:
            return
        known = {c.track.key: c for c in cands}
        genres = {norm(c.track.artist): c.artist_genres for c in cands if c.artist_genres}
        excluded = set(map(norm, intent.exclude_artists))
        for track in tracks:
            artist = norm(track.artist)
            if artist in excluded or SKIP_TITLE.search(track.name):
                continue
            c = known.get(track.key)
            if c is None:
                c = Candidate(replace(track), artist_genres=genres.get(artist, ()))
                known[track.key] = c
                cands.append(c)
            c.sources.update(("joint", f"tag:{genre}", f"tag:{mood}"))
            c.track.listeners = max(c.track.listeners, track.listeners)
            c.track.tags = list(dict.fromkeys([genre, mood, *c.track.tags, *c.artist_genres]))[:15]

    def refill(self, pool: CandidatePool, intent: Intent) -> CandidatePool:
        """One bounded pass, going deeper into the same charts, not widening the prompt."""
        if not pool.expandable:
            return pool
        seen = {c.track.key for c in pool.candidates}
        excluded = set(map(norm, intent.exclude_artists))
        extra = []
        # Budget for a 100-song playlist plus one refresh, even with a single artist.
        depth = max(16, math.ceil(200 / len(pool.expandable)))
        for source, query in pool.expandable:
            if source == "artist":
                tracks = self.catalog.artist_top_tracks(query, limit=depth)
            else:
                tracks = self.catalog.tag_top_tracks(query, limit=max(100, depth))
            for t in tracks:
                if t.key in seen or norm(t.artist) in excluded or SKIP_TITLE.search(t.name):
                    continue
                seen.add(t.key)
                extra.append(Candidate(replace(t), sources={source}))
        if not extra:
            return replace(pool, expandable=[])
        self._tag_prompt(extra, intent, pool.seed_sim)
        # Vibe, popularity and model percentiles are relative to the whole pool.
        cands = [replace(c) for c in pool.candidates] + extra
        return self._score_pool(CandidatePool(cands, pool.seed_sim, pool.taste_aff), intent)

    def _score_pool(self, pool: CandidatePool, intent: Intent) -> CandidatePool:
        """Score a newly built pool, leaving the discovery bias for select()."""
        model = self.item_model
        if model is not None and self.cfg.weights.emb > 0 and intent.reference_tracks:
            # Only close pairs of known songs qualify to bypass artist-level gates.
            # Artist-vector fallbacks and relative ranks aren't direct evidence.
            refs = [model.vector(t) for t in intent.reference_tracks[:5] if model.has(t.key)]
            if refs:
                anchors = np.stack(refs)
                for c in pool.candidates:
                    if model.has(c.track.key):
                        cosine = float(np.max(anchors @ model.vector(c.track)))
                        if cosine > 0.5:
                            c.reference_match = max(c.reference_match, min(1.0, cosine))
        self._score(pool.candidates, replace(intent, discovery=0.5), pool.seed_sim, pool.taste_aff,
                    weights=self.cfg.weights)
        self._apply_emb(pool.candidates, intent, pool.seed_sim, pool.taste_aff)
        return pool

    def select(self, pool: CandidatePool, intent: Intent, seed_tracks: tuple[Track, ...] = (),
               in_library=None, *, pinned: tuple[Track, ...] = (), exclude_keys: tuple[str, ...] = (),
               mix: bool = False, less_keys: frozenset[str] = frozenset()) -> list[Candidate]:
        """Reapply only the discovery-dependent score term and sequence fresh copies."""
        if intent.length <= 0:
            return []
        bias = self.cfg.weights.familiarity * (1 - 2 * intent.discovery)
        references = {t.key for t in intent.reference_tracks}
        cands = [replace(c, score=c.score + bias * c.features["known"]) for c in pool.candidates
                 if c.track.key not in references]
        seed_tracks = tuple(t for t in seed_tracks if t.key not in references)
        seeds = set(map(norm, intent.seed_artists))
        hits = {track.key: track for track in seed_tracks}
        # Include Spotify IDs before library membership checks, but never in model inputs.
        if hits:
            for c in cands:
                if hit := hits.get(c.track.key):
                    c.track = replace(c.track, spotify_uri=hit.spotify_uri or c.track.spotify_uri,
                                      image_url=c.track.image_url or hit.image_url)
        if mix or in_library or self.taste.spotify_derived or pinned or exclude_keys or less_keys:
            chosen = self._discovery_mix(cands, intent, pool.seed_sim, seed_tracks, in_library,
                                         pinned=pinned, exclude_keys=exclude_keys, less_keys=less_keys)
        else:
            chosen = sequence(cands, intent.length, self.embedder, seeds)
            if not chosen and hits:
                excluded = {norm(a) for a in intent.exclude_artists}
                chosen = [Candidate(t, sources={"spotify"}) for t in hits.values()
                          if norm(t.artist) not in excluded][:intent.length]
        # The caller enriches display fields in place. Don't mutate cached tracks or history.
        return deepcopy(chosen)

    def _discovery_mix(self, cands, intent, seed_sim, seed_tracks, in_library, *,
                       pinned=(), exclude_keys=(), less_keys=frozenset()):
        """Apply library membership after scoring. Never train or encode archive rows."""
        n = intent.length
        new_count = math.floor(n * intent.discovery + 0.5)
        seeds = set(map(norm, intent.seed_artists))
        excluded = set(map(norm, intent.exclude_artists))
        groups = [[], []]  # familiar, new
        seen = {t.key for t in pinned}
        seen.update(t.key for t in intent.reference_tracks)
        pinned_uris = {t.spotify_uri for t in pinned if t.spotify_uri}
        avoid = set(exclude_keys)
        scope = set(seed_sim)

        def add(c):
            t = c.track
            if (t.key in seen or t.spotify_uri in pinned_uris or norm(t.artist) in excluded
                    or SKIP_TITLE.search(t.name)):
                return
            seen.add(t.key)
            known = self.taste.knows(t) or (in_library and in_library(t))
            groups[0 if known else 1].append(c)

        for c in sorted(cands, key=lambda x: -x.score):
            if (seeds and not c.reference_match and not c.features.get("seed")
                    and c.features.get("emb_seed", 0) <= 0):
                continue
            add(c)
            if not seeds and (not (intent.moods or intent.genres) or c.features.get("tag_hit")):
                scope.add(norm(c.track.artist))
        for t in seed_tracks:
            add(Candidate(t, sources={"spotify"}))
        if new_count < n:
            for k in sorted(self.taste.tracks, key=lambda k: -self.taste.track_weights.get(k, 0)):
                t = self.taste.tracks[k]
                if norm(t.artist) in scope:
                    add(Candidate(t, sources={"history"}))

        # Prefer diversity, relaxing caps before compromising the requested ratio.
        picks = [[], []]
        counts = {}
        targets = [n - new_count, new_count]
        # Prefer unseen replacements even if that costs some artist diversity.
        # Only reuse old tracks to satisfy the requested mix when alternatives run out.
        passes = [groups]
        if seeds:
            # When the catalog has genre evidence, don't let frequently played
            # but unrelated neighbors outrank matches. Unknowns remain eligible.
            genres = {_genre_family(g) for g in intent.genres}
            if not genres:
                genres = {_genre_family(g) for c in cands if norm(c.track.artist) in seeds
                          for g in c.artist_genres[:2]}
            if genres:
                def mismatch(c):
                    return (not (c.reference_match and not intent.genres)
                            and norm(c.track.artist) not in seeds and bool(c.artist_genres)
                            and not any(_genre_family(g) in genres for g in c.artist_genres))

                passes = [[[c for c in group if mismatch(c) == wrong] for group in groups]
                          for wrong in (False, True)]
        if avoid:
            passes = [[[c for c in group if (c.track.key in avoid) == repeat] for group in batch]
                      for repeat in (False, True) for batch in passes]
        if less_keys:
            # Prefer ordinary matches, including repeats, before explicitly
            # downranked songs. Keep these as a fallback within each ratio bucket.
            passes = [[[c for c in group if (c.track.feedback_key in less_keys) == less]
                       for group in batch] for less in (False, True) for batch in passes]
        for batch in passes:
            for cap in (max(2, n // 10), n):
                for side in (0, 1):
                    for c in batch[side]:
                        if len(picks[side]) >= targets[side]:
                            break
                        artist = norm(c.track.artist)
                        limit = cap + int(artist in seeds)
                        if self.cfg.artist_focus and artist in seeds and not intent.reference_tracks:
                            limit = max(limit, math.ceil(n / len(seeds)))
                        if counts.get(artist, 0) >= limit or c in picks[side]:
                            continue
                        picks[side].append(c)
                        counts[artist] = counts.get(artist, 0) + 1
        if 0 < intent.discovery < 1:
            remaining = n - sum(map(len, picks))
            for batch in passes:
                for side in (0, 1):
                    if remaining > 0:
                        extra = [c for c in batch[side] if c not in picks[side]][:remaining]
                        picks[side].extend(extra)
                        remaining -= len(extra)
        # Spread the two sets through the playlist instead of putting all new tracks first.
        out = []
        total = sum(map(len, picks))
        fresh = len(picks[1])
        for i in range(total):
            side = int(round((i + 1) * fresh / total) > round(i * fresh / total))
            options = picks[side]
            j = next((k for k, c in enumerate(options)
                      if not out or norm(c.track.artist) != norm(out[-1].track.artist)), 0)
            out.append(options.pop(j))
        return out

    def recommend(self, n: int = 30, *, recent_keys: tuple[str, ...] = (),
                  current_keys: tuple[str, ...] = (),
                  less_keys: frozenset[str] = frozenset()) -> list[Candidate]:
        """Pure taste-based discovery: new songs near what you already play."""
        if n <= 0:
            return []
        intent = Intent(length=n, discovery=0.9)
        cands, seed_sim, taste_aff = self._generate(intent)
        self._tag(cands)
        # No prompt to match against. Keep the configured weights intact for playlist requests.
        weights = replace(self.cfg.weights, vibe=0.0, tag_hit=0.0)
        self._score(cands, intent, seed_sim, taste_aff, weights=weights)
        self._apply_emb(cands, intent, seed_sim, taste_aff)
        if not (recent_keys or current_keys or less_keys):
            return sequence(cands, n, self.embedder, set())

        # Apply session preferences only at selection time, never to model inputs
        # or the scores used to explain a track. The newest repeats cost most.
        current = set(current_keys)
        recent = dict.fromkeys(recent_keys)
        penalty = {key: weights.pop + 0.25 * (1 - i / len(recent)) for i, key in enumerate(recent)}
        fresh, repeats, less = [], [], []
        for c in sorted(cands, key=lambda c: penalty.get(c.track.key, 0) - c.score):
            if less_keys and c.track.feedback_key in less_keys:
                less.append(c)
            elif c.track.key in current:
                repeats.append(c)
            else:
                fresh.append(c)

        # Prefer an artist-diverse mix. With few artists, relax the cap to
        # reach 80% replacements before reusing current songs. Feedback is
        # stronger than freshness, but a small catalog can still fill the mix.
        chosen = []
        counts: dict[str, int] = {}
        cap = max(2, n // 10)

        def take(batch: list[Candidate], limit: int, target: int) -> list[Candidate]:
            deferred = []
            for i, c in enumerate(batch):
                if len(chosen) >= target:
                    return deferred + batch[i:]
                artist = norm(c.track.artist)
                if counts.get(artist, 0) >= limit:
                    deferred.append(c)
                    continue
                chosen.append(c)
                counts[artist] = counts.get(artist, 0) + 1
            return deferred

        remaining = take(fresh, cap, n)
        remaining = take(remaining, n, math.ceil(0.8 * n))
        old = take(repeats, cap, n)
        chosen.extend((remaining + old + less)[:n - len(chosen)])
        return order_for_flow(chosen, self.embedder)

    # ---- stage 1: candidates --------------------------------------------
    def _generate(self, intent: Intent, expandable: list[tuple[str, str]] | None = None):
        cfg = self.cfg
        excluded = {norm(a) for a in intent.exclude_artists}
        pool: dict[str, Candidate] = {}

        def add(track: Track, source: str, match: float = 0.0) -> None:
            if norm(track.artist) in excluded or SKIP_TITLE.search(track.name):
                return
            c = pool.get(track.key)
            if c is None:
                pool[track.key] = c = Candidate(track=replace(track))
            elif track.listeners > c.track.listeners:
                c.track.listeners = track.listeners
            c.sources.add(source)
            c.reference_match = max(c.reference_match, match)

        # Seed artists and their neighbors. seed_sim[artist] in [0, 1].
        names: dict[str, str] = {norm(a): a for a in self.taste.artist_weights}
        seed_sim: dict[str, float] = {}
        seeds = dict.fromkeys([*intent.seed_artists, *(t.artist for t in intent.reference_tracks)])
        for seed in seeds:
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

        def chart(source: str, query: str, limit: int) -> None:
            fetch = self.catalog.artist_top_tracks if source == "artist" else self.catalog.tag_top_tracks
            tracks = fetch(query, limit=limit)
            if expandable is not None and len(tracks) >= limit:
                expandable.append((source, query))
            for t in tracks:
                add(t, source)

        for k, _ in artists[: cfg.max_artists]:
            if k not in excluded:
                chart("artist", names.get(k, k), cfg.tracks_per_artist)

        for tag in intent.moods + intent.genres:
            chart(f"tag:{tag}", tag, cfg.tag_tracks)
            # Mood conditioned on each seed ("late night drake") finds tracks that are both.
            for seed in intent.seed_artists[:3]:
                chart(f"tag:{tag}", f"{tag} {seed}", cfg.tag_tracks // 2)

        # Only use dedicated, verified playlist neighbors, not a generic title search.
        neighbors = getattr(self.catalog, "reference_neighbors", None)
        if neighbors:
            for ref in intent.reference_tracks[:5]:
                for i, t in enumerate(neighbors(ref, limit=30)[:30]):
                    add(t, "reference", 1.0 - i / 60)

        # Learned neighbors: songs that share playlists with the request.
        if self.item_model is not None and self.cfg.weights.emb > 0:
            for t in self._emb_neighbors(intent, excluded):
                add(t, "emb")

        # Songs you already love by in-scope artists (familiar anchors).
        in_scope = {k for k, _ in artists[: cfg.max_artists]}
        for t in (() if self.taste.spotify_derived else self.taste.tracks.values()):
            if norm(t.artist) in in_scope:
                add(Track(name=t.name, artist=t.artist, spotify_uri=t.spotify_uri), "history")

        return list(pool.values()), seed_sim, taste_aff

    # ---- tagging ---------------------------------------------------------
    def _tag_prompt(self, cands: list[Candidate], intent: Intent, seed_sim: dict[str, float]) -> None:
        # A generic mood chart can introduce dozens of unrelated artists. Avoid
        # searching each artist and their albums when selection cannot admit them.
        # A song reference or item model can provide an independent route in.
        if (self.cfg.strict_mix and intent.seed_artists and not intent.reference_tracks
                and self.item_model is None):
            cands[:] = [c for c in cands if seed_sim.get(norm(c.track.artist)) or c.reference_match]
        self._tag(cands, intent.reference_tracks)

    def _tag(self, cands: list[Candidate], references: list[Track] | None = None) -> None:
        artist_tags: dict[str, list[str]] = {}
        reference_tags = []
        for t in (references or [])[:5]:
            tags = t.tags or self.catalog.track_tags(t.artist, t.name)
            if tags:
                reference_tags.append({tag.casefold() for tag in tags})
        # Prioritize multi-source candidates for the (slower) per-track tag lookups.
        cands.sort(key=lambda c: -len(c.sources))
        for i, c in enumerate(cands):
            a = norm(c.track.artist)
            # Don't fan out into two more Deezer artist requests per playlist neighbor.
            if a not in artist_tags and c.sources != {"reference"}:
                artist_tags[a] = self.catalog.artist_tags(c.track.artist)
            genres = artist_tags.get(a, [])
            c.artist_genres = tuple(genres)
            track_tags = (
                self.catalog.track_tags(c.track.artist, c.track.name)
                if i < self.cfg.max_tagged_candidates else []
            )
            # Mood/genre charts the track came from count as tags (playlist co-occurrence).
            chart_tags = sorted(s[4:] for s in c.sources if s.startswith("tag:"))
            if reference_tags:
                specific = {tag.casefold() for tag in track_tags + chart_tags + c.track.tags}
                for ref_tags in reference_tags:
                    overlap = len(specific & ref_tags) / len(ref_tags)
                    c.reference_match = max(c.reference_match, overlap)
            merged = list(dict.fromkeys(chart_tags + track_tags + c.track.tags + genres))
            c.track.tags = merged[:15]

    # ---- stage 2: ranking -----------------------------------------------
    def _score(self, cands: list[Candidate], intent: Intent,
               seed_sim: dict[str, float], taste_aff: dict[str, float], *, weights: Weights) -> None:
        if not cands:
            return
        w = weights
        vibe = np.zeros(len(cands))
        # Artist-name text similarity would swamp song matches. Use text for
        # explicit modifiers, leaving the artist fallback to the seed prior.
        query = intent
        if intent.reference_tracks:
            query = replace(intent, seed_artists=[], raw_prompt="")
        if w.vibe > 0 and (not intent.reference_tracks or query.vibe_text()):
            q = self.embedder.encode([query.vibe_text()])[0]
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
            if c.reference_match:
                f["reference"] = c.reference_match
                c.score += w.reference * c.reference_match
            elif seed_sim and f["seed"] == 0.0:
                c.score -= w.seed
            # Without seeds, your taste plays the same role: a mood-only prompt should
            # sound like *your* late night, not whatever is in the most popular playlists.
            elif not seed_sim and taste_aff and f["taste"] == 0.0:
                c.score -= w.taste
            # Tracks we couldn't tag at all are risky picks for a vibe request.
            if wanted and not c.track.tags:
                c.score -= 0.3


    # ---- learned embedding (M2) -----------------------------------------
    def _taste_anchors(self) -> tuple[np.ndarray, np.ndarray]:
        if self._anchors is None:
            assert self.item_model is not None
            self._anchors = self.item_model.taste_anchors(self.taste, self.cfg.emb.max_taste_anchors)
        return self._anchors

    def _user_factors(self) -> np.ndarray | None:
        if self.taste.spotify_derived:
            return None
        if self._user is None and self.item_model is not None and self.item_model.factors is not None:
            self._user = self.item_model.fold_in(self.taste)
        return self._user

    def _debiased(self, factors: np.ndarray, user: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(factors, axis=1)
        return (factors @ user) / np.maximum(n, 1e-6) ** self.cfg.emb.norm_power

    def _blend_parts(self, intent: Intent, tracks: Sequence[Track] | None) -> dict[str, np.ndarray]:
        """Seed and taste similarity from shared playlists plus ALS, the best engine in `remi eval`."""
        m = self.item_model
        assert m is not None
        if m.baskets is None:
            return {}
        rows = {m.index[t.key]: 1.0 for t in intent.reference_tracks if t.key in m.index}
        covered = {norm(t.artist) for t in intent.reference_tracks if t.key in m.index}
        for a in dict.fromkeys(norm(a) for a in intent.seed_artists):
            if a not in covered and (songs := m.artist_songs.get(a)):
                best = sorted(songs, key=lambda i: -int(m.counts[i]))[:8]
                rows.update((i, 1.0 / len(best)) for i in best)
        wanted = {"seed": list(rows.items())}
        if not self.taste.spotify_derived:
            wanted["taste"] = m.taste_rows(self.taste)
        out: dict[str, np.ndarray] = {}
        for name, known in wanted.items():
            if name == "taste" and self._taste_scores is not None:
                vocab = self._taste_scores
            elif (vocab := m.blend(known)) is None:
                continue
            elif name == "taste":
                self._taste_scores = vocab
            mu, sd = float(vocab.mean()), float(vocab.std()) or 1.0
            out[name] = ((vocab if tracks is None else m.lookup(vocab, tracks)) - mu) / sd
        return out

    def _emb_parts(self, intent: Intent, targets: np.ndarray | None,
                   tracks: Sequence[Track] | None = None) -> dict[str, np.ndarray]:
        """Raw similarities of `targets` (default: whole vocabulary) to seeds, mood tags, taste.

        Each part is z-scored with vocabulary-wide statistics, so scores mean the
        same thing for the candidate pool as for the neighbor search.
        """
        m = self.item_model
        assert m is not None
        e = self.cfg.emb
        blended = self._blend_parts(intent, tracks)
        parts: dict[str, tuple[np.ndarray, float]] = {}
        # Exact song vectors replace (rather than duplicate) their artist centroid.
        refs = [t for t in intent.reference_tracks if m.has(t.key)]
        covered = {norm(t.artist) for t in refs}
        seeds = [m.vector(t) for t in refs]
        seeds.extend(v for a in intent.seed_artists
                     if norm(a) not in covered and (v := m.artist_vector(a)) is not None)
        if seeds:
            parts["seed"] = (np.stack(seeds), 1.0)
        tag = m.tags_centroid(intent.moods + intent.genres)
        if tag is not None:
            parts["tag"] = (tag[None, :], 1.0)
        out: dict[str, np.ndarray] = {}
        user = self._user_factors() if "taste" not in blended else None
        if "taste" in blended:
            pass
        elif user is not None:  # ALS: dot product with your folded-in vector
            vocab = self._debiased(m.factors, user)
            mu, sd = float(vocab.mean()), float(vocab.std()) or 1.0
            raw = vocab if targets is None else self._debiased(self._target_factors, user)
            out["taste"] = (raw - mu) / sd
        elif not self.taste.spotify_derived:
            anchors, weights = self._taste_anchors()
            if len(anchors):
                parts["taste"] = (anchors, e.p)
        for name, (a, p) in parts.items():
            w = self._taste_anchors()[1] if name == "taste" else None
            vocab = m.anchor_scores(a, w, p)
            mu, sd = float(vocab.mean()), float(vocab.std()) or 1.0
            raw = vocab if targets is None else m.anchor_scores(a, w, p, targets=targets)
            out[name] = (raw - mu) / sd
        return out | blended

    def _emb_mix(self, intent: Intent, parts: dict[str, np.ndarray]) -> np.ndarray | None:
        if (intent.seed_artists or intent.reference_tracks) and "seed" not in parts:
            # A niche artist may not be in training. Don't substitute unrelated favorites.
            return None
        e = self.cfg.emb
        mix = {"seed": e.seed_mix, "tag": e.tag_mix, "taste": e.taste_mix}
        if not (intent.seed_artists or intent.reference_tracks):  # mood-only
            seed = mix.pop("seed")
            mix["taste"] += seed / 2
            mix["tag"] += seed / 2
        if not (intent.moods or intent.genres):
            mix["taste"] += mix.pop("tag")
        used = {k: w for k, w in mix.items() if k in parts and w > 0}
        if not used:
            return None
        total = sum(used.values())
        return sum(w / total * parts[k] for k, w in used.items())

    def _emb_neighbors(self, intent: Intent, excluded: set[str]) -> list[Track]:
        m = self.item_model
        assert m is not None
        score = self._emb_mix(intent, self._emb_parts(intent, None))
        if score is None:
            return []
        order = np.argsort(-score)
        out: list[Track] = []
        for i in order:
            key = m.keys[int(i)]
            if key.split("::", 1)[0] in excluded:
                continue
            out.append(m.track(int(i)))
            if len(out) >= self.cfg.emb.neighbors:
                break
        return out

    def _apply_emb(self, cands: list[Candidate], intent: Intent,
                   seed_sim: dict[str, float], taste_aff: dict[str, float]) -> None:
        """Add the learned-embedding feature to M1 scores (no-op without a model)."""
        w = self.cfg.weights
        if self.item_model is None or w.emb <= 0 or not cands:
            return
        tracks = [c.track for c in cands]
        mat, found = self.item_model.matrix(tracks)
        if self._user_factors() is not None:
            self._target_factors = self.item_model.factor_matrix(tracks)
        parts = self._emb_parts(intent, mat, tracks)
        mix = self._emb_mix(intent, parts)
        if mix is None:
            return
        # Rank within the pool (the pool is already near the request, so absolute
        # similarities bunch up); songs without any vector sit at the bottom.
        emb = np.zeros(len(cands))
        if found.any():
            r = np.argsort(np.argsort(mix[found]))
            emb[found] = (r + 1) / found.sum()
        for i, c in enumerate(cands):
            f = c.features
            for k, v in parts.items():
                f[f"emb_{k}"] = float(v[i]) if found[i] else 0.0
            f["emb"] = float(emb[i])
            c.score += w.emb * f["emb"]
            # The M1 "outside your taste / outside the seeds" penalties assume we know
            # nothing about the song. With a vector we do: refund in proportion to how
            # close the embedding says it is.
            if found[i] and not c.reference_match:
                if seed_sim and f.get("seed", 0.0) == 0.0:
                    c.score += w.seed * f["emb"]
                elif not seed_sim and taste_aff and f.get("taste", 0.0) == 0.0:
                    c.score += w.taste * f["emb"]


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


def make_recommender(catalog: Catalog, embedder: Embedder, taste: TasteProfile | None, home,
                     engine: str = "auto", config: RecommenderConfig | None = None) -> Recommender:
    """Recommender with the trained model for `engine` ("auto" | "heuristic" | "als" | "item2vec").

    "auto" uses the best trained model (ALS, then item2vec) and falls back to the
    M1 heuristic when nothing is trained. Raises ValueError for an explicitly
    requested engine that isn't trained.
    """
    from pathlib import Path

    from .itemmodel import load_item_model

    if engine not in ENGINE_CHOICES:
        raise ValueError(f"unknown engine {engine!r}; choose from {', '.join(ENGINE_CHOICES)}")
    model = load_item_model(Path(home), engine)
    if model is None and engine not in ("auto", "heuristic"):
        raise ValueError(f"engine {engine!r} isn't trained yet; run `remi train`")
    return Recommender(catalog, embedder, taste, config, item_model=model)


ENGINE_CHOICES = ("auto", "heuristic", "als", "item2vec")
