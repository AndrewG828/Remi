"""Web prompt rerankers over one scored catalog snapshot, never the stored pool."""

import os
from dataclasses import replace

from ..models import Candidate, Intent, Track, norm
from ..recommender import CandidatePool, Recommender, Weights


def fitted_enabled() -> bool:
    return os.getenv("REMI_RANKER", "fitted") == "fitted"


def current(pool: CandidatePool, intent: Intent, rec: Recommender, pinned: tuple[Track, ...],
            less_keys: frozenset[str]) -> CandidatePool:
    """Recipe 42 passed the genre + mood test, not the general rollout gate."""
    if (not fitted_enabled() or rec.item_model is not None or intent.seed_artists
            or intent.reference_tracks or not intent.genres or not intent.moods):
        return pool
    genre_sources = {f"tag:{g}" for g in intent.genres}
    ranked = []
    for c in pool.candidates:
        bonus = 0.25 * c.features.get("pop", 0.0)
        if genre_sources.intersection(c.sources):
            bonus += 1.25
        ranked.append(replace(c, score=c.score + bonus))
    return _diversify(pool, ranked, intent, pinned, less_keys)


def _song_first(pool: CandidatePool, intent: Intent, weights: Weights,
                pinned: tuple[Track, ...], less_keys: frozenset[str]) -> CandidatePool:
    """Keep learned/taste signals; trade popularity and artist prior for direct evidence."""
    moods = {norm(m) for m in intent.moods}
    ranked = []
    for c in pool.candidates:
        f = c.features
        score = c.score - weights.pop * f.get("pop", 0.0)
        score -= 0.5 * weights.seed * f.get("seed", 0.0)
        score += c.reference_match
        if moods:
            score += len(moods.intersection(map(norm, c.track.tags))) / len(moods)
        ranked.append(replace(c, score=score))
    return _diversify(pool, ranked, intent, pinned, less_keys)


def _diversify(pool: CandidatePool, ranked: list[Candidate], intent: Intent,
               pinned: tuple[Track, ...], less_keys: frozenset[str]) -> CandidatePool:
    # A soft repeat penalty lets a close second song still beat a weak neighbor.
    # Keep pool order for stable ties and leave the selector's hard caps intact.
    reserved = {t.key for t in (*intent.reference_tracks, *pinned)}
    pinned_uris = {t.spotify_uri for t in pinned if t.spotify_uri}
    best: dict[str, Candidate] = {}
    for c in ranked:
        if (c.track.key in reserved or c.track.spotify_uri in pinned_uris
                or c.track.feedback_key in less_keys):
            continue
        artist = norm(c.track.artist)
        if artist not in best or c.score > best[artist].score:
            best[artist] = c
    for c in ranked:
        if best.get(norm(c.track.artist), c) is not c:
            c.score -= 0.3
    return replace(pool, candidates=ranked)


def compare(
    rec: Recommender, intent: Intent, seed_tracks: tuple[Track, ...], in_library,
    *, pinned: tuple[Track, ...], less_keys: frozenset[str],
) -> tuple[list[Candidate], list[Candidate]]:
    """Return normal and song-first picks. The caller has already reserved pinned slots."""
    if intent.length <= 0:
        return [], []
    pool = rec.prepare(intent)

    def select(snapshot: CandidatePool) -> list[Candidate]:
        return rec.select(snapshot, intent, seed_tracks, in_library, pinned=pinned,
                          less_keys=less_keys, mix=True)

    baseline = select(current(pool, intent, rec, pinned, less_keys))
    alternate = select(_song_first(pool, intent, rec.cfg.weights, pinned, less_keys))
    # Eligibility is identical. Never truncate a sequenced list (its tail may
    # carry the requested discovery quota) if membership changes mid-comparison.
    if len(baseline) != len(alternate):
        return [], []
    return baseline, alternate
