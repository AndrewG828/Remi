"""Web prompt rerankers over one scored catalog snapshot, never the stored pool."""

import os
import re
from dataclasses import replace

from ..models import Candidate, Intent, Track, norm
from ..recommender import CandidatePool, Recommender, Weights, _genre_family

_SEASONAL = re.compile(
    r"\b(christmas|xmas|x-mas|navidad|santa claus|jingle bells|winter wonderland|"
    r"silent night|mistletoe|sleigh ride|rudolph|no[eë]l|yuletide|hanukkah)\b", re.I,
)
_HOLIDAY_CONTEXT = re.compile(r"\b(holiday|holidays|festive|advent|december)\b", re.I)


def ranker_mode() -> str:
    mode = os.getenv("REMI_RANKER", "balanced")
    return mode if mode in {"fitted", "balanced"} else "classic"


def current(pool: CandidatePool, intent: Intent, rec: Recommender, pinned: tuple[Track, ...],
            less_keys: frozenset[str]) -> CandidatePool:
    mode = ranker_mode()
    if mode == "classic" or rec.item_model is not None:
        return pool
    if not intent.seed_artists and not intent.reference_tracks and intent.genres and intent.moods:
        pool = _genre_mood(pool, intent, pinned, less_keys)
    # The blind study used unpinned mixes. Preserve starter-track neighbors
    # and the existing ordering for listener-pinned mixes.
    if mode != "balanced" or pinned:
        return pool
    return _balanced(pool, intent, pinned, less_keys)


def _balanced(pool: CandidatePool, intent: Intent, pinned: tuple[Track, ...],
              less_keys: frozenset[str]) -> CandidatePool:
    """Bounded ridge adjustment on top of the fitted baseline. See scripts/replay_ridge.py."""
    seeds = set(map(norm, intent.seed_artists))
    related = {_genre_family(g) for c in pool.candidates if norm(c.track.artist) in seeds
               for g in c.artist_genres[:2]}
    genres = set(map(_genre_family, intent.genres))
    context = " ".join([intent.raw_prompt, *(t.name for t in intent.reference_tracks)])
    seasonal = _SEASONAL.search(context) or _HOLIDAY_CONTEXT.search(context)
    ranked = []
    for c in pool.candidates:
        tags = set(map(_genre_family, c.artist_genres))
        delta = 0.20350 * (norm(c.track.artist) in seeds)
        delta += 0.11741 * c.features.get("seed", 0.0)
        delta += 0.31237 * bool(genres & tags)
        delta -= 0.52510 * c.features.get("vibe", 0.0)
        delta += 0.00496 * c.features.get("pop", 0.0)
        if not seasonal and _SEASONAL.search(c.track.name):
            delta -= 0.55918
        delta += 0.06441 * bool(related & tags)
        ranked.append(replace(c, score=c.score + delta))
    return _diversify(pool, ranked, intent, pinned, less_keys, penalty=0.09)


def _genre_mood(pool: CandidatePool, intent: Intent, pinned: tuple[Track, ...],
                less_keys: frozenset[str]) -> CandidatePool:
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
               pinned: tuple[Track, ...], less_keys: frozenset[str], *,
               penalty: float = 0.3) -> CandidatePool:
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
            c.score -= penalty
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
