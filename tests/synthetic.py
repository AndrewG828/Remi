"""A tiny synthetic playlist world with two clear taste clusters."""

from __future__ import annotations

import random

import numpy as np

from remi_music.collect import Playlist
from remi_music.itemmodel import ItemModel
from remi_music.models import Track

NIGHT = [Track(f"night song {i}", f"Night Artist {i % 4}") for i in range(16)]
PARTY = [Track(f"party song {i}", f"Party Artist {i % 4}") for i in range(16)]


def corpus(n: int = 120, size: int = 8, seed: int = 0) -> list[Playlist]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        night = i % 2 == 0
        pool = NIGHT if night else PARTY
        title = "late night drive" if night else "party bangers"
        out.append(Playlist(id=f"p{i}", title=title, query=title, tracks=rng.sample(pool, size)))
    return out


def cluster_model(name: str = "als") -> ItemModel:
    """An ItemModel whose vectors put NIGHT and PARTY songs in separate directions."""
    rng = np.random.default_rng(0)
    tracks = NIGHT + PARTY
    base = {True: np.eye(8)[0], False: np.eye(8)[1]}
    raw = np.stack([base[t in NIGHT] + 0.1 * rng.normal(size=8) for t in tracks])
    keys = [t.key for t in tracks]
    meta = [(t.name, t.artist, 1000) for t in tracks]
    return ItemModel.build(name, keys, raw, meta, np.full(len(keys), 5),
                           [(p.title, p.keys) for p in corpus()], info={"anchor_p": 3.0})
