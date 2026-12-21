"""Learned song vectors: storage, lookup and nearest-neighbor search.

An `ItemModel` is engine-agnostic: item2vec and ALS both produce one vector per
song (Track.key). On top of the song vectors it keeps

- artist vectors (mean of the artist's songs) so a song we never saw in
  training still gets a vector through its artist, and
- tag vectors: the direction of playlists titled/searched with a mood or genre
  ("late night", "driving"), i.e. a *learned* vibe, centered so that songs that
  are in every playlist (mega hits) don't own every mood.

Models live in THEMUSIC_HOME/models/<name>/ as vectors.npz + meta.json.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .history import TasteProfile
from .models import Track, norm

ENGINES = ("als", "item2vec")  # "auto" picks the first trained one (ALS wins offline eval)


def data_dir(home: Path) -> Path:
    d = home / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_dir(home: Path) -> Path:
    d = home / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 0)


def artist_of(key: str) -> str:
    return key.split("::", 1)[0]


@dataclass
class ItemModel:
    name: str
    keys: list[str]
    vectors: np.ndarray  # (n, d) float32, L2-normalized
    meta: list[tuple[str, str, int]]  # (title, artist, deezer rank) per key
    counts: np.ndarray  # number of training playlists containing the song
    artist_vectors: dict[str, np.ndarray] = field(default_factory=dict)  # norm(artist) -> unit vec
    tag_vectors: dict[str, np.ndarray] = field(default_factory=dict)  # tag -> unit vec
    info: dict = field(default_factory=dict)
    # ALS only: raw (uncentered, unnormalized) item factors. Their dot product with a
    # folded-in user vector beats cosine on the normalized vectors for taste scoring.
    factors: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.index = {k: i for i, k in enumerate(self.keys)}
        self._artist_factors: dict[str, np.ndarray] | None = None

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def __len__(self) -> int:
        return len(self.keys)

    # ---- building --------------------------------------------------------
    @classmethod
    def build(cls, name: str, keys: Sequence[str], raw: np.ndarray, meta: Sequence[tuple[str, str, int]],
              counts: np.ndarray, playlists: Iterable[tuple[str, list[str]]] = (),
              center: bool = True, info: dict | None = None) -> ItemModel:
        """Normalize raw vectors and derive artist + tag vectors.

        `playlists` yields (search phrase + title, keys) pairs used for tag vectors.
        """
        v = _unit(np.asarray(raw, dtype=np.float32))
        if center:  # remove the common direction: reduces "hub" songs similar to everything
            v = _unit(v - v.mean(axis=0, keepdims=True))
        m = cls(name=name, keys=list(keys), vectors=v.astype(np.float32), meta=list(meta),
                counts=np.asarray(counts, dtype=np.int32), info=dict(info or {}))
        m._build_artist_vectors()
        m._build_tag_vectors(playlists)
        return m

    def _build_artist_vectors(self) -> None:
        acc: dict[str, np.ndarray] = {}
        for i, k in enumerate(self.keys):
            a = artist_of(k)
            w = np.sqrt(max(int(self.counts[i]), 1))
            acc[a] = acc.get(a, 0) + w * self.vectors[i]
        self.artist_vectors = {a: _unit(v).astype(np.float32) for a, v in acc.items()}

    def _build_tag_vectors(self, playlists: Iterable[tuple[str, list[str]]]) -> None:
        from .intent import GENRE_LEXICON, MOOD_LEXICON

        # Each tag matches any lexicon phrase that maps to it ("drive" -> driving, "2am" -> late night).
        aliases: dict[str, set[str]] = defaultdict(set)
        for lex in (MOOD_LEXICON, GENRE_LEXICON):
            for phrase, tag in lex.items():
                aliases[tag] |= {phrase, tag}
        aliases["night drive"] = {"night drive", "late night drive", "midnight drive"}
        aliases["driving"] |= {"drive", "driving", "road trip"}
        patterns = {t: {f" {norm(p).replace('-', ' ')} " for p in ps} for t, ps in aliases.items()}
        sums: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(self.dim, np.float32))
        total = np.zeros(self.dim, np.float32)
        n_total = 0
        for text, keys in playlists:
            idx = [self.index[k] for k in keys if k in self.index]
            if len(idx) < 3:
                continue
            pv = _unit(self.vectors[idx].mean(axis=0))
            total += pv
            n_total += 1
            words = f" {norm(text).replace('-', ' ')} "
            for t, pats in patterns.items():
                if any(p in words for p in pats):
                    sums[t] += pv
        if not n_total:
            return
        mean = total / n_total
        out = {}
        for t, s in sums.items():
            out[t] = _unit(_unit(s) - 0.5 * mean).astype(np.float32)  # partially centered
        self.tag_vectors = out

    # ---- lookup ----------------------------------------------------------
    def has(self, key: str) -> bool:
        return key in self.index

    def vector(self, track: Track | str, artist: str | None = None) -> np.ndarray | None:
        """Song vector, falling back to the artist's vector for unseen songs."""
        key = track if isinstance(track, str) else track.key
        i = self.index.get(key)
        if i is not None:
            return self.vectors[i]
        a = norm(artist) if artist else artist_of(key)
        return self.artist_vectors.get(a)

    def matrix(self, tracks: Sequence[Track]) -> tuple[np.ndarray, np.ndarray]:
        """(n, d) vectors for tracks plus a mask of which ones have any vector."""
        out = np.zeros((len(tracks), self.dim), np.float32)
        found = np.zeros(len(tracks), bool)
        for j, t in enumerate(tracks):
            v = self.vector(t)
            if v is not None:
                out[j] = v
                found[j] = True
        return out, found

    def artist_vector(self, artist: str) -> np.ndarray | None:
        return self.artist_vectors.get(norm(artist))

    def artist_centroid(self, artists: Iterable[str]) -> np.ndarray | None:
        vs = [v for a in artists if (v := self.artist_vector(a)) is not None]
        return _unit(np.mean(vs, axis=0)).astype(np.float32) if vs else None

    def tag_vector(self, tag: str) -> np.ndarray | None:
        v = self.tag_vectors.get(tag)
        return v if v is not None else self.tag_vectors.get(norm(tag))

    def tags_centroid(self, tags: Iterable[str]) -> np.ndarray | None:
        vs = [v for t in tags if (v := self.tag_vectors.get(t)) is not None]
        return _unit(np.mean(vs, axis=0)).astype(np.float32) if vs else None

    def taste_vector(self, taste: TasteProfile, artist_share: float = 0.3) -> np.ndarray | None:
        """Weighted mean of your history's vectors (TasteProfile weights).

        Songs not in the vocabulary contribute through their artist vector (at half
        weight); artist-only weights (e.g. top artists) add `artist_share` of the mass.
        """
        acc = np.zeros(self.dim, np.float32)
        mass = 0.0
        for k, w in taste.track_weights.items():
            t = taste.tracks.get(k)
            if k in self.index:
                acc += w * self.vectors[self.index[k]]
                mass += w
            elif (v := self.vector(k, t.artist if t else None)) is not None:
                acc += 0.5 * w * v
                mass += 0.5 * w
        art = np.zeros(self.dim, np.float32)
        for a, w in taste.normalized_artists().items():
            if (v := self.artist_vectors.get(a)) is not None:
                art += w * v
        if np.linalg.norm(art) > 0:
            acc = _unit(acc) * (1 - artist_share) + _unit(art) * artist_share if mass else art
        n = np.linalg.norm(acc)
        return (acc / n).astype(np.float32) if n > 0 else None

    def taste_anchors(self, taste: TasteProfile, max_anchors: int = 150,
                      exclude: set[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Your history as (anchors, weights): one vector per known song, heaviest first.

        Songs outside the vocabulary are represented by their artist's vector at
        half weight. Used for multi-anchor scoring, which keeps each corner of a
        varied taste instead of averaging it into one (drifting) direction.
        """
        exclude = exclude or set()
        rows: list[tuple[float, np.ndarray]] = []
        for k, w in taste.track_weights.items():
            if w <= 0 or k in exclude:
                continue
            if k in self.index:
                rows.append((w, self.vectors[self.index[k]]))
            else:
                t = taste.tracks.get(k)
                if (v := self.vector(k, t.artist if t else None)) is not None:
                    rows.append((0.5 * w, v))
        rows.sort(key=lambda r: -r[0])
        rows = rows[:max_anchors]
        if not rows:
            return np.zeros((0, self.dim), np.float32), np.zeros(0, np.float32)
        return (np.stack([v for _, v in rows]).astype(np.float32),
                np.array([w for w, _ in rows], np.float32))

    def anchor_scores(self, anchors: np.ndarray, weights: np.ndarray | None = None, p: float = 3.0,
                      targets: np.ndarray | None = None) -> np.ndarray:
        """Multi-anchor similarity: sum_h w_h * max(0, cos(target, anchor_h))^p / sum_h w_h.

        With p > 1 a song scores high when it is very close to *some* anchor,
        rather than vaguely close to the average of all of them. `targets`
        defaults to every song in the vocabulary.
        """
        t = self.vectors if targets is None else targets
        a = np.atleast_2d(np.asarray(anchors, np.float32))
        if a.shape[0] == 0 or t.shape[0] == 0:
            return np.zeros(t.shape[0], np.float32)
        w = np.ones(a.shape[0], np.float32) if weights is None else np.asarray(weights, np.float32)
        sims = np.maximum(t @ a.T, 0.0) ** p
        return (sims @ w / max(float(w.sum()), 1e-9)).astype(np.float32)

    # ---- ALS fold-in (when raw factors are available) ---------------------
    def fold_in(self, taste: TasteProfile, exclude: set[str] | None = None) -> np.ndarray | None:
        """A user factor vector for your history (one ALS half-step), or None without factors."""
        if self.factors is None:
            return None
        exclude = exclude or set()
        rows = [(self.index[k], w) for k, w in taste.track_weights.items()
                if w > 0 and k in self.index and k not in exclude]
        if not rows:
            return None
        idx, w = zip(*rows, strict=True)
        w = np.asarray(w, float)
        return fold_in(self.factors, list(idx), w / w.max(), float(self.info.get("reg", 0.05)),
                       float(self.info.get("alpha", 20.0)))

    def factor_matrix(self, tracks: Sequence[Track]) -> np.ndarray:
        """Raw factors per track (song, else the artist's mean, else zeros)."""
        assert self.factors is not None
        if self._artist_factors is None:
            acc: dict[str, list[int]] = defaultdict(list)
            for i, k in enumerate(self.keys):
                acc[artist_of(k)].append(i)
            self._artist_factors = {a: self.factors[ix].mean(axis=0) for a, ix in acc.items()}
        out = np.zeros((len(tracks), self.factors.shape[1]), np.float32)
        for j, t in enumerate(tracks):
            i = self.index.get(t.key)
            if i is not None:
                out[j] = self.factors[i]
            elif (v := self._artist_factors.get(norm(t.artist))) is not None:
                out[j] = v
        return out

    def track(self, i: int) -> Track:
        title, artist, rank = self.meta[i]
        return Track(name=title, artist=artist, listeners=int(rank))

    def neighbors(self, query: np.ndarray, k: int = 100, exclude: set[str] | None = None,
                  exclude_artists: set[str] | None = None, min_count: int = 1,
                  weights: np.ndarray | None = None, p: float = 3.0) -> list[tuple[Track, float]]:
        """Top-k songs by similarity to `query`.

        `query` is a unit vector (cosine) or an (h, d) stack of anchors, in which
        case songs are ranked by `anchor_scores(query, weights, p)`.
        """
        q = np.asarray(query, np.float32)
        sims = self.vectors @ q if q.ndim == 1 else self.anchor_scores(q, weights, p)
        if min_count > 1:
            sims = np.where(self.counts >= min_count, sims, -np.inf)
        order = np.argsort(-sims)
        out: list[tuple[Track, float]] = []
        exclude = exclude or set()
        exclude_artists = exclude_artists or set()
        for i in order:
            if not np.isfinite(sims[i]):
                break
            key = self.keys[i]
            if key in exclude or artist_of(key) in exclude_artists:
                continue
            out.append((self.track(int(i)), float(sims[i])))
            if len(out) >= k:
                break
        return out

    # ---- persistence -----------------------------------------------------
    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        akeys = sorted(self.artist_vectors)
        tkeys = sorted(self.tag_vectors)
        def stack(d: dict[str, np.ndarray], ks: list[str]) -> np.ndarray:
            return np.array([d[k] for k in ks], np.float32).reshape(-1, self.dim)

        extra = {} if self.factors is None else {"factors": np.asarray(self.factors, np.float32)}
        np.savez_compressed(
            directory / "vectors.npz", vectors=self.vectors, counts=self.counts,
            artist_vectors=stack(self.artist_vectors, akeys), tag_vectors=stack(self.tag_vectors, tkeys),
            **extra,
        )
        (directory / "meta.json").write_text(json.dumps({
            "name": self.name, "keys": self.keys, "meta": self.meta, "artists": akeys, "tags": tkeys,
            "info": self.info,
        }))
        (directory / "info.json").write_text(json.dumps({"name": self.name, "songs": len(self.keys),
                                                        "artists": len(akeys), **self.info}))
        return directory

    @classmethod
    def load(cls, directory: Path) -> ItemModel:
        meta = json.loads((directory / "meta.json").read_text())
        z = np.load(directory / "vectors.npz")
        m = cls(name=meta["name"], keys=meta["keys"], vectors=z["vectors"],
                meta=[tuple(x) for x in meta["meta"]], counts=z["counts"], info=meta.get("info", {}),
                factors=z["factors"] if "factors" in z.files else None)
        m.artist_vectors = dict(zip(meta["artists"], z["artist_vectors"], strict=True))
        m.tag_vectors = dict(zip(meta["tags"], z["tag_vectors"], strict=True))
        return m


def fold_in(factors: np.ndarray, item_idx: Sequence[int], weights: Sequence[float] | None,
            reg: float, alpha: float) -> np.ndarray:
    """Implicit-ALS user vector for a set of items, holding item factors fixed."""
    y = factors
    f = y.shape[1]
    idx = np.asarray(item_idx, dtype=int)
    if len(idx) == 0:
        return np.zeros(f, np.float32)
    w = np.ones(len(idx)) if weights is None else np.asarray(weights, float)
    c = 1.0 + alpha * w
    yu = y[idx].astype(np.float64)
    a = y.T.astype(np.float64) @ y + (yu.T * (c - 1)) @ yu + reg * np.eye(f)
    b = (yu.T * c).sum(axis=1)
    return np.linalg.solve(a, b).astype(np.float32)


def load_item_model(home: Path, engine: str = "auto") -> ItemModel | None:
    """The trained model for `engine` ("item2vec", "als", or "auto" = best available).

    Returns None when nothing has been trained, so callers fall back to the M1
    heuristic ranker. `"heuristic"` always returns None.
    """
    if engine == "heuristic":
        return None
    root = home / "models"
    names = ENGINES if engine == "auto" else (engine,)
    for name in names:
        d = root / name
        if (d / "meta.json").exists() and (d / "vectors.npz").exists():
            return ItemModel.load(d)
    return None


def engine_status(home: Path) -> dict:
    """What's trained, for UIs: {"default": name|"heuristic", "engines": {name: info}}."""
    out: dict = {"default": "heuristic", "engines": {}}
    for name in ENGINES:
        f = home / "models" / name / "info.json"
        if f.exists():
            info = json.loads(f.read_text())
            out["engines"][name] = info
            if out["default"] == "heuristic":
                out["default"] = name
    return out
