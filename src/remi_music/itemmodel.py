"""Learned song vectors: storage, lookup and nearest-neighbor search.

An `ItemModel` is engine-agnostic: item2vec and ALS both produce one vector per
song (Track.key). On top of the song vectors it keeps

- artist vectors (mean of the artist's songs) so a song we never saw in
  training still gets a vector through its artist, and
- tag vectors: the direction of playlists titled/searched with a mood or genre
  ("late night", "driving"), i.e. a *learned* vibe, centered so that songs that
  are in every playlist (mega hits) don't own every mood, and
- the playlists themselves (`Baskets`), for scoring songs by the company they keep.

Models live in REMI_HOME/models/<name>/ as vectors.npz + meta.json.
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
BLEND = 0.6  # weight of the factor model next to shared playlists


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


def _centered(raw: np.ndarray) -> np.ndarray:
    """Unit vectors without their common direction, which reduces "hub" songs similar to everything."""
    v = _unit(np.asarray(raw, dtype=np.float32))
    return _unit(v - v.mean(axis=0, keepdims=True)).astype(np.float32)


def artist_of(key: str) -> str:
    return key.split("::", 1)[0]


@dataclass
class Baskets:
    """The training playlists as rows of song indices, for item-based neighbor scores.

    A song scores by how often it shares a playlist with the songs you give it. Short
    playlists say more than long ones, and popular songs are discounted on both sides.
    There is nothing to train, so it also works for songs that factor models blur together.
    """

    ptr: np.ndarray  # row k is items[ptr[k]:ptr[k + 1]]
    items: np.ndarray
    size: int  # songs in the vocabulary
    # Chosen on validation playlists: `remi eval` reports the held-out result.
    shrink: float = 5.0
    popularity: float = 0.4
    length: float = 0.5

    def __post_init__(self) -> None:
        self.lengths = np.diff(self.ptr)
        self.row = np.repeat(np.arange(len(self.lengths)), self.lengths)
        counts = np.bincount(self.items, minlength=self.size)
        self.discount = (counts + self.shrink) ** -self.popularity
        order = np.argsort(self.items, kind="stable")
        self._rows_of = self.row[order]
        self._start = np.concatenate([[0], np.cumsum(counts)])
        self._share = np.maximum(self.lengths, 1.0) ** -self.length

    @classmethod
    def build(cls, sentences: Iterable[Sequence[int]], size: int) -> Baskets:
        rows = [np.unique(np.asarray(s, dtype=np.int32)) for s in sentences]
        ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
        return cls(ptr, np.concatenate(rows) if rows else np.zeros(0, np.int32), size)

    def scores(self, items: Sequence[int], weights: Sequence[float] | None = None) -> np.ndarray:
        """Co-occurrence of every song in the vocabulary with a weighted set of songs."""
        rows = np.zeros(len(self.lengths))
        weights = np.ones(len(items)) if weights is None else weights
        for i, w in zip(items, weights, strict=True):
            np.add.at(rows, self._rows_of[self._start[i]:self._start[i + 1]], w * self.discount[i])
        rows *= self._share
        shared = np.bincount(self.items, weights=rows[self.row], minlength=self.size)
        return (shared * self.discount).astype(np.float32)


def top_scaled(scores: np.ndarray, top: int = 20) -> np.ndarray:
    """Scores as a share of their own best few, so different engines can be added up."""
    s = np.maximum(scores, 0.0)
    if not len(s):
        return s
    k = min(top, len(s))
    return s / max(float(np.partition(s, len(s) - k)[-k:].mean()), 1e-9)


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
    baskets: Baskets | None = None  # None for models saved by earlier versions

    def __post_init__(self) -> None:
        self.index = {k: i for i, k in enumerate(self.keys)}
        self._artist_factors: dict[str, np.ndarray] | None = None
        self._artist_songs: dict[str, list[int]] | None = None
        self._gram: np.ndarray | None = None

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
        v = _centered(raw) if center else _unit(np.asarray(raw, dtype=np.float32))
        m = cls(name=name, keys=list(keys), vectors=v, meta=list(meta),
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
                       float(self.info.get("alpha", 20.0)), self.gram)

    @property
    def gram(self) -> np.ndarray:
        """Factors' inner products, the expensive part of folding in a new listener."""
        if self._gram is None:
            assert self.factors is not None
            self._gram = self.factors.T.astype(np.float64) @ self.factors
        return self._gram

    @property
    def artist_songs(self) -> dict[str, list[int]]:
        if self._artist_songs is None:
            acc: dict[str, list[int]] = defaultdict(list)
            for i, k in enumerate(self.keys):
                acc[artist_of(k)].append(i)
            self._artist_songs = dict(acc)
        return self._artist_songs

    def blend(self, rows: Sequence[tuple[int, float]], factors: float | None = None) -> np.ndarray | None:
        """Every song scored by shared playlists plus the factor model, given weighted songs.

        The best engine offline. None when the model has no playlists or nothing to go on.
        """
        if self.baskets is None or not rows:
            return None
        items = [i for i, _ in rows]
        w = np.array([x for _, x in rows], dtype=float)
        w /= w.max()
        out = top_scaled(self.baskets.scores(items, w))
        share = float(self.info.get("blend", BLEND)) if factors is None else factors
        if self.factors is not None and share > 0:
            reg, alpha = float(self.info.get("reg", 0.05)), float(self.info.get("alpha", 20.0))
            user = fold_in(self.factors, items, w, reg, alpha, self.gram)
            out = out + share * top_scaled(self.factors @ user)
        return out

    def taste_rows(self, taste: TasteProfile, max_songs: int = 400) -> list[tuple[int, float]]:
        """Your history as (song, weight). Artists without a known song count through their best-known."""
        rows = {self.index[k]: w for k, w in taste.track_weights.items() if w > 0 and k in self.index}
        seen = {artist_of(self.keys[i]) for i in rows}
        top = max(rows.values(), default=1.0)
        for a, w in taste.normalized_artists().items():
            if w > 0 and a not in seen and (songs := self.artist_songs.get(a)):
                best = sorted(songs, key=lambda i: -int(self.counts[i]))[:3]
                rows.update((i, 0.5 * w * top / len(best)) for i in best)
        return sorted(rows.items(), key=lambda r: -r[1])[:max_songs]

    def lookup(self, scores: np.ndarray, tracks: Sequence[Track]) -> np.ndarray:
        """Vocabulary scores per track. A song missing from training gets its artist's average."""
        out = np.zeros(len(tracks), np.float32)
        for j, t in enumerate(tracks):
            if (i := self.index.get(t.key)) is not None:
                out[j] = scores[i]
            elif songs := self.artist_songs.get(norm(t.artist)):
                out[j] = scores[songs].mean()
        return out

    def factor_matrix(self, tracks: Sequence[Track]) -> np.ndarray:
        """Raw factors per track (song, else the artist's mean, else zeros)."""
        assert self.factors is not None
        if self._artist_factors is None:
            self._artist_factors = {a: self.factors[ix].mean(axis=0) for a, ix in self.artist_songs.items()}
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

        # Factor models are wide, so the vectors derived from the factors aren't stored twice.
        extra = {"vectors": self.vectors}
        if self.factors is not None:
            extra = {"factors": np.asarray(self.factors, np.float32)}
        if self.baskets is not None:
            extra |= {"basket_ptr": self.baskets.ptr, "basket_items": self.baskets.items}
        np.savez_compressed(
            directory / "vectors.npz", counts=self.counts,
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
        factors = z["factors"] if "factors" in z.files else None
        baskets = None
        if "basket_ptr" in z.files:
            baskets = Baskets(z["basket_ptr"], z["basket_items"], len(meta["keys"]))
        m = cls(name=meta["name"], keys=meta["keys"],
                vectors=z["vectors"] if "vectors" in z.files else _centered(factors),
                meta=[tuple(x) for x in meta["meta"]], counts=z["counts"], info=meta.get("info", {}),
                factors=factors, baskets=baskets)
        m.artist_vectors = dict(zip(meta["artists"], z["artist_vectors"], strict=True))
        m.tag_vectors = dict(zip(meta["tags"], z["tag_vectors"], strict=True))
        return m


def fold_in(factors: np.ndarray, item_idx: Sequence[int], weights: Sequence[float] | None,
            reg: float, alpha: float, gram: np.ndarray | None = None) -> np.ndarray:
    """Implicit-ALS user vector for a set of items, holding item factors fixed."""
    y = factors
    f = y.shape[1]
    idx = np.asarray(item_idx, dtype=int)
    if len(idx) == 0:
        return np.zeros(f, np.float32)
    w = np.ones(len(idx)) if weights is None else np.asarray(weights, float)
    c = 1.0 + alpha * w
    yu = y[idx].astype(np.float64)
    gram = y.T.astype(np.float64) @ y if gram is None else gram
    a = gram + (yu.T * (c - 1)) @ yu + reg * np.eye(f)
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
