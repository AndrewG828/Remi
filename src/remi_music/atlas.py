"""Song facts that ship with Remi: what a recording sounds like and when you'd play it.

`resources/atlas.tsv` is plain text with one song per line, so a wrong label is a one-line fix.
Rows combine public Deezer metadata with labels from `vocab.py`. `resources/listening.tsv` adds
what the titles of public Deezer playlists say about the same songs. Neither contains Spotify
data or anything about a listener. See docs/atlas.md.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np

from . import vocab
from .models import Track, norm

GENRE_WEIGHTS = np.array([1.0, 0.9, 0.75], dtype=np.float32)  # first label is the best description
MOOD_WEIGHTS = np.array([1.0, 0.9, 0.75, 0.6], dtype=np.float32)
SCENE_WEIGHTS = np.array([1.0, 0.95, 0.85, 0.75, 0.7, 0.65], dtype=np.float32)
SUBJECT_WEIGHTS = np.array([1.0, 0.85, 0.7], dtype=np.float32)
_MOOD = {m: i for i, m in enumerate(vocab.MOODS)}
_SCENE = {s: i for i, s in enumerate(vocab.SCENES)}
_FEATURING = re.compile(r"\s*[\[(](?:feat(?:uring)?|ft|with)\.?\s[^\])]*[\])]", re.I)


@dataclass(frozen=True)
class Artist:
    id: int
    name: str
    fans: int
    language: str
    vocal: str  # f, m, x (mixed) or i (instrumental)
    genres: tuple[str, ...]
    related: tuple[int, ...]
    aka: tuple[str, ...] = ()
    common: str = ""  # "w": an everyday word, "t": one without its "The", "s": usually a sound or setting


def _codes(text: str, table: dict[str, int], width: int, pad: int) -> list[int]:
    codes = [table[x] for x in text.split(",") if x][:width] if text else []
    return codes + [pad] * (width - len(codes))


class Atlas:
    """Column arrays over the songs, plus lookups by catalog id, song key and artist name."""

    def __init__(self, lines: Iterable[str], listening: Iterable[str] = ()):
        genre = {g: i for i, g in enumerate(vocab.GENRES)}
        self.artists: list[Artist] = []
        self.titles: list[str] = []
        self.about: list[tuple[str, ...]] = []
        self.languages: list[str] = []
        self.credits: list[tuple[str, ...]] = []  # other performers, when the title doesn't name them
        ids, years, ranks, evd, genres, moods = ([] for _ in range(6))
        scenes, owner, flags, sure, seconds, albums = ([] for _ in range(6))
        for line in lines:
            row = line.rstrip("\n").split("\t")
            if not row[0] or row[0].startswith("#"):
                continue
            if row[0].startswith("@"):
                self.artists.append(Artist(
                    int(row[0][1:]), row[1], int(row[2]), row[3], row[4], tuple(row[5].split(",")),
                    tuple(int(x) for x in row[6].split(",") if x),
                    tuple(x for x in row[7].split("|") if x), row[8]))
                continue
            artist = self.artists[-1]
            ids.append(int(row[0]))
            self.titles.append(row[1])
            years.append(int(row[2] or 0))
            ranks.append(int(row[3]))
            genres.append(_codes(row[4], genre, 3, len(genre)))
            evd.append([int(x) for x in row[5]])
            moods.append(_codes(row[6], _MOOD, 4, len(_MOOD)))
            scenes.append(_codes(row[7], _SCENE, 6, len(_SCENE)))
            self.about.append(tuple(row[8].split(",")) if row[8] else ())
            mark, _, language = row[9].partition(":")
            flags.append(mark[:-1])
            sure.append(int(mark[-1]))
            self.languages.append(language or artist.language)
            seconds.append(int(row[10]))
            albums.append(int(row[11]))
            self.credits.append(tuple(row[12].split("|")) if len(row) > 12 and row[12] else ())
            owner.append(len(self.artists) - 1)
        n = len(ids)
        self.ids = np.array(ids, dtype=np.int64)
        self.years = np.array(years, dtype=np.int16)
        self.pop = np.array(ranks, dtype=np.float32) / 100
        self.sound = np.array(evd, dtype=np.float32).reshape(n, 3)  # energy, valence, danceability
        self.genres = np.array(genres, dtype=np.int16).reshape(n, 3)
        self.moods = np.array(moods, dtype=np.int8).reshape(n, 4)
        self.scenes = np.array(scenes, dtype=np.int8).reshape(n, 6)
        self.owner = np.array(owner, dtype=np.int32)
        self.sure = np.array(sure, dtype=np.int8)
        self.seconds = np.array(seconds, dtype=np.int32)
        self.albums = albums
        self.fans = np.array([a.fans for a in self.artists], dtype=np.float32)[self.owner] if n else self.pop
        self.language = np.array(self.languages, dtype="<U3")
        vocal = np.array([a.vocal for a in self.artists] or [""], dtype="<U1")
        self.vocal = vocal[self.owner] if n else vocal[:0]
        for name, mark in (("instrumental", "I"), ("acoustic", "A"), ("holiday", "H"), ("kids", "K"),
                           ("alternate", "V"), ("explicit", "E")):
            setattr(self, name, np.array([mark in f for f in flags], dtype=bool))
        self.subjects = {s: k for k, s in enumerate(dict.fromkeys(x for about in self.about for x in about))}
        self.subject = np.array(
            [_codes(",".join(about), self.subjects, 3, len(self.subjects)) for about in self.about],
            dtype=np.int32).reshape(n, 3)
        self._id = {int(x): i for i, x in enumerate(self.ids)}
        self._key: dict[str, int] = {}
        for i in range(n):
            self._key.setdefault(self.key(i), i)
        self._artist: dict[str, int] = {}
        for j, a in enumerate(self.artists):
            best = self._artist.setdefault(norm(a.name), j)
            if a.fans > self.artists[best].fans:
                self._artist[norm(a.name)] = j
        self._artist_id = {a.id: j for j, a in enumerate(self.artists)}
        order = np.argsort(self.owner, kind="stable")
        starts = np.searchsorted(self.owner[order], np.arange(len(self.artists) + 1))
        self._songs = [order[starts[j]:starts[j + 1]] for j in range(len(self.artists))]
        self.artist_genres = self._artist_genres(genre)
        self._listen(listening)

    def _listen(self, lines: Iterable[str]) -> None:
        """How strongly playlists tie each song to each cue, and which artists share playlists."""
        self.cues: dict[str, int] = {}  # cue -> column of `listening`
        self.listening = np.zeros((len(self), 0), dtype=np.uint8)  # 0 to 9
        self.together: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # artist -> (artists, closeness)
        for line in lines:
            key, _, value = line.rstrip("\n").partition("\t")
            if key == "cues":
                self.cues = {c: k for k, c in enumerate(value.split(","))}
                self.listening = np.zeros((len(self), len(self.cues)), dtype=np.uint8)
            elif key.startswith("@"):
                pairs = (p.split("=") for p in value.split(","))
                known = [(self._artist_id[int(a)], int(x)) for a, x in pairs if int(a) in self._artist_id]
                if known and (j := self._artist_id.get(int(key[1:]))) is not None:
                    self.together[j] = (np.array([a for a, _ in known]),
                                        np.array([x for _, x in known], dtype=np.float32) / 9)
            elif key.isdigit() and (i := self._id.get(int(key))) is not None:
                self.listening[i] = np.frombuffer(value.encode(), dtype=np.uint8) - ord("0")

    def __len__(self) -> int:
        return len(self.ids)

    def _artist_genres(self, codes: dict[str, int]) -> np.ndarray:
        """What each artist mostly makes: shares of genre labels over their songs and their own labels."""
        shape = len(self.artists), len(codes) + 1
        songs, own = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
        for k, weight in enumerate((1.0, 0.5, 0.3)):
            if len(self):
                np.add.at(songs, (self.owner, self.genres[:, k]), weight)
            for j, a in enumerate(self.artists):
                if k < len(a.genres) and a.genres[k] in codes:
                    own[j, codes[a.genres[k]]] += weight
        for table in (songs, own):
            table[:, -1] = 0
            table /= np.maximum(table.sum(axis=1, keepdims=True), 1e-6)
        return 0.65 * songs + 0.35 * own

    # ---- lookups ---------------------------------------------------------
    def key(self, i: int) -> str:
        """Same identity as `Track.key`, so taste profiles and models line up."""
        return f"{norm(self.artists[self.owner[i]].name)}::{norm(self.titles[i])}"

    def find(self, track: Track) -> int | None:
        if track.deezer_id in self._id:
            return self._id[track.deezer_id]
        if (hit := self._key.get(track.key)) is not None:
            return hit
        return self._key.get(f"{norm(track.artist)}::{norm(_FEATURING.sub('', track.name))}")

    def artist(self, name: str) -> int | None:
        return self._artist.get(norm(name))

    def artist_index(self) -> dict[str, int]:
        """Normalized name to artist. The best-known one wins when names repeat."""
        return self._artist

    def artist_songs(self, j: int) -> np.ndarray:
        return self._songs[j]

    def related(self, j: int) -> list[int]:
        """Catalog neighbors that also have songs here, closest first."""
        return [self._artist_id[a] for a in self.artists[j].related if a in self._artist_id]

    def genre_names(self, i: int) -> list[str]:
        return [vocab.GENRES[g] for g in self.genres[i] if g < len(vocab.GENRES)]

    def tags(self, i: int) -> list[str]:
        moods = [vocab.MOODS[m] for m in self.moods[i] if m < len(vocab.MOODS)]
        scenes = [vocab.SCENES[s] for s in self.scenes[i] if s < len(vocab.SCENES)]
        return [*self.genre_names(i)[:2], *moods[:2], *scenes[:2]]

    def track(self, i: int) -> Track:
        return Track(self.titles[i], self.artists[self.owner[i]].name, tags=self.tags(i),
                     listeners=int(self.pop[i] * 1_000_000), deezer_id=int(self.ids[i]),
                     image_url=f"https://api.deezer.com/album/{self.albums[i]}/image?size=medium")

    # ---- fit to a request, each in [0, 1] ----------------------------------
    @staticmethod
    def wanted(genres: Iterable[str]) -> np.ndarray:
        """How close every genre is to the nearest of these."""
        best = np.zeros(len(vocab.GENRES) + 1, dtype=np.float32)
        for g in genres:
            near = np.array(vocab.SIMILARITY[vocab.genre_index(g)], dtype=np.float32)
            best[:-1] = np.maximum(best[:-1], near)
        return best

    def genre_fit(self, wanted: Iterable[str]) -> np.ndarray:
        """Best match between any requested genre and a song's labels."""
        return (self.wanted(wanted)[self.genres] * GENRE_WEIGHTS).max(axis=1)

    def artist_fit(self, wanted: Iterable[str]) -> np.ndarray:
        """How much of each artist's work is in the requested genres. One entry per artist."""
        return self.artist_genres @ self.wanted(wanted)

    def mood_fit(self, weights: dict[str, float]) -> np.ndarray:
        return self._label_fit(self.moods, MOOD_WEIGHTS, _MOOD, weights)

    def scene_fit(self, weights: dict[str, float]) -> np.ndarray:
        return self._label_fit(self.scenes, SCENE_WEIGHTS, _SCENE, weights)

    def crowd_fit(self, weights: dict[str, float]) -> np.ndarray:
        """How strongly listeners' playlists tie a song to these moods and settings, on average."""
        fit, total = np.zeros(len(self), dtype=np.float32), 0.0
        for cue, weight in weights.items():
            if (k := self.cues.get(cue)) is not None:
                fit += weight / 9 * self.listening[:, k]
                total += weight
        return fit / total if total else fit

    def subject_fit(self, wanted: np.ndarray) -> np.ndarray:
        """How well what a song is about matches a weight per entry of `subjects`."""
        return (np.append(wanted, 0.0).astype(np.float32)[self.subject] * SUBJECT_WEIGHTS).max(axis=1)

    @staticmethod
    def _label_fit(codes: np.ndarray, position: np.ndarray, table: dict[str, int],
                   weights: dict[str, float]) -> np.ndarray:
        want = np.zeros(len(table) + 1, dtype=np.float32)
        for label, weight in weights.items():
            want[table[label]] = weight
        hits = np.sort(want[codes] * position, axis=1)[:, ::-1]
        # One strong label is most of the evidence; a second one confirms it.
        return np.minimum(1.0, hits[:, 0] + 0.35 * hits[:, 1])

    def range_fit(self, column: int, span: tuple[float, float] | None, width: float = 1.6) -> np.ndarray:
        """1 inside the range, falling off smoothly outside it."""
        if span is None:
            return np.ones(len(self), dtype=np.float32)
        x = self.sound[:, column]
        gap = np.maximum(np.maximum(span[0] - x, x - span[1]), 0)
        return np.exp(-((gap / width) ** 2))


@lru_cache(maxsize=1)
def load_atlas() -> Atlas | None:
    """The bundled atlas, or None in a build without it."""
    tables = files("remi_music") / "resources"
    songs, listening = tables / "atlas.tsv", tables / "listening.tsv"
    if not songs.is_file():
        return None
    with songs.open(encoding="utf-8") as lines:
        heard = listening.read_text(encoding="utf-8").splitlines() if listening.is_file() else ()
        return Atlas(lines, heard)
