"""Song facts that ship with Remi: what a recording sounds like and when you'd play it.

`resources/atlas.tsv` is plain text with one song per line, so a wrong label is a one-line fix.
Rows combine public Deezer metadata with labels from `vocab.py`. `resources/together.tsv` adds
which artists public Deezer playlists put side by side. Neither contains Spotify data or anything
about a listener. See docs/atlas.md.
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

STRENGTH = np.array([0, 0.03, 0.08, 0.2, 0.32, 0.48, 0.65, 0.84, 0.94, 1.0], dtype=np.float32)
SUBJECT_WEIGHTS = np.array([1.0, 0.85, 0.7], dtype=np.float32)
_LABELS = 5
_FEELING = {name: k for k, name in enumerate(vocab.FEELINGS)}
_FEATURING = re.compile(r"[\s(\[](?:feat|ft|featuring)\.?\s.*", re.I)


@dataclass(frozen=True)
class Artist:
    """An artist's row. The table marks some of the other names in it.

    vocal: f, m, x (mixed) or i (instrumental)
    common: "w" for a name that's also an everyday word, so it takes more than the word to mean the artist,
        "t" for one that is without its "The", and "s" for a sound or a setting, which is only the artist
        after "by" or "like"
    everyday: nicknames that are also everyday words, "~Stones"
    singers: members who also have songs of their own, "+Sting"
    leader: the one of them it's named after, "=Tom Petty" for his Heartbreakers
    """

    id: int
    name: str
    fans: int
    language: str
    vocal: str
    genres: tuple[str, ...]
    related: tuple[int, ...]
    aka: tuple[str, ...] = ()
    common: str = ""
    everyday: frozenset[str] = frozenset()
    singers: tuple[str, ...] = ()
    leader: str = ""


def _rated(text: str, table: dict[str, tuple[int, int]], title: str) -> list[tuple[int, int]]:
    """The genres and digits in "deep house 9,house 7"."""
    try:
        rated = [table[label] for label in text.split(",")[:_LABELS]]
    except KeyError as e:
        raise ValueError(f"{title!r} needs genres from vocab.py, each with a digit, not {e}") from None
    return rated + [(len(vocab.GENRES), 0)] * (_LABELS - len(rated))


class Atlas:
    """Column arrays over the songs, plus lookups by catalog id, song key and artist name.

    sound: energy, valence and danceability, from 1 to 9
    feel: 0 to 9 for each of vocab.FEELINGS
    tempo: beats per minute, or 0 when nobody measured it
    strength: how much a song belongs to each of its genres. A 9 is a textbook example, a 5 a crossover and a
        3 only a tinge.
    credits: other performers, when the title doesn't name them
    suits: what a song is for among its artist's songs, as letters of picks.LETTERS
    groups: the groups that someone with songs of their own sings in
    bands: the ones named after someone who has a row too
    """

    def __init__(self, lines: Iterable[str], together: Iterable[str] = ()):
        genre = {g: i for i, g in enumerate(vocab.GENRES)}
        labels = {f"{g} {digit}": (i, digit) for g, i in genre.items() for digit in range(10)}
        self.artists: list[Artist] = []
        self.titles: list[str] = []
        self.about: list[tuple[str, ...]] = []
        self.languages: list[str] = []
        self.credits: list[tuple[str, ...]] = []
        self.suits: list[str] = []
        ids, years, ranks, rated, evd = ([] for _ in range(5))
        feel, owner, flags, sure, seconds, albums, tempo = ([] for _ in range(7))
        for line in lines:
            row = line.rstrip("\n").split("\t")
            if not row[0] or row[0].startswith("#"):
                continue
            row += [""] * (14 - len(row))
            if row[0].startswith("@"):
                others = [x for x in row[7].split("|") if x]
                self.artists.append(Artist(
                    int(row[0][1:]), row[1], int(row[2]), row[3], row[4], tuple(row[5].split(",")),
                    tuple(int(x) for x in row[6].split(",") if x),
                    tuple(dict.fromkeys(x.lstrip("~") for x in others if x[0] not in "+=")), row[8],
                    frozenset(x[1:] for x in others if x[0] == "~"),
                    tuple(x[1:] for x in others if x[0] in "+="),
                    next((x[1:] for x in others if x[0] == "="), "")))
                continue
            artist = self.artists[-1]
            ids.append(int(row[0]))
            self.titles.append(row[1])
            years.append(int(row[2] or 0))
            ranks.append(int(row[3]))
            rated.append(_rated(row[4], labels, row[1]))
            evd.append([int(x) for x in row[5]])
            if len(row[6]) != len(_FEELING):
                raise ValueError(f"{row[1]!r} needs {len(_FEELING)} digits for how it feels")
            feel.append(row[6])
            self.about.append(tuple(row[7].split(",")) if row[7] else ())
            mark, _, language = row[8].partition(":")
            flags.append(mark[:-1])
            sure.append(int(mark[-1]))
            self.languages.append(language or artist.language)
            seconds.append(int(row[9]))
            albums.append(int(row[10]))
            self.credits.append(tuple(row[11].split("|")) if row[11] else ())
            self.suits.append(row[12])
            tempo.append(int(row[13] or 0))
            owner.append(len(self.artists) - 1)
        n = len(ids)
        self.ids = np.array(ids, dtype=np.int64)
        self.years = np.array(years, dtype=np.int16)
        self.pop = np.array(ranks, dtype=np.float32) / 100
        self.sound = np.array(evd, dtype=np.float32).reshape(n, 3)
        genres = np.array(rated, dtype=np.int16).reshape(n, _LABELS, 2)
        self.genres, self.strength = genres[..., 0], STRENGTH[genres[..., 1]]
        letters = np.frombuffer("".join(feel).encode("ascii"), dtype=np.uint8)
        self.feel = (letters - ord("0")).reshape(n, len(_FEELING))
        self.owner = np.array(owner, dtype=np.int32)
        self.sure = np.array(sure, dtype=np.int8)
        self.seconds = np.array(seconds, dtype=np.int32)
        self.albums = albums
        self.tempo = np.array(tempo, dtype=np.int16)
        self.fans = np.array([a.fans for a in self.artists], dtype=np.float32)[self.owner] if n else self.pop
        self.language = np.array(self.languages, dtype="<U3")
        vocal = np.array([a.vocal for a in self.artists] or [""], dtype="<U1")
        self.vocal = vocal[self.owner] if n else vocal[:0]
        for name, mark in (("instrumental", "I"), ("acoustic", "A"), ("holiday", "H"), ("kids", "K"),
                           ("alternate", "V"), ("explicit", "E"), ("meant", "T"), ("alone", "N")):
            setattr(self, name, np.array([mark in f for f in flags], dtype=bool))
        self.subjects = {s: k for k, s in enumerate(dict.fromkeys(x for about in self.about for x in about))}
        none = [len(self.subjects)] * 3
        self.subject = np.array([[*(self.subjects[x] for x in about), *none][:3] for about in self.about],
                                dtype=np.int32).reshape(n, 3)
        self._id = {int(x): i for i, x in enumerate(self.ids)}
        names = [norm(a.name) for a in self.artists]
        self._key: dict[str, int] = {}
        for i, title in enumerate(self.titles):
            self._key.setdefault(f"{names[owner[i]]}::{norm(title)}", i)
        for i, title in enumerate(self.titles):
            if (plain := _FEATURING.sub("", title)) != title:
                self._key.setdefault(Track(plain, self.artists[owner[i]].name).key, i)
        self._artist: dict[str, int] = {}
        for j, a in enumerate(self.artists):
            best = self._artist.setdefault(names[j], j)
            if a.fans > self.artists[best].fans:
                self._artist[names[j]] = j
        self._artist_id = {a.id: j for j, a in enumerate(self.artists)}
        self.groups: dict[str, list[str]] = {}
        for j, a in enumerate(self.artists):
            for singer in a.singers:
                self.groups.setdefault(norm(singer), []).append(names[j])
        self.bands: dict[int, list[int]] = {}
        for j, a in enumerate(self.artists):
            if a.leader and (leader := self._artist.get(norm(a.leader))) is not None:
                self.bands.setdefault(leader, []).append(j)
        self.leader = {j: leader for leader, bands in self.bands.items() for j in bands}
        order = np.argsort(self.owner, kind="stable")
        starts = np.searchsorted(self.owner[order], np.arange(len(self.artists) + 1))
        self._songs = [order[starts[j]:starts[j + 1]] for j in range(len(self.artists))]
        self.artist_genres = self._artist_genres(genre)
        self.together = self._played_together(together)

    def _played_together(self, lines: Iterable[str]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """For each artist, the ones who share playlists with them and how often, up to 1."""
        found = {}
        for line in lines:
            if line.startswith("#"):
                continue
            artist, _, others = line.rstrip("\n").partition("\t")
            pairs = [other.split("=") for other in others.split(",")]
            known = [(self._artist_id[int(a)], int(x)) for a, x in pairs if int(a) in self._artist_id]
            if known and (j := self._artist_id.get(int(artist))) is not None:
                found[j] = (np.array([k for k, _ in known]),
                            np.array([x for _, x in known], dtype=np.float32) / 9)
        return found

    def __len__(self) -> int:
        return len(self.ids)

    def _artist_genres(self, codes: dict[str, int]) -> np.ndarray:
        """What each artist mostly makes: shares of genre labels over their songs and their own labels."""
        shape = len(self.artists), len(codes) + 1
        songs, own = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
        np.add.at(songs, (self.owner[:, None], self.genres), self.strength)
        for j, a in enumerate(self.artists):
            for label, weight in zip(a.genres, (1.0, 0.5, 0.3), strict=False):
                if label in codes:
                    own[j, codes[label]] += weight
        for table in (songs, own):
            table[:, -1] = 0
            table /= np.maximum(table.sum(axis=1, keepdims=True), 1e-6)
        return 0.65 * songs + 0.35 * own

    def key(self, i: int) -> str:
        """Same identity as `Track.key`, so taste profiles and models line up."""
        return f"{norm(self.artists[self.owner[i]].name)}::{norm(self.titles[i])}"

    def find(self, track: Track) -> int | None:
        if track.deezer_id in self._id:
            return self._id[track.deezer_id]
        if (hit := self._key.get(track.key)) is not None:
            return hit
        plain = _FEATURING.sub("", track.name)
        return self._key.get(Track(plain, track.artist).key) if plain != track.name else None

    def artist(self, name: str) -> int | None:
        return self._artist.get(norm(name))

    def artist_index(self) -> dict[str, int]:
        """Normalized name to artist. The best-known one wins when names repeat."""
        return self._artist

    def artist_songs(self, j: int) -> np.ndarray:
        return self._songs[j]

    def related(self, j: int) -> list[int]:
        """Catalog neighbors that also have songs here, closest first."""
        near = (self._artist_id.get(a) for a in self.artists[j].related)
        return [k for k in near if k is not None and len(self._songs[k])]

    def genre_names(self, i: int) -> list[str]:
        return [vocab.GENRES[g] for g in self.genres[i] if g < len(vocab.GENRES)]

    def tags(self, i: int) -> list[str]:
        """Its main genres, and the feelings and uses it's best at."""
        best = sorted(range(len(_FEELING)), key=lambda k: -int(self.feel[i, k]))[:3]
        return [*self.genre_names(i)[:2], *(vocab.FEELINGS[k] for k in best if self.feel[i, k] >= 7)]

    def track(self, i: int) -> Track:
        return Track(self.titles[i], self.artists[self.owner[i]].name, tags=self.tags(i),
                     listeners=int(self.pop[i] * 1_000_000), deezer_id=int(self.ids[i]),
                     image_url=f"https://api.deezer.com/album/{self.albums[i]}/image?size=medium")

    @staticmethod
    def wanted(genres: Iterable[str]) -> np.ndarray:
        """How close every genre is to the nearest of these."""
        best = np.zeros(len(vocab.GENRES) + 1, dtype=np.float32)
        for g in genres:
            near = np.array(vocab.SIMILARITY[vocab.genre_index(g)], dtype=np.float32)
            best[:-1] = np.maximum(best[:-1], near)
        return best

    def genre_fit(self, wanted: Iterable[str]) -> np.ndarray:
        """How much a song belongs to any of these genres. A rating for the first one itself counts most."""
        wanted = list(wanted)
        fit = (self.wanted(wanted)[self.genres] * self.strength).max(axis=1)
        if not wanted:
            return fit
        own = np.where(self.genres == vocab.genre_index(wanted[0]), self.strength, -1).max(axis=1)
        return np.where(own >= 0, (own + fit) / 2, fit)

    def has_genre(self, genre: str) -> np.ndarray:
        """Whether a song has this very label or one inside it, among others it may have."""
        inside = [vocab.genre_index(g) for g in vocab.GENRES if genre in {g, *vocab.ancestors(g)}]
        return (np.isin(self.genres, inside) & (self.strength >= STRENGTH[4])).any(axis=1)

    def artist_fit(self, wanted: Iterable[str]) -> np.ndarray:
        """How much of each artist's work is in the requested genres. One entry per artist."""
        return self.artist_genres @ self.wanted(wanted)

    def rated(self, feeling: str) -> np.ndarray:
        """Every song's digit for one of vocab.FEELINGS, from 0 to 9."""
        return self.feel[:, _FEELING[feeling]].astype(np.float32)

    def feel_fit(self, weights: dict[str, float], songs: int | slice = slice(None)) -> np.ndarray:
        """How songs are rated for these feelings and uses, on average."""
        wanted = np.zeros(len(_FEELING), dtype=np.float32)
        for name, weight in weights.items():
            wanted[_FEELING[name]] = weight
        return self.feel[songs] @ (wanted / (9 * max(float(wanted.sum()), 1e-6)))

    def subject_fit(self, wanted: np.ndarray) -> np.ndarray:
        """How well what a song is about matches a weight per entry of `subjects`."""
        return (np.append(wanted, 0.0).astype(np.float32)[self.subject] * SUBJECT_WEIGHTS).max(axis=1)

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
    songs, together = tables / "atlas.tsv", tables / "together.tsv"
    if not songs.is_file():
        return None
    with songs.open(encoding="utf-8") as lines:
        return Atlas(lines, together.read_text(encoding="utf-8").splitlines() if together.is_file() else ())
