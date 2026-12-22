"""Read a request and score every song in the bundled atlas against it.

This is local and deterministic. Only names the atlas doesn't have need the catalog. Scores are
sums of named parts, so the app can say why a song was picked. `mix.py` turns them into a playlist.
"""

from __future__ import annotations

import re
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import httpx
import numpy as np

from . import vocab
from .atlas import GENRE_WEIGHTS, Atlas, load_atlas
from .facets import explained, read, schools, topics
from .intent import LENGTH
from .models import Ask, Facets, Intent, Track, norm
from .names import Names, guesses, tokens

# How much each kind of evidence counts. Fitted on graded development requests; see docs/atlas.md.
WEIGHTS = {
    "genre": 4.0, "sound": 2.2, "mood": 1.3, "scene": 1.5, "artist": 2.6, "reference": 4.0, "theme": 1.6,
    "popularity": 1.1, "certainty": 0.5, "clash": -2.2, "off topic": -1.6, "taste": 0.4, "version": -1.5,
    "language": -1.3,
}
_SONG_SHARE = 0.65  # of popularity. The rest is the artist's.
_NONE = len(vocab.GENRES)
# These words say little on their own inside a longer subject.
_VAGUE = frozenset({"love", "life", "time", "power", "change", "body", "fun", "night", "war", "light"})
_NEW = re.compile(r"\b(new to me|new music|discover\w*|haven'?t heard|never heard|fresh|deep cuts?|"
                  r"underground|hidden gems?|undiscovered)\b", re.I)
_FAMILIAR = re.compile(r"\b(my (?:favou?rites?|top|library|usual)|favou?rites|familiar|"
                       r"i (?:already )?know)\b", re.I)


@dataclass
class Guest:
    """An artist the atlas doesn't have, placed by the artists listeners play with them."""

    name: str
    near: dict[int, float]  # atlas artist -> closeness
    like: bool = False


@dataclass
class Request:
    """An intent resolved against the atlas."""

    facets: Facets
    artists: list[int] = field(default_factory=list)  # "X for a run": play X
    like: list[int] = field(default_factory=list)  # "like X": play music similar to X
    songs: list[int] = field(default_factory=list)  # "like this song"
    guests: list[Guest] = field(default_factory=list)
    banned: set[str] = field(default_factory=set)  # normalized artist names

    @property
    def has_direction(self) -> bool:
        placed = any(g.near for g in self.guests)
        return bool(self.artists or self.like or self.songs or placed or self.facets)


@dataclass
class Profile:
    """What a song or an artist's catalog sounds like, for finding similar music."""

    genres: np.ndarray  # weight per genre
    sound: np.ndarray  # energy, valence, danceability
    width: float  # how far from `sound` still counts as similar
    moods: np.ndarray
    year: float
    language: str
    vocal: str


class Matcher:
    def __init__(self, atlas: Atlas):
        self.atlas = atlas
        self.names = Names(atlas)
        similarity = np.zeros((_NONE, _NONE + 1), dtype=np.float32)
        similarity[:, :_NONE] = np.asarray(vocab.SIMILARITY, dtype=np.float32)
        self.similarity = similarity
        self.artist_keys = [norm(a.name) for a in atlas.artists]
        self.title_keys = [norm(t) for t in atlas.titles]
        self.titles = [tokens(t) for t in atlas.titles]
        self.words: dict[str, list[int]] = defaultdict(list)  # theme or title word -> songs
        for i in range(len(atlas)):
            subjects = atlas.about[i]
            for w in {*(x for label in subjects for x in label.split()), *subjects, *self.titles[i]}:
                self.words[w].append(i)
        family = {g for g in vocab.GENRES if g == "classical" or "classical" in vocab.ancestors(g)}
        fame = np.minimum(1.0, np.log10(np.maximum(atlas.fans, 10)) / 7)
        self._popular = _SONG_SHARE * atlas.pop + (1 - _SONG_SHARE) * fame
        self.classical = np.isin(atlas.genres, [vocab.genre_index(g) for g in family]).any(axis=1)
        self._links = self._related()
        self._neighbors: dict[int, np.ndarray] = {}
        self._topics: dict[str, np.ndarray] = {}

    # ---- reading -------------------------------------------------------------
    def read(self, prompt: str, find_artist: Callable[[str], str | None] | None = None) -> Intent:
        """Understand a request. `find_artist` is asked about at most three names the atlas doesn't have."""
        mentions = self.names.scan(prompt)
        f, skipped = read(prompt, mentions)
        i = Intent(raw_prompt=prompt, facets=f)
        for k, m in enumerate(mentions):
            if k in skipped:
                i.exclude_artists.append(m.name)
                continue
            i.seed_artists.append(m.name)
            if m.like and not m.title:
                f.like.append(m.name)
            if m.title:
                song = Track(m.title, m.name) if m.song is None else self.atlas.track(m.song)
                i.reference_tracks.append(song)
        if find_artist:
            for guess in guesses(prompt, mentions, self.words, explained)[:3]:
                if name := find_artist(guess.name):
                    (i.exclude_artists if guess.negative else i.seed_artists).append(name)
                    if guess.like:
                        f.like.append(name)
        i.seed_artists = list(dict.fromkeys(i.seed_artists))
        i.moods = [c for c, w in sorted(f.cues.items(), key=lambda x: -x[1]) if w >= 0.5]
        i.genres = list(dict.fromkeys(ask.style or ask.genres[0] for ask in f.asks))
        if f.energy:
            i.energy = "low" if f.energy[1] <= 4.5 else "high" if f.energy[0] >= 6 else None
        if count := LENGTH.search(prompt.lower()):
            i.length = max(5, min(int(count[1]), 100))
        elif f.minutes:
            i.length = max(5, min(round(f.minutes / 3.6), 100))
        i.discovery = 0.8 if _NEW.search(prompt) else 0.2 if _FAMILIAR.search(prompt) else 0.5
        return i

    def request(self, i: Intent, catalog=None) -> Request:
        """Place an intent's names in the atlas, unknown artists by whom the catalog relates them to."""
        r = Request(i.facets, banned={norm(a) for a in i.exclude_artists})
        like = {norm(a) for a in i.facets.like}
        owners = set()
        for t in i.reference_tracks:
            owners.add(norm(t.artist))
            song, artist = self.atlas.find(t), self.names.find(t.artist)
            if song is None and artist is not None:
                song = self.names.song(t.name, artist)
            if song is not None:
                r.songs.append(song)
            else:
                like.add(norm(t.artist))
        for name in dict.fromkeys(i.seed_artists):
            similar = norm(name) in like
            if (j := self.names.find(name)) is None:
                if norm(name) not in r.banned:
                    r.guests.append(Guest(name, self._place(name, catalog), similar))
            elif similar:
                r.like.append(j)
            elif norm(name) not in owners:  # "like SONG by X" isn't a request for more X
                r.artists.append(j)
        r.like = [j for j in dict.fromkeys(r.like) if j not in r.artists]
        return r

    def _place(self, name: str, catalog) -> dict[int, float]:
        near: dict[int, float] = {}
        try:
            for rank, (other, _) in enumerate(catalog.similar_artists(name, limit=30) if catalog else []):
                if (j := self.names.find(other)) is not None:
                    near[j] = max(near.get(j, 0), 0.95 - 0.02 * rank)
        except (httpx.HTTPError, OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            pass
        return near

    # ---- similarity ------------------------------------------------------------
    def neighbors(self, j: int) -> np.ndarray:
        """Closeness of every artist to one artist: listed as related, or related to the same artists."""
        if j not in self._neighbors:
            if len(self._neighbors) > 256:
                self._neighbors.clear()
            row, col, weight = self._links
            mine = np.zeros(len(self.atlas.artists), dtype=np.float32)
            at = row == j
            mine[col[at]] = weight[at]
            direct = mine / max(float(mine.max()), 1e-6)
            shared = np.bincount(row, weights=weight * mine[col], minlength=len(mine)).astype(np.float32)
            self._neighbors[j] = 0.5 * direct + 0.5 * np.minimum(1.0, 1.6 * shared)
            self._neighbors[j][j] = 1.0
        return self._neighbors[j]

    def _related(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Related-artist links in both directions, each artist's scaled to unit length."""
        a = self.atlas
        links: dict[tuple[int, int], float] = {(j, j): 1.0 for j in range(len(a.artists))}
        for j in range(len(a.artists)):
            for rank, k in enumerate(a.related(j)):
                w = max(0.95 - 0.025 * rank, 0.3)
                links[j, k] = max(links.get((j, k), 0), w)
                links[k, j] = max(links.get((k, j), 0), w)
        row, col = np.array(list(links), dtype=np.int32).reshape(-1, 2).T
        weight = np.array(list(links.values()), dtype=np.float32)
        size = np.sqrt(np.bincount(row, weights=weight ** 2, minlength=len(a.artists)))
        return row, col, (weight / np.maximum(size, 1e-6)[row]).astype(np.float32)

    def profile(self, songs: np.ndarray, width: float) -> Profile:
        a = self.atlas
        genres = np.zeros(_NONE + 1, dtype=np.float32)
        moods = np.zeros(len(vocab.MOODS) + 1, dtype=np.float32)
        for i in songs:
            np.add.at(genres, a.genres[i], GENRE_WEIGHTS)
            np.add.at(moods, a.moods[i], 1.0)
        genres, moods = genres[:_NONE] / max(genres[:_NONE].sum(), 1e-6), moods[:-1] / max(1, len(songs))
        years = a.years[songs]
        languages = Counter(a.language[i] for i in songs)
        return Profile(genres, a.sound[songs].mean(axis=0), width, moods, float(np.median(years)),
                       str(languages.most_common(1)[0][0]), str(a.vocal[songs[0]]))

    def similar(self, p: Profile) -> np.ndarray:
        """How alike each song is to a profile, in [0, 1]."""
        a = self.atlas
        genre = ((p.genres @ self.similarity)[a.genres] * GENRE_WEIGHTS).max(axis=1)
        gap = (a.sound - p.sound) / np.array([1.0, 1.25, 1.35], dtype=np.float32)
        sound = np.exp(-(gap ** 2).sum(axis=1) / (2 * p.width ** 2))
        mood = np.append(p.moods, 0.0)[a.moods].sum(axis=1)
        mood = np.minimum(1.0, mood / max(1.0, float(np.sort(p.moods)[::-1][:3].sum())))
        era = np.exp(-np.abs(a.years - p.year) / 14)
        same = (a.language == p.language).astype(np.float32)
        return 0.42 * genre + 0.24 * sound + 0.12 * mood + 0.14 * era + 0.08 * same

    # ---- scoring ---------------------------------------------------------------
    def score(self, r: Request, taste: Callable[[str], float] | None = None,
              ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Score parts, a mask of songs that satisfy the hard limits, and each song's group in a blend."""
        a, f, n = self.atlas, r.facets, len(self.atlas)
        parts: dict[str, np.ndarray] = {}
        allowed = np.ones(n, dtype=bool)
        groups: list[np.ndarray] = []

        limits = self._limits(r)
        if f.asks:
            fits = [self._ask(ask) for ask in f.asks]
            best = np.max(fits, axis=0)
            parts["genre"] = 0.8 * best + 0.2 * np.mean(fits, axis=0) if len(fits) > 1 else best
            groups += fits if len(fits) > 1 else []
            # Stay with the real thing when there is plenty of it.
            allowed &= best >= next((x for x in (0.7, 0.5, 0.35) if (limits & (best >= x)).sum() >= 40), 0.2)
        allowed &= limits

        cues = [(vocab.CUES[c], w) for c, w in f.cues.items() if c in vocab.CUES]
        moods: dict[str, float] = {}
        scenes: dict[str, float] = {}
        clash: dict[str, float] = {}
        for cue, w in cues:
            for table, labels in ((moods, cue.moods), (scenes, cue.scenes)):
                for label, x in labels.items():
                    table[label] = max(table.get(label, 0.0), x * w)
            for label in cue.avoid:
                clash[label] = max(clash.get(label, 0.0), w)
        for label in [*moods, *scenes]:
            if max(moods.get(label, 0), scenes.get(label, 0)) >= 0.5:
                clash.pop(label, None)
        for name in f.avoid_cues:
            cue = vocab.CUES[name]
            for label, x in {**cue.moods, **cue.scenes}.items():
                if x >= 0.75:
                    clash[label] = 1.6
        if f.energy or cues:
            parts["sound"] = self._sound(f)
        if moods:
            parts["mood"] = a.mood_fit({k: w for k, w in moods.items() if k in vocab.MOODS})
        if scenes:
            parts["scene"] = a.scene_fit({k: w for k, w in scenes.items() if k in vocab.SCENES})
        if clash:
            bad = np.maximum(a.mood_fit({k: w for k, w in clash.items() if k in vocab.MOODS}),
                             0.8 * a.scene_fit({k: w for k, w in clash.items() if k in vocab.SCENES}))
            parts["clash"] = bad
        off: dict[str, float] = {}
        for name, w in f.cues.items():
            for topic, x in vocab.CUE_OFF_TOPICS.get(name, {}).items():
                off[topic] = max(off.get(topic, 0.0), x * w)
        if off := {t: w for t, w in off.items() if f.topics.get(t, 0) < 0.3}:
            parts["off topic"] = self._subjects(off)

        # Artists and songs the request names.
        named = [*r.artists, *r.like]
        guests = [g for g in r.guests if g.near]

        def like(songs: np.ndarray, width: float) -> np.ndarray:
            p = self.profile(songs, width)
            if f.shift:  # "like X but slower" is a step away from X
                p.sound = np.clip(p.sound + np.array(f.shift, dtype=np.float32), 1, 9)
                moved.append(p.sound)
            return self.similar(p)

        moved: list[np.ndarray] = []
        if named or r.songs or guests:
            close = np.zeros(len(a.artists), dtype=np.float32)
            alike = []
            for g in guests:
                near = np.zeros(len(a.artists), dtype=np.float32)
                for j, x in g.near.items():
                    near = np.maximum(near, x * self.neighbors(j) if x > 0.85 else 0)
                    near[j] = max(near[j], x)
                close = np.maximum(close, near)
                songs = np.concatenate([a.artist_songs(j)[:8] for j in list(g.near)[:5]])
                alike.append((like(songs, 2.2), near))
            for j in named:
                near = self.neighbors(j)
                close = np.maximum(close, near)
                songs = a.artist_songs(j)
                alike.append((like(songs, 2.0), near))
            for i in r.songs:
                near = self.neighbors(int(a.owner[i]))
                close = np.maximum(close, 0.95 * near)
                alike.append((like(np.array([i]), 1.5), near))
            parts["artist"] = close[a.owner]
            parts["reference"] = np.max([s for s, _ in alike], axis=0)
            if moved:
                gap = (a.sound - np.mean(moved, axis=0)) / np.array([1.0, 1.25, 1.35], dtype=np.float32)
                parts["sound"] = np.exp(-(gap ** 2).sum(axis=1) / 5)
            if not r.artists:  # "like X" stays in X's neighborhood while it has enough to offer
                enough = 80 if f.cues or f.asks else 50
                allowed &= parts["artist"] >= next((x for x in (0.6, 0.45, 0.3, 0.2, 0.1) if (
                    allowed & (parts["artist"] >= x)).sum() >= enough), 0.0)
            if len(alike) > 1:
                groups += [s * (0.5 + 0.5 * near[a.owner]) for s, near in alike]

        if f.topics or f.about or f.words:
            theme = self._about(f)
            if f.about or max(f.topics.values(), default=0) >= 1:  # "songs about ..." is a requirement
                enough = (x for x in (0.7, 0.5, 0.3) if (allowed & (theme >= x)).sum() >= 30)
                allowed &= theme >= next(enough, 0.0)
                theme = 1.6 * theme
            parts["theme"] = theme
        parts["popularity"] = self._popular * {-1: -1.4, 0: 1.0, 1: 2.0}[f.popularity]
        parts["certainty"] = np.array([-1.0, -1.0, 0.0, 0.5], dtype=np.float32)[a.sure]
        parts["version"] = a.alternate.astype(np.float32)
        if taste:
            parts["taste"] = np.array([taste(k) for k in self.artist_keys], dtype=np.float32)[a.owner]
        if not (f.languages or f.avoid_languages):
            parts["language"] = self._foreign(r)
        parts = {k: WEIGHTS[k] * x for k, x in parts.items()}
        group = np.argmax(groups, axis=0) if groups else np.zeros(n, dtype=int)
        return parts, allowed, group

    @staticmethod
    def popularity(r: Request) -> float:
        """What a song's own popularity adds to its score, from none to all of it."""
        return WEIGHTS["popularity"] * _SONG_SHARE * {-1: -1.4, 0: 1.0, 1: 2.0}[r.facets.popularity]

    def _ask(self, ask: Ask) -> np.ndarray:
        """Fit to one requested sound, in [0, 1].

        One dance single doesn't make a pop star a house act, so a song's own label counts
        for less when the rest of the artist's work is something else.
        """
        a = self.atlas
        core = np.clip((a.artist_fit(ask.genres) - 0.1) / 0.45, 0.08, 1.0)
        genre = a.genre_fit(ask.genres)
        fit = genre ** 2 * core[a.owner]
        if ask.style:
            # The artists who define the style, on the songs where they play it. Others only fill in.
            school = schools()[ask.style]
            member = np.zeros(len(a.artists), dtype=np.float32)
            for rank, name in enumerate(school.artists):
                if (j := self.names.find(name)) is not None:
                    member[j] = max(member[j], 1.0 - 0.25 * rank / len(school.artists))
            fit = np.maximum(0.55 * fit, member[a.owner] * np.maximum(0.45, genre))
            if school.years and not ask.era:
                fit = np.where(self._era(school.years) > 0, fit, 0.6 * fit)
        return fit * self._era(ask.era) if ask.era else fit

    def _foreign(self, r: Request) -> np.ndarray:
        """1 for songs in a language this kind of request rarely expects. Instrumentals never count."""
        a = self.atlas
        named = [*r.artists, *r.like, *(j for g in r.guests for j in list(g.near)[:5])]
        if named or r.songs:
            rows = np.concatenate([*(a.artist_songs(j) for j in named), np.array(r.songs, dtype=int)])
        elif r.facets.asks:
            rows = np.flatnonzero(a.genre_fit(r.facets.genres) >= 0.9)
        else:
            rows = np.empty(0, dtype=int)
        rows = rows[~a.instrumental[rows]]
        share = Counter(a.language[rows].tolist()) if len(rows) else Counter(en=1)
        top = max(share.values(), default=1)
        expected = {lang: count / top for lang, count in share.items()}
        rare = np.array([1.0 - min(1.0, 1.6 * expected.get(x, 0.0)) for x in a.languages], dtype=np.float32)
        return np.where(a.instrumental, 0.0, rare)

    def _sound(self, f: Facets) -> np.ndarray:
        a = self.atlas
        described = [(vocab.CUES[c], w) for c, w in f.cues.items() if c in vocab.DESCRIPTIVE]
        used = described or [(vocab.CUES[c], w) for c, w in f.cues.items()]
        total, weight = np.zeros(len(a), dtype=np.float32), 0.0
        if f.energy:
            total, weight = a.range_fit(0, f.energy), 1.0
        columns = (0, "energy", 0.0 if f.energy else 1.0), (1, "valence", 0.6), (2, "dance", 0.4)
        for column, name, share in columns:
            spans = [(getattr(c, name), w) for c, w in used if getattr(c, name)]
            if share and spans:
                fit = sum(w * a.range_fit(column, s) for s, w in spans) / sum(w for _, w in spans)
                total, weight = total + share * fit, weight + share
        return total / weight if weight else np.ones(len(a), dtype=np.float32)

    def _era(self, span: tuple[int, int]) -> np.ndarray:
        y = self.atlas.years
        return ((y >= span[0]) & (y <= span[1])).astype(np.float32)

    def topic(self, name: str) -> np.ndarray:
        """How well each lyric subject in the atlas fits a topic."""
        if name not in self._topics:
            wanted = topics()[name]
            parts = [(set(s.split()), w) for s, w in wanted.items() if s not in _VAGUE]

            def fit(subject: str) -> float:
                words = set(subject.split())
                partly = (0.6 * w for part, w in parts if part <= words)
                return wanted.get(subject) or max(partly, default=0.0)

            self._topics[name] = np.array([fit(s) for s in self.atlas.subjects], dtype=np.float32)
        return self._topics[name]

    def _subjects(self, weights: dict[str, float]) -> np.ndarray:
        """Best match between any weighted topic and what each song is about."""
        return self.atlas.subject_fit(np.max([w * self.topic(name) for name, w in weights.items()], axis=0))

    def _about(self, f: Facets) -> np.ndarray:
        fit = self._subjects(f.topics) if f.topics else np.zeros(len(self.atlas), dtype=np.float32)
        if f.about:
            fit = np.maximum(fit, self._theme(f.about))
        elif f.words:
            fit = np.maximum(fit, 0.35 * self._theme(f.words))
        return fit

    def _theme(self, words: Iterable[str]) -> np.ndarray:
        fit = np.zeros(len(self.atlas), dtype=np.float32)
        words = list(words)
        for w in words:
            forms = {w, w.rstrip("s"), w + "s", re.sub(r"ing$", "", w), re.sub(r"ing$", "e", w)}
            hits = {i for x in forms if len(x) > 2 for i in self.words.get(x, ())}
            if hits:
                fit[list(hits)] += 1.0
        return np.minimum(1.0, fit / max(1, min(2, len(words))))

    def _limits(self, r: Request) -> np.ndarray:
        """Constraints a good playlist never breaks."""
        a, f = self.atlas, r.facets
        ok = np.ones(len(a), dtype=bool)
        if r.banned:
            named = _whole(r.banned)
            guest = [any(named.search(norm(c)) for c in credits) for credits in a.credits]
            ok &= ~np.array([bool(named.search(k)) for k in self.artist_keys], dtype=bool)[a.owner]
            ok &= ~np.array(guest, dtype=bool)
            if longer := [b for b in r.banned if len(b) > 3]:  # shorter names are often words in a title
                titled = _whole(longer)
                ok &= ~np.array([bool(titled.search(t)) for t in self.title_keys], dtype=bool)
        for i in r.songs:  # not the song itself, nor another release of it
            for k in a.artist_songs(int(a.owner[i])):
                if self.titles[k][:len(self.titles[i])] == self.titles[i]:
                    ok[k] = False
        if f.era:
            ok &= self._era(f.era) > 0
        if f.languages:
            ok &= np.isin(a.language, f.languages)
        if f.avoid_languages:
            ok &= ~np.isin(a.language, f.avoid_languages)
        if f.vocals == "i":
            ok &= a.instrumental
        elif f.vocals:
            ok &= (a.vocal == f.vocals) & ~a.instrumental
        if f.acoustic:
            ok &= a.acoustic
        if f.clean or any(vocab.CUES[c].clean for c in f.cues if c in vocab.CUES):
            ok &= ~a.explicit
        if f.seconds:
            ok &= (a.seconds >= f.seconds[0]) & (a.seconds <= f.seconds[1])
        for genre in f.avoid_genres:
            ok &= a.genre_fit([genre]) < 0.75
        if f.avoid_about:
            ok &= self._theme(f.avoid_about) == 0
        if f.avoid_topics:
            ok &= self._subjects(dict.fromkeys(f.avoid_topics, 1.0)) < 0.45
        for name in f.avoid_cues:
            if name == "ballad":
                ok &= ~((a.sound[:, 0] <= 4) & (a.sound[:, 2] <= 5))
            elif span := vocab.CUES[name].energy:
                if span[0] >= 6:
                    ok &= a.sound[:, 0] < span[0]
                elif span[1] <= 4.5:
                    ok &= a.sound[:, 0] > span[1] - 1
            if name in ("sad", "melancholy", "heartbreak", "lonely"):
                ok &= a.mood_fit({"sad": 1.0, "heartbroken": 1.0, "melancholic": 1.0, "lonely": 1.0}) < 0.6
        if "holiday" not in f.cues and "holiday" not in f.genres:
            ok &= ~a.holiday
        if not ({"children's", "disney"} & set(f.genres)) and "family" not in f.cues and not f.clean:
            ok &= ~a.kids
        return ok


def _whole(names: Iterable[str]) -> re.Pattern:
    """Any of these names as whole words."""
    return re.compile(rf"(?<![^\W_])(?:{'|'.join(map(re.escape, names))})(?![^\W_])")


_lock = threading.Lock()
_loaded: list[Matcher | None] = []


def load_matcher() -> Matcher | None:
    """One matcher per process, shared by every account. It holds nothing about a listener."""
    with _lock:
        if not _loaded:
            atlas = load_atlas()
            _loaded.append(Matcher(atlas) if atlas else None)
        return _loaded[0]
