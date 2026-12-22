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

from . import followup, songsets, vocab
from .atlas import GENRE_WEIGHTS, Atlas, load_atlas
from .facets import read
from .lengths import songs_asked
from .models import Ask, Facets, Intent, Track, norm
from .names import Mention, Names, guesses, mask, share_likes, tokens
from .wording import explained, schools, topics

# How much each kind of evidence counts. Fitted on graded development requests; see docs/atlas.md.
WEIGHTS = {
    "genre": 4.0, "sound": 2.2, "mood": 1.3, "scene": 1.5, "artist": 2.6, "reference": 4.0, "theme": 1.6,
    "set": 6.0, "crowd": 2.0, "popularity": 1.1, "certainty": 0.5, "clash": -2.2, "off topic": -1.6,
    "taste": 0.4, "version": -1.5, "language": -1.3,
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
        self.names = Names(atlas, explained)
        similarity = np.zeros((_NONE, _NONE + 1), dtype=np.float32)
        similarity[:, :_NONE] = np.asarray(vocab.SIMILARITY, dtype=np.float32)
        self.similarity = similarity
        self.artist_keys = [norm(a.name) for a in atlas.artists]
        self.title_keys = [norm(t) for t in atlas.titles]
        self.titles = [tokens(t) for t in atlas.titles]
        self.words: dict[str, list[int]] = defaultdict(list)  # word in a subject or title -> songs
        self.subjects: dict[str, list[int]] = defaultdict(list)  # word in a subject -> songs
        for i in range(len(atlas)):
            subjects = {x for label in atlas.about[i] for x in (label, *label.split())}
            for w in subjects:
                self.subjects[w].append(i)
            for w in subjects.union(self.titles[i]):
                self.words[w].append(i)
        family = {g for g in vocab.GENRES if g == "classical" or "classical" in vocab.ancestors(g)}
        fame = np.minimum(1.0, np.log10(np.maximum(atlas.fans, 10)) / 7)
        self._popular = _SONG_SHARE * atlas.pop + (1 - _SONG_SHARE) * fame
        self.classical = np.isin(atlas.genres, [vocab.genre_index(g) for g in family]).any(axis=1)
        self._links = self._related()
        self._neighbors: dict[int, np.ndarray] = {}
        self._topics: dict[str, np.ndarray] = {}
        self._listed: dict[str, np.ndarray] = {}

    # ---- reading -------------------------------------------------------------
    def read(self, prompt: str, find_artist: Callable[[str], str | None] | None = None) -> Intent:
        """Understand a request and any changes made to it since ("sad songs → less slow")."""
        first, changes = followup.split(prompt)
        i = self._read(first, find_artist)
        for text in changes:
            i = followup.change(i, text, lambda said: self._read(said, find_artist))
        i.raw_prompt = prompt
        return i

    def _read(self, prompt: str, find_artist: Callable[[str], str | None] | None) -> Intent:
        """`find_artist` is asked about at most four names the atlas doesn't have."""
        words, text = songsets.titled(prompt)
        listed = songsets.scan(text, self.names)
        named = [m for m in self.names.scan(text)
                 if not any(s.start < m.end and m.start < s.end for s in listed)]
        mentions = sorted([*named, *listed], key=lambda m: m.start)
        if find_artist:  # first, so that "Sleepy Hallow" isn't also read as sleepy
            for guess in guesses(text, mentions, self.words, explained)[:4]:
                free = all(guess.end <= m.start or m.end <= guess.start for m in mentions)
                if free and (name := find_artist(guess.name)):
                    mentions.append(Mention(guess.start, guess.end, name, like=guess.like))
            mentions = share_likes(text, sorted(mentions, key=lambda m: m.start))
        f, skipped = read(text, mentions)
        f.titled = words
        i = Intent(raw_prompt=prompt, facets=f)
        for k, m in enumerate(mentions):
            if m.collection:
                continue
            if k in skipped:
                i.exclude_artists.append(m.name)
                continue
            i.seed_artists.append(m.name)
            if m.like and not m.title:
                f.like.append(m.name)
            if m.title:
                song = Track(m.title, m.name) if m.song is None else self.atlas.track(m.song)
                i.reference_tracks.append(song)
        i.seed_artists = list(dict.fromkeys(i.seed_artists))
        i.moods = [c for c, w in sorted(f.cues.items(), key=lambda x: -x[1]) if w >= 0.5]
        i.genres = list(dict.fromkeys(ask.style or ask.genres[0] for ask in f.asks))
        i.energy = followup.level(f.energy)
        if count := songs_asked(mask(text, mentions)):
            i.length = count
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

    def listed(self, name: str) -> np.ndarray:
        """The atlas's songs from a collection, most fitting first."""
        if name not in self._listed:
            found = []
            for title, artist in songsets.by_name()[name].songs:
                j = self.names.find(artist)
                song = self.names.song(title, j) if j is not None else None
                found.append(self.atlas.find(Track(title, artist)) if song is None else song)
            self._listed[name] = np.array([i for i in dict.fromkeys(found) if i is not None], dtype=int)
        return self._listed[name]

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
        """Closeness of every artist to one artist, from related-artist links and shared playlists."""
        if j not in self._neighbors:
            if len(self._neighbors) > 256:
                self._neighbors.clear()
            row, col, weight = self._links
            mine = np.zeros(len(self.atlas.artists), dtype=np.float32)
            at = row == j
            mine[col[at]] = weight[at]
            direct = mine / max(float(mine.max()), 1e-6)
            shared = np.bincount(row, weights=weight * mine[col], minlength=len(mine)).astype(np.float32)
            near = 0.5 * direct + 0.5 * np.minimum(1.0, 1.6 * shared)
            if j in self.atlas.together:
                near = 0.3 * near + 0.7 * self._played_with(j)
            near[j] = 1.0
            self._neighbors[j] = near
        return self._neighbors[j]

    def _played_with(self, j: int) -> np.ndarray:
        """Artists on the same playlists as one artist, then the artists on the same playlists as those."""
        near = np.zeros(len(self.atlas.artists), dtype=np.float32)
        others, closeness = self.atlas.together[j]
        near[others] = closeness
        for k, x in zip(others.tolist(), closeness.tolist(), strict=True):
            if x > 0.3 and k in self.atlas.together:
                further, y = self.atlas.together[k]
                near[further] = np.maximum(near[further], 0.8 * x * y)
        return near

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

        limits = self.limits(r)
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
        if f.cues:
            parts["crowd"] = a.crowd_fit(f.cues)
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
        works = [*f.like_sets, *(s for s in f.sets if songsets.kind(s) in songsets.ORIGINS)]
        works = [songs for s in works if len(songs := self.listed(s))]
        member = self._members(f.sets) if f.sets else np.zeros(n, dtype=np.float32)
        if f.like_sets:
            member = np.maximum(member, 0.2 * self._members(f.like_sets))
        if f.sets or f.like_sets:
            parts["set"] = member
        if named or r.songs or guests or works:
            close = np.zeros(len(a.artists), dtype=np.float32)
            alike = []
            for songs in works:
                owners = dict.fromkeys(a.owner[songs[:12]].tolist())
                near = 0.8 * np.max([self.neighbors(j) for j in owners], axis=0)
                close = np.maximum(close, near)
                alike.append((like(songs, 2.4), near))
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
                need = 40 if f.cues or f.asks else 25  # artists
                close = next((x for x in (0.6, 0.45, 0.3, 0.2, 0.1) if len(
                    np.unique(a.owner[allowed & (parts["artist"] >= x)])) >= need), 0.0)
                allowed &= (member > 0) | (parts["artist"] >= close)
            if len(alike) > 1:
                groups += [s * (0.5 + 0.5 * near[a.owner]) for s, near in alike]

        if f.topics or f.about or f.words:
            subjects = self._about(f)
            theme = np.max(subjects, axis=0)
            if f.about or max(f.topics.values(), default=0) >= 1:  # "songs about ..." is a requirement
                plenty = all((allowed & (s >= 0.7)).sum() >= 15 for s in subjects)
                groups += subjects if f.apart and plenty and len(subjects) > 1 else []
                enough = (x for x in (0.7, 0.5, 0.3) if (allowed & (theme >= x)).sum() >= 30)
                allowed &= theme >= next(enough, 0.0)
                # Leaving a small town is best when a song is about both.
                share = 0.2 if f.apart else 0.5
                theme = 1.6 * ((1 - share) * theme + share * np.mean(subjects, axis=0))
            parts["theme"] = theme
        parts["popularity"] = self._popular * {-1: -1.4, 0: 1.0, 1: 2.0}[f.popularity]
        parts["certainty"] = np.array([-1.0, -1.0, 0.0, 0.5], dtype=np.float32)[a.sure]
        parts["version"] = a.alternate.astype(np.float32) * (f.take in (None, "duet"))
        if taste:
            parts["taste"] = np.array([taste(k) for k in self.artist_keys], dtype=np.float32)[a.owner]
        if not (f.languages or f.avoid_languages):
            parts["language"] = self._foreign(r, parts.get("genre"))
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
        labels = [ask.style] if ask.style in vocab.GENRES else ask.genres
        core = np.clip((a.artist_fit(labels) - 0.1) / 0.45, 0.08, 1.0)
        genre = a.genre_fit(labels)
        fit = genre ** 2 * core[a.owner]
        if ask.style:
            school = schools()[ask.style]
            member = np.zeros(len(a.artists), dtype=np.float32)
            for rank, name in enumerate(school.artists):
                if (j := self.names.find(name)) is not None:
                    member[j] = max(member[j], 1.0 - 0.25 * rank / len(school.artists))
            if ask.style in vocab.GENRES:  # labels cover it, so its best-known artists only get a head start
                fit = 0.85 * fit + 0.15 * member[a.owner] * (genre >= 0.45)
            else:  # the artists who define the style, on songs where they play it, then others to fill in
                fit = np.maximum(0.55 * fit, member[a.owner] * np.maximum(0.45, genre))
            if school.years and not ask.era:
                fit = np.where(self._era(school.years) > 0, fit, 0.6 * fit)
        return fit * self._era(ask.era) if ask.era else fit

    def _foreign(self, r: Request, genre: np.ndarray | None) -> np.ndarray:
        """1 for songs in a language this kind of request rarely expects. Instrumentals never count."""
        a = self.atlas
        named = [*r.artists, *r.like, *(j for g in r.guests for j in list(g.near)[:5])]
        listed = [self.listed(s) for s in (*r.facets.sets, *r.facets.like_sets)]
        if named or r.songs or listed:
            rows = np.concatenate([*(a.artist_songs(j) for j in named), *listed,
                                   np.array(r.songs, dtype=int)])
        elif genre is not None:
            rows = np.flatnonzero(genre >= 0.8 * genre.max())
        else:
            rows = np.empty(0, dtype=int)
        rows = rows[~a.instrumental[rows] & (a.language[rows] != "xx")]
        share = Counter(a.language[rows].tolist()) if len(rows) else Counter(en=1)
        top = max(share.values(), default=1)
        expected = {lang: count / top for lang, count in share.items()}
        rare = np.array([1.0 - min(1.0, 1.6 * expected.get(x, 0.0)) for x in a.languages], dtype=np.float32)
        return np.where(a.instrumental | (a.language == "xx"), 0.0, rare)

    def _sound(self, f: Facets) -> np.ndarray:
        a = self.atlas
        described = [(vocab.CUES[c], w) for c, w in f.cues.items() if c in vocab.DESCRIPTIVE]
        used = described or [(vocab.CUES[c], w) for c, w in f.cues.items()]
        total, weight = np.zeros(len(a), dtype=np.float32), 0.0
        if f.energy:
            total, weight = a.range_fit(0, f.energy), 1.0
        columns = (0, "energy", 0.0 if f.energy else 1.0), (1, "valence", 0.6), (2, "dance", 0.4)
        step = f.shift or (0.0, 0.0, 0.0)  # "sad → less sad", still within what songs can be
        for column, name, share in columns:
            spans = [((min(s[0] + step[column], 7.5), max(s[1] + step[column], 2.5)), w)
                     for c, w in used if (s := getattr(c, name))]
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
            wanted = topics()[name].subjects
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

    def _about(self, f: Facets) -> list[np.ndarray]:
        """How well what each song is about fits each subject in the request."""
        fits = [w * self.atlas.subject_fit(self.topic(name)) for name, w in f.topics.items()]
        if f.about:
            said, words = self._theme(f.about, self.words), {*f.about}
            same = (k for k, t in enumerate(f.topics)
                    if any(words <= {*s.split()} for s in topics()[t].subjects))
            if (k := next(same, None)) is None:
                fits.append(said)
            else:
                fits[k] = np.maximum(fits[k], said)
        elif f.words and not fits:  # words nothing explained are a hint, and say nothing about titles
            fits.append(0.35 * self._theme(f.words, self.subjects))
        return fits

    def _theme(self, words: Iterable[str], table: dict[str, list[int]]) -> np.ndarray:
        fit = np.zeros(len(self.atlas), dtype=np.float32)
        words = list(words)
        for w in words:
            forms = {w, w.rstrip("s"), w + "s", re.sub(r"ing$", "", w), re.sub(r"ing$", "e", w)}
            hits = {i for x in forms if len(x) > 2 for i in table.get(x, ())}
            if hits:
                fit[list(hits)] += 1.0
        return np.minimum(1.0, fit / max(1, min(2, len(words))))

    def _members(self, names: Iterable[str]) -> np.ndarray:
        """How central each song is to any of these collections, from 0.7 to 1, or 0 outside them."""
        fit = np.zeros(len(self.atlas), dtype=np.float32)
        for songs in map(self.listed, names):
            fit[songs] = np.maximum(fit[songs], np.linspace(1.0, 0.7, len(songs), dtype=np.float32))
        return fit

    def _takes(self, kind: str) -> np.ndarray:
        """Songs that are a duet, cover, live recording or remix."""
        words = {"duet": ("feat", "ft", "with"), "live": ("live",), "remix": ("remix",)}
        named = {k: np.array([not {*w}.isdisjoint(t.split()) for t in self.title_keys])
                 for k, w in words.items()}
        if kind == "duet":
            return named["duet"] | np.array([bool(c) for c in self.atlas.credits])
        return self.atlas.alternate & ~named["live"] & ~named["remix"] if kind == "cover" else named[kind]

    def limits(self, r: Request) -> np.ndarray:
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
        for era in f.avoid_eras:
            ok &= self._era(era) == 0
        if f.vocals == "i":
            ok &= a.instrumental
        elif f.vocals == "v":
            ok &= ~a.instrumental
        elif f.vocals:
            ok &= (a.vocal == f.vocals) & ~a.instrumental
        if f.acoustic:
            ok &= a.acoustic
        if f.clean or any(vocab.CUES[c].clean for c in f.cues if c in vocab.CUES):
            ok &= ~a.explicit
        if f.take:
            ok &= self._takes(f.take)
        for take in f.avoid_takes:
            ok &= ~(a.acoustic if take == "acoustic" else self._takes(take))
        if f.seconds:
            ok &= (a.seconds >= f.seconds[0]) & (a.seconds <= f.seconds[1])
        for genre in f.avoid_genres:
            ok &= a.genre_fit([genre]) < 0.75
        for style in f.avoid_styles:
            known = [j for x in schools()[style].artists if (j := self.names.find(x)) is not None]
            ok &= ~(np.isin(a.owner, known) & (a.genre_fit(list(schools()[style].labels)) > 0.5))
        if f.avoid_about:
            ok &= self._theme(f.avoid_about, self.words) == 0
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
        asked = self._members(f.sets) > 0
        if "holiday" not in f.cues and "holiday" not in f.genres:
            ok &= ~a.holiday | asked
        if not ({"children's", "disney"} & set(f.genres)) and "family" not in f.cues and not f.clean:
            ok &= ~a.kids | asked
        if f.avoid_sets:
            ok &= self._members(f.avoid_sets) == 0
        for words in f.titled:
            want = tokens(words)
            ok &= np.array([any(t[x:x + len(want)] == want for x in range(len(t))) for t in self.titles])
        # "Produced by X" and "with a sax solo" are requirements while enough songs meet them.
        only = self._members(s for s in f.sets if songsets.kind(s) in ("producer", "sound", "list")) > 0
        return ok & only if (ok & only).sum() >= 40 else ok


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
