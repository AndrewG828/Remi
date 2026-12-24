"""Read a request and score every song in the bundled atlas against it.

This is local and deterministic. Only names the atlas doesn't have need the catalog. Scores are
sums of named parts, so the app can say why a song was picked. `WEIGHTS` says how much each part
counts. It's fitted on graded development requests; see docs/atlas.md. `mix.py` turns the scores
into a playlist.
"""

from __future__ import annotations

import gc
import math
import re
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations

import httpx
import numpy as np

from . import albums, followup, picks, songsets, vocab
from .atlas import Atlas, load_atlas
from .facets import read
from .lengths import songs_asked
from .models import Ask, Facets, Intent, Track, norm
from .names import Mention, Names, bare, clean_title, guesses, mask, own_part, share_likes, tokens, whole
from .plainly import at_home, listed_after_refusal, no_hits, plainly, refused
from .tastes import directions
from .wording import explained, schools, topics
from .years import Span, ever, flavor

WEIGHTS = {
    "genre": 5.8, "mood": 3.7, "sound": 1.0, "artist": 3.9, "reference": 5.7, "theme": 1.1, "set": 6.0,
    "beside": 6.0, "picked": 2.0, "moment": 4.5, "popularity": 0.2, "taste": 0.5, "version": -0.6,
    "language": -0.7, "unwanted": -6.0,
}
_KNOWN_FOR = 3.5
_HEARSAY = 0.7
_ESSENTIAL = 12.0
_ALONGSIDE = 0.3
_THEIRS = 5
_LOOSE = 0.2
_CLOSE = 0.5
_SONG_SHARE = 0.65
_NONE = len(vocab.GENRES)
_VAGUE = frozenset({"love", "life", "time", "power", "change", "body", "fun", "night", "war", "light"})
_NEW = re.compile(r"\b(new to me|new music|discover\w*|haven'?t heard|never heard|fresh|deep cuts?|"
                  r"underground|hidden gems?|undiscovered)\b", re.I)
_FAMILIAR = re.compile(r"\b(my (?:favou?rites?|top|library|usual)|favou?rites|familiar|"
                       r"i (?:already )?know)\b(?! (?:this|that|it|what|how|you|he|she|they)\b)", re.I)
_NOT_NEW = re.compile(r"\b(?:no|nothing|not|without|don'?t want(?: any)?)\s+(?:\w+\s+)?(?:new music|new to me|discover\w*|undiscovered|new artists)\b", re.I)
_OLD_TO_ME = re.compile(r"\b(?:songs?|artists?|stuff|music|only)\s+(?:that\s+)?i(?:'ve)?\s+(?:already\s+)?(?:know|liked|saved|listen to|love)\b|\bmy\s+(?:liked|saved)\b", re.I)
_NEW_TO_ME = re.compile(
    r"\b(?:nothing|no|not|none of|never|isn'?t|aren'?t|don'?t play|outside(?: of)?|other than|tired of|sick of|bored (?:of|with)|(?:different|away) from)\s+(?:\w+\s+){0,3}?"
    r"(?:the same (?:old )?(?:songs?|music|playlists?|stuff|tracks)|(?:i|i've|ive)\s+(?:already\s+|usually\s+|always\s+)*(?:know|heard|listen|play|have|like)|(?:my|the)\s+(?:favou?rites?|top|library|usual|playlists?)|familiar)\b|"
    r"\bi\s+(?:don'?t|do not|haven'?t|have not|never)\s+(?:already\s+|usually\s+|really\s+)?(?:know|heard|hear|listened)\b(?!\s+(?:what|how|why|if|whether|where|who)\b)|\bi'?ve never\b|\bunfamiliar\b|\bnew artists\b", re.I)
_LONG = re.compile(r"\s{2,}|(([^\w\s])\2{2})\2+|((?:[,.;-]\s){3})(?:[,.;-]\s)+")
_BABY = re.compile(r"\b(?:had|have|having|made)\s+a\s+(?:baby|kid|child|love\s?child)\b|\blove\s?child\s+of\b", re.I)
_DECADE_STYLE = re.compile(r"\b(?:19|20)?\d0'?s[\s-]+(?:style[d]?|inspired|influenced|sounding|leaning|flavou?red|tinged|type|esque)\b", re.I)
_OCCASIONS = {"holiday", "children's"}
_HOME = {"k-pop": "ko", "j-pop": "ja"}
_LOCAL = {"k-pop": {"hip-hop": "k-hip-hop", "rnb": "k-rnb", "rock": "k-rock", "folk": "k-indie"}, "j-pop": {"rock": "j-rock"}}
_ANY_POP = {"pop", "dance pop", "teen pop", "electropop", "synthpop"}
_SLOW = {"ballad", "mellow", "calm", "chill"}
_GROUPS = {"girl groups": "girl groups", "boy bands": "boy groups"}
_STARTS = re.compile(r"\b(?:start|open|begin|kick)(?:s|ing)?\s+(?:(?:it|this|things|the \w+|us|me|off|out)\s+)*(?:from|with)\s+[\"“'‘]?$", re.I)
_USUAL, _STEP, _WIDTH = 30, 2.5, 4.0
_YEARS = 7
_FITTING, _CHOICE = 400, 40
_HIT, _DEEP, _KNOWN = 0.1, 0.2, 0.12
_GAPS = np.array([1.0, 1.25, 1.35], dtype=np.float32)
_STEPS = {
    "gentle": (-0.8, 0, -0.2), "smooth": (-0.4, 0.2, 0), "dreamy": (-0.4, 0, -0.2), "sad": (-0.2, -1, -0.1),
    "dark": (0, -0.8, 0), "angry": (0.4, -0.5, 0), "happy": (0.2, 1, 0.1), "hopeful": (0, 0.7, 0),
    "playful": (0.2, 0.5, 0.3), "hype": (0.9, 0, 0.3), "epic": (0.4, 0, 0), "fast": (0.9, 0, 0.2),
    "party": (0.6, 0.3, 0.6), "club": (0.5, 0, 1), "workout": (0.9, 0.1, 0.2), "driving": (0.4, 0, 0),
    "night": (-0.2, -0.2, 0), "study": (-0.6, 0, -0.2), "sleep": (-0.8, 0, -0.3), "dinner": (-0.5, 0.2, 0),
    "morning": (-0.2, 0.5, 0), "summer": (0.3, 0.7, 0.3), "cozy": (-0.6, 0.2, -0.2),
    "singalong": (0.3, 0.2, 0), "celebration": (0.5, 0.7, 0.3),
}
_RAP = re.compile(r"\b(?:t?rap|hip-hop)\b")
_REQUIRED = ("producer", "sound", "list")
_SONG_BY = (r"(?i)(?:^|\b(?:songs?|music|tracks?|something|anything|more|sounds?)\s+)(?:like|similar to)\s+"
            r"[\"'“]?(.+?)[\"'”]?\s+by\s+{}(?!\w)")
_ASIDE = r"(?:[\[(]|\s[-–—]\s)"


def _discovery(prompt: str) -> float:
    """How much of the mix should be new: "nothing I already know" is the opposite of "songs I know"."""
    for pattern, share in ((_NOT_NEW, .2), (_NEW_TO_ME, .8), (_OLD_TO_ME, .2), (_NEW, .8), (_FAMILIAR, .2)):
        if pattern.search(prompt):
            return share
    return .5


def _version(words: str, anywhere: str = "") -> re.Pattern:
    """Titles with one of these words in brackets or after a dash. "Live Forever" is only a title."""
    marked = rf"{_ASIDE}[^\])]*\b(?:{words})\b"
    return re.compile(rf"{marked}|\b(?:{anywhere})\b" if anywhere else marked, re.I)


_LIVE = "live|en (?:vivo|directo|public)|ao vivo|dal vivo|unplugged|concert|sessions?"
_REMIX = "remix(?:ed)?|rework|bootleg|mash-?up"
_DUET = rf"\b(?:feat(?:uring)?|ft)\b|{_ASIDE}\s*(?:(?:a )?dueto? )?(?:with|con)\b"
_GUESTS = re.compile(rf"(?:{_DUET}|{_ASIDE}\s*prod(?:uced)?\b)[\s.:&]*(?:by\s)?([^\])\[(]+)", re.I)
_BACKING = re.compile(r"\b(?:orchest\w+|orquest\w+|philharmoni\w+|symphony|ensemble|band|big band|choir|chorus|coro|strings|singers|players|"
                      r"trio|quartet|quintet|jordanaires|tennessee (?:two|three)|soundtrack|cast|sound)\b", re.I)
TAKES = {"live": _version(_LIVE, "live (?:at|from)"), "remix": _version(_REMIX, "remix(?:ed)?"),
         "cover": _version("cover"), "acoustic": _version("acoustic"), "duet": re.compile(_DUET, re.I),
         "collab": re.compile(_DUET, re.I)}
_STILL = ("ambient", "classical", "modern classical", "new age", "piano")
OTHER_TAKE = _version(f"{_LIVE}|{_REMIX}|cover|tribute|demo|medley|karaoke|instrumental|slowed|reverb|"
                      "acapella|a cappella|8d|8[ -]?bit|commentary|interlude|skit",
                      "live (?:at|from)|remix(?:ed)?|sped up|nightcore")
_JOINT = re.compile(r"\s*(?:,(?!\s*jr\b)|[&+/;]|\b(?:and|x|y|e|with|feat(?:uring)?|ft|vs)\b\.?)\s*", re.I)
_LEADER = re.compile(r"(.+?)\s+(?:&|and|\+)\s+(?:the|his|her)\b", re.I)


@dataclass
class Guest:
    """An artist the atlas doesn't have, placed by the artists listeners play with them."""

    name: str
    near: dict[int, float]
    like: bool = False


@dataclass
class Request:
    """An intent resolved against the atlas: artists and songs by their rows.

    Songs by `artists` are played ("X for a run"), and `like` and `songs` are what others should be similar
    to. `missing` has the songs to compare to that the atlas lacks, and `banned` normalized names.
    """

    facets: Facets
    artists: list[int] = field(default_factory=list)
    like: list[int] = field(default_factory=list)
    songs: list[int] = field(default_factory=list)
    missing: list[Track] = field(default_factory=list)
    guests: list[Guest] = field(default_factory=list)
    banned: set[str] = field(default_factory=set)

    @property
    def has_direction(self) -> bool:
        placed = any(g.near for g in self.guests)
        return bool(self.artists or self.like or self.songs or placed or self.facets)

    @property
    def essentials(self) -> bool:
        """Just artists' names ask for the songs they are known for."""
        return bool(self.artists) and not (self.facets or self.like or self.songs or self.missing)

    @property
    def halves(self) -> bool:
        return self.facets.beside > 0 and bool(self.artists or any(not g.like for g in self.guests))

    def sides(self) -> tuple[Request, Request]:
        """"Some Drake and 90s r&b" as two requests: his songs, whatever they sound like, and the rest by others."""
        f = replace(self.facets, beside=0.0)
        free = replace(f, asks=[], genres=[], sets=[], like_sets=[], era=None, languages=[], vocals=None,
                       acoustic=False, take=None, tempo=None, titled=[])
        return (replace(self, facets=free, like=[], guests=[g for g in self.guests if not g.like]),
                replace(self, facets=f, artists=[], guests=[g for g in self.guests if g.like]))

    @property
    def clean(self) -> bool:
        """No explicit songs, asked for or expected in a setting like a wedding."""
        return self.facets.clean or any(vocab.CUES[c].clean for c in self.facets.cues if c in vocab.CUES)

    @property
    def seasonal(self) -> bool:
        return "holiday" in {*self.facets.cues, *self.facets.genres}

    @property
    def atlas_only(self) -> bool:
        """Only the atlas knows when a song came out, who produced it and what's played on it.

        A style has years of its own, so the artists who define one can still be looked up.
        """
        f = self.facets
        return bool(f.era or f.asks and all(ask.era for ask in f.asks)
                    or any(songsets.kind(s) in _REQUIRED for s in f.sets))


@dataclass
class Profile:
    """What a song or an artist's best-known work sounds like, for finding similar music.

    `labels` says how much of each genre it's made of, up to 1, and `genres` how close each genre is to those.
    """

    labels: np.ndarray
    genres: np.ndarray
    feel: np.ndarray
    sound: np.ndarray
    year: float


class Matcher:
    def __init__(self, atlas: Atlas, expert: Iterable[str] = ()):
        """`expert` is the table of picks, picks.tsv."""
        self.atlas = atlas
        self.names = Names(atlas)
        similarity = np.zeros((_NONE, _NONE + 1), dtype=np.float32)
        similarity[:, :_NONE] = np.asarray(vocab.SIMILARITY, dtype=np.float32)
        self.similarity = similarity
        self.artist_keys = [norm(a.name) for a in atlas.artists]
        self.titles = self.names.keys
        self.words: dict[str, list[int]] = defaultdict(list)
        self.subjects: dict[str, list[int]] = defaultdict(list)
        for i in range(len(atlas)):
            subjects = {x for label in atlas.about[i] for x in (label, *label.split())}
            for w in subjects:
                self.subjects[w].append(i)
            for w in subjects.union(self.titles[i]):
                self.words[w].append(i)
        family = {g for g in vocab.GENRES if g == "classical" or "classical" in vocab.ancestors(g)}
        fame = np.minimum(1.0, np.log10(np.maximum(atlas.fans, 10)) / 7)
        self._popular = np.where(atlas.holiday, atlas.pop, _SONG_SHARE * atlas.pop + (1 - _SONG_SHARE) * fame)
        self.classical = (np.isin(atlas.genres, [vocab.genre_index(g) for g in family])
                          & (atlas.strength >= 0.45)).any(axis=1)
        self.picks = picks.Picks(expert, {int(x): i for i, x in enumerate(atlas.ids)})
        self._links = self._related()
        self._neighbors: dict[int, np.ndarray] = {}
        self._topics: dict[str, np.ndarray] = {}
        self._listed: dict[str, np.ndarray] = {}
        self._kinds: dict[str, np.ndarray] = {}
        self._billing = {x: self._billed(x) for x in {a.name for a in atlas.artists}.union(*atlas.credits)}
        self._performed: dict[str, list[int]] = defaultdict(list)
        for i in range(len(atlas)):
            for name in self.performers(i):
                self._performed[name].append(i)

    def read(self, prompt: str, find_artist: Callable[[str, bool], str | None] | None = None) -> Intent:
        """Understand a request and any changes made to it since ("sad songs → less slow")."""
        first, changes = followup.split(_LONG.sub(lambda m: m[1] or m[3] or ("\n" if "\n" in m[0] else " "), prompt))
        i = self._read(first, find_artist)
        for text in changes:
            asked = [j for name in (*i.seed_artists, *i.facets.covers) if (j := self.artist(name)) is not None]
            if (way := followup.aged(text)) and not {*i.seed_artists} - {*i.facets.like}:
                text = self._other_years(i, way) or text
            i = followup.change(i, text, lambda said, asked=asked: self._read(said, find_artist, asked))
        i.raw_prompt = prompt
        return i

    def _other_years(self, i: Intent, way: int) -> str | None:
        """"Older songs" and "newer songs" in years, going by the songs that the request gets now."""
        r = self.request(i)
        parts, allowed, _ = self.score(r)
        top = np.argsort(-np.where(allowed, sum(parts.values()), -np.inf), kind="stable")[:_USUAL]
        years = self.atlas.years[top[allowed[top]]]
        if (years > 0).sum() < 3:
            return None
        usual, now = int(np.median(years[years > 0])), ever()[1] - 1
        return f"songs from before {usual - _YEARS}" if way < 0 else f"songs from after {min(usual + _YEARS, now - 3)}"

    def _read(self, prompt: str, find_artist: Callable[[str, bool], str | None] | None, asked: Sequence[int] = ()) -> Intent:
        """`find_artist` is asked about at most four names the atlas doesn't have, and told which of them may well
        be other words. `asked` are artists named before."""
        words, text = songsets.titled(plainly(prompt, self.names))
        listed, aside = songsets.scan(text, self.names)
        named = self.names.scan(text, asked)
        listed = [s for s in listed if not songsets.outweighed(text, s, named, self.names)]
        taken = [(s.start, s.end) for s in listed] + aside
        found = [a for a in albums.scan(text, named, self.names)
                 if all(y <= a.start or a.end <= x or y - x < a.end - a.start for x, y in taken)]
        listed = [s for s in listed if not any(a.start < s.end and s.start < a.end for a in found)] + found
        taken += [(a.start, a.end) for a in found]
        named = [m for m in named if not any(start < m.end and m.start < end for start, end in taken)]
        mentions = sorted([*named, *listed], key=lambda m: m.start)
        if find_artist:
            for guess in guesses(text, mentions, self.words, explained)[:4]:
                free = all(guess.end <= m.start or m.end <= guess.start for m in mentions)
                if free and (name := find_artist(guess.name, guess.weak)):
                    mentions.append(Mention(guess.start, guess.end, name, like=guess.like))
            mentions = share_likes(text, sorted(mentions, key=lambda m: m.start))
        if len(mentions) > 1 and _BABY.search(text):
            mentions = [m if m.title or m.collection else replace(m, like=True) for m in mentions]
            text = _BABY.sub(lambda m: " " * len(m[0]), text)
        text, mentions = directions(text, whole(text, mentions))
        f, skipped, spared = read(text, mentions)
        f.titled = words
        i, own = Intent(raw_prompt=prompt, facets=f), None
        known = {self.atlas.artists[j].name for j in asked}
        if len(asked) == 1 and not mentions and (part := own_part(text)):
            f.era = self._years_of(asked[0], part)
        for k, m in enumerate(mentions):
            if m.collection or k in spared:
                continue
            if m.covered and self._covers_others(m.artist):
                f.take = f.take or "cover"
            elif m.covered:
                if k in skipped:
                    f.avoid_takes.append("cover")
                else:
                    f.take = "cover"
                    f.covers.append(m.name)
                continue
            years = self._years_of(m.artist, m.part) if m.part and not m.like else None
            if k in skipped or not m.title and not m.like and listed_after_refusal(text, m.start):
                if years and (m.name in i.seed_artists or m.name in known):
                    f.avoid_eras.append(years)
                elif m.title:
                    f.avoid_songs.append((clean_title(m.title), m.name if m.credited else ""))
                else:
                    i.exclude_artists.append(m.name)
                continue
            if years and (not f.era or own):
                f.era = own = (min(years[0], own[0]), max(years[1], own[1])) if own else years
            i.seed_artists.append(m.name)
            f.company = max(f.company, m.company)
            if m.like and not m.title:
                f.like.append(m.name)
            if m.title:
                song = Track(m.title, m.name) if m.song is None else self.atlas.track(m.song)
                i.reference_tracks.append(song)
                if _STARTS.search(text[:m.start]):
                    f.opening = f.opening or song.key
        if f.era and f.like and _DECADE_STYLE.search(text) and not any(self._heard_in(name, f.era) for name in f.like):
            f.era = None
            for ask in f.asks:
                ask.genres, ask.also, ask.style = ask.genres[:1], [g for g in flavor(text)[:1] if g != ask.genres[0]], ""
        self._in_its_setting(text, f, i)
        i.seed_artists = list(dict.fromkeys(i.seed_artists))
        i.exclude_artists = [a for a in dict.fromkeys(i.exclude_artists) if a not in i.seed_artists or a in f.like
                             or a in {t.artist for t in i.reference_tracks}]
        i.moods = [c for c, w in sorted(f.cues.items(), key=lambda x: -x[1]) if w >= 0.5]
        self._at_home(f, i.seed_artists)
        i.genres = list(dict.fromkeys(ask.style or ask.genres[0] for ask in f.asks))
        i.energy = followup.level(f.energy)
        if count := songs_asked(mask(text, mentions)):
            i.length = count
        elif f.minutes:
            i.length = max(5, min(round(f.minutes / 3.6), 100))
        i.discovery = _discovery(prompt)
        return i

    def _in_its_setting(self, text: str, f: Facets, i: Intent) -> None:
        """Names that only mean an artist next to their own genre: "kano grime anthems, no dizzee"."""
        genres = [*f.genres, *(g for name in i.seed_artists if (j := self.artist(name)) is not None for g in self.atlas.artists[j].genres[:2])]
        for j in refused(text, genres, self.names, self._named_with):
            name = self.atlas.artists[j].name
            if name not in i.seed_artists and name not in i.exclude_artists:
                i.exclude_artists.append(name)
        left = {tokens(a)[-1:] for a in i.exclude_artists}
        for word in list(f.words):
            j = self.artist(word)
            if j is None and word.endswith("s"):
                j = self.artist(word[:-1])
            if j is None or (word,) in left or not at_home(j, f.genres, self.names) or self.atlas.artists[j].fans < 20_000:
                continue
            f.words.remove(word)
            if self.atlas.artists[j].name not in i.exclude_artists:
                i.seed_artists.append(self.atlas.artists[j].name)
        if no_hits(text):
            f.popularity = -1

    def _named_with(self, word: str) -> list[int]:
        if not hasattr(self, "_name_words"):
            table: dict[str, list[int]] = defaultdict(list)
            for j, a in enumerate(self.atlas.artists):
                parts = tokens(a.name)
                if 1 < len(parts) <= 3:
                    for part in {parts[0], parts[-1]}:
                        table[part].append(j)
            self._name_words = table
        return self._name_words.get(word, [])

    def _at_home(self, f: Facets, names: Sequence[str]) -> None:
        """Pop like a K-pop act is K-pop."""
        acts = [self.atlas.artists[j] for name in names if (j := self.artist(name)) is not None]
        if not acts or len(acts) < len(names) or not f.asks:
            return
        for home, language in _HOME.items():
            if all(a.language == language and any(home in {g, *vocab.ancestors(g)} for g in a.genres) for a in acts):
                break
        else:
            return
        for ask in f.asks:
            if ask.style not in _GROUPS and ask.genres[0] not in _ANY_POP:
                kin = {ask.genres[0], *vocab.ancestors(ask.genres[0])}
                if home not in kin:
                    local = next((there for here, there in _LOCAL[home].items() if here in kin), home)
                    ask.genres, ask.also, ask.style = [local], list(dict.fromkeys([ask.genres[0], *ask.also])), ""
                continue
            group = f"{home} {_GROUPS.get(ask.style, '')}"
            also = [g for g in ask.genres[:1] if g != "pop" and ask.style not in _GROUPS]
            ask.style = group if group in schools() else home
            ask.genres = list(schools()[ask.style].labels)
            ask.also = list(dict.fromkeys([*also, *ask.also]))
        f.genres = list(dict.fromkeys(g for ask in f.asks for g in ask.genres))

    def _years_of(self, artist: int | None, part: str) -> Span | None:
        """The first or last third of an artist's years, if they span enough of them. The latest are of two years, if there are any."""
        songs = [] if artist is None else self.atlas.artist_songs(artist)
        years = self.atlas.years[songs][~self.atlas.alternate[songs]] if len(songs) else np.zeros(0)
        if len(years) < 5:
            return None
        first, last = np.percentile(years, (5, 95))
        if last - first < 4:
            return None
        third, now = 0.3 * (last - first), ever()[1]
        if part == "latest" and (years >= now - 3).sum() > 2:
            return now - 3, now
        return (int(min(years)), int(first + third)) if part == "early" else (int(last - third), now)

    def _heard_in(self, name: str, era: Span) -> bool:
        artist = self.artist(name)
        years = [] if artist is None else self.atlas.years[self.atlas.artist_songs(artist)]
        return any(era[0] <= year <= era[1] for year in years)

    def _covers_others(self, artist: int | None) -> bool:
        """Whether an artist mostly sings songs of others."""
        songs = [] if artist is None else self.atlas.artist_songs(artist)
        return len(songs) > 0 and self._takes("cover")[songs].mean() > 0.5

    def request(self, i: Intent, catalog=None) -> Request:
        """Place an intent's names in the atlas, unknown artists by whom the catalog relates them to."""
        r = Request(i.facets, banned={norm(a) for a in (*i.exclude_artists, *i.facets.covers)})
        like = {norm(a) for a in i.facets.like}
        owners = set()
        for t in i.reference_tracks:
            owners.add(norm(t.artist))
            song, artist = self.atlas.find(t), self.names.find(t.artist)
            if song is None and artist is not None:
                song = self.names.song(t.name, artist)
            if song is not None:
                r.songs.append(song)
                owners.update(norm(self.atlas.artists[k].name) for k in self._act(int(self.atlas.owner[song])))
            else:
                r.missing.append(t)
        for name in i.seed_artists:
            said = re.search(_SONG_BY.format(re.escape(name)), i.raw_prompt)
            if said and self.artist(name) is None:
                r.missing.append(Track(said[1], name))
        like.update(norm(t.artist) for t in r.missing)
        names = {norm(name): name for name in [*(t.artist for t in r.missing), *i.seed_artists]}
        for key, name in names.items():
            if (j := self.artist(name)) is None:
                if key not in r.banned:
                    r.guests.append(Guest(name, self._place(name, catalog), key in like))
            elif key in like:
                r.like.append(j)
            elif key not in owners:
                r.artists.append(j)
        bands, fans = self.atlas.bands, [a.fans for a in self.atlas.artists]
        r.artists = list(dict.fromkeys(k for j in r.artists for k in (j, *bands.get(j, ()))))
        r.like = [max((j, *bands.get(j, ())), key=fans.__getitem__) for j in r.like]
        r.like = [j for j in dict.fromkeys(r.like) if j not in r.artists]
        return r

    def _act(self, j: int) -> tuple[int, ...]:
        leader = self.atlas.leader.get(j, j)
        return leader, *self.atlas.bands.get(leader, ())

    def artist(self, name: str) -> int | None:
        """An artist the atlas has songs by."""
        j = self.names.find(name)
        return j if j is not None and len(self.atlas.artist_songs(j)) else None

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
                if (j := self.artist(other)) is not None:
                    near[j] = max(near.get(j, 0), 0.95 - 0.02 * rank)
        except (httpx.HTTPError, OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            pass
        return near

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

    def profile(self, songs: np.ndarray, step: tuple[float, float, float] | None = None) -> Profile:
        """The average of some songs. `step` is how far "like X but slower" moves away from them."""
        a = self.atlas
        made = np.zeros(_NONE + 1, dtype=np.float32)
        np.add.at(made, a.genres[songs], a.strength[songs])
        near = made[:_NONE] @ self.similarity
        feel, sound = a.feel[songs].mean(axis=0), a.sound[songs].mean(axis=0)
        if step:
            moved = np.array([_STEPS.get(name, (0, 0, 0)) for name in vocab.FEELINGS]) @ np.array(step)
            feel, sound = np.clip(feel + moved, 0, 9), np.clip(sound + np.array(step), 1, 9)
        made[_NONE] = 0
        return Profile(made / max(float(made.max()), 1e-6), near / max(float(near.max()), 1e-6), feel, sound,
                       float(a.years[songs].mean()))

    def similar(self, p: Profile, songs: np.ndarray | slice = slice(None)) -> np.ndarray:
        """How alike each song, or each of some songs, is to a profile, up to 1.

        The weights are fitted on which songs experts chose to play next to 3,900 others, out of about 50
        for each. How a song feels and its decade say the most. See docs/atlas.md.
        """
        a = self.atlas
        genres, strength = a.genres[songs], a.strength[songs]
        feel = np.abs(a.feel[songs] - p.feel).mean(axis=1)
        same = np.minimum(strength, p.labels[genres]).max(axis=1)
        genre = (p.genres[genres] * strength).sum(axis=1) / np.maximum(strength.sum(axis=1), 1e-6)
        sound = np.abs(a.sound[songs] - p.sound) @ np.array([0.032, 0.016, 0.032], dtype=np.float32)
        decades = np.minimum(np.abs(a.years[songs] - p.year), 40) / 10
        return 0.48 + 0.2 * same + 0.32 * genre - 0.18 * feel - 0.145 * decades - sound

    def _beside_artists(self, r: Request, taste: Callable[[str], float] | None, size: int,
                        ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """`score` for "some Drake and 90s r&b". His songs are the first group."""
        own, others = r.sides()
        f, by = r.facets, np.isin(self.atlas.owner, r.artists)
        parts, allowed, _ = self.score(own, taste, size)
        if not (f.asks or f.sets or f.era or f.languages):
            others.like = [*others.like, *r.artists]
        rest, fits, group = self.score(others, taste, size)
        if (both := by & allowed & fits).sum() >= size:
            allowed = both
        if r.artists and "reference" not in rest:
            rest["reference"] = _ALONGSIDE * parts["reference"]
        none = np.zeros(len(by), dtype=np.float32)
        parts = {k: np.where(by, parts.get(k, none), rest.get(k, none)) for k in {**parts, **rest}}
        return parts, np.where(by, allowed, fits), np.where(by, 0, 1 + group)

    def score(self, r: Request, taste: Callable[[str], float] | None = None, size: int = 25,
              ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Score parts, which songs can be in a mix of this size, and each song's group in a blend."""
        if r.halves:
            return self._beside_artists(r, taste, size)
        a, f, n = self.atlas, r.facets, len(self.atlas)
        parts: dict[str, np.ndarray] = {}
        allowed = np.ones(n, dtype=bool)
        groups: list[np.ndarray] = []

        limits = self.limits(r)
        if f.asks:
            own, listed = [self._ask(ask) for ask in f.asks], [self._vouched(f, ask) for ask in f.asks]
            fits = [np.maximum(x, y * np.where(x >= 0.7, 1.0, _HEARSAY)) for x, y in zip(own, listed, strict=True)]
            best = np.max([*own, *listed], axis=0)
            played = self._insisted(f)
            bar = 0.7 if any(songsets.kind(s) == "sound" for s in f.sets) else 0.4
            if played.any() and np.minimum(np.bincount(a.owner[limits & played & (best >= bar)]), 3).sum() < size:
                limits = self.limits(r, insist=False)
            top = np.max(fits, axis=0)
            parts["genre"] = 0.8 * top + 0.2 * np.mean(fits, axis=0) if len(fits) > 1 else top
            groups += fits if len(fits) > 1 else []
            for bar, enough in (0.7, max(20, 1.6 * size)), (0.55, max(20, 1.6 * size)), (0.4, 20):
                real = best >= bar
                if np.minimum(np.bincount(a.owner[limits & real]), 3).sum() >= enough:
                    break
            else:
                partly = [np.all([a.has_genre(g) for g in (ask.genres[0], *ask.also)], axis=0)
                          for ask in f.asks]
                real |= np.any(partly, axis=0) & (best >= 0.1)
            some = (x for x in (0.7, 0.55, 0.4) if x >= bar and np.minimum(
                np.bincount(a.owner[limits & played & (best >= x)]), 3).sum() >= size)
            real |= played & (best >= next(some, bar))
            if r.artists:
                mine = np.isin(a.owner, r.artists)
                bars = (x for x in (0.7, 0.55, 0.4) if (limits & mine & (best >= x)).sum() >= size)
                bar = next(bars, 0.25)
                few = (limits & mine & (best >= bar)).sum() < min(_THEIRS, (limits & mine).sum())
                real = np.ones(n, dtype=bool) if few else np.where(mine, best >= bar, real)
                parts["genre"] = parts["genre"] * np.where(mine | (not few), 1.0, 0.5)
            for j in r.like:
                bar = float(np.median(best[a.artist_songs(j)[:20]]))
                if bar >= _LOOSE:
                    real |= (self.neighbors(j)[a.owner] >= _CLOSE) & (best >= bar)
            allowed &= real
        allowed &= limits

        if f.energy or f.cues:
            parts["sound"] = self._sound(f) * (3.0 if f.arc else 1.0)
        if f.cues:
            parts["mood"] = self._mood(f)
        if f.avoid_cues:
            parts["unwanted"] = np.max([a.feel_fit(vocab.CUES[c].feel) for c in f.avoid_cues], axis=0)

        named = [*r.artists, *r.like]
        guests = [g for g in r.guests if g.near]

        def like(songs: np.ndarray) -> np.ndarray:
            p = self.profile(songs, f.shift)
            compared.append(p.sound)
            return self.similar(p)

        compared: list[np.ndarray] = []
        few = [s for s in f.sets if not f.asks and 0 < len(self.listed(s)) < size]
        works = [*f.like_sets, *few, *(s for s in f.sets if songsets.kind(s) in songsets.WORKS and s not in few)]
        works = [songs for s in works if len(songs := self.listed(s))]
        member = self._members(f.sets) if f.sets else np.zeros(n, dtype=np.float32)
        if f.like_sets:
            member = np.maximum(member, 0.2 * self._members(f.like_sets))
        if f.take == "duet":
            member = 0.5 * (member + self._duets()) if f.sets else self._duets()
        if f.sets or f.like_sets or f.take == "duet":
            parts["set"] = member
        if named or r.songs or guests or works:
            close = np.zeros(len(a.artists), dtype=np.float32)
            alike = []
            for songs in works:
                owners = list(dict.fromkeys(a.owner[songs[:12]].tolist()))
                near = 0.8 * np.max([self.neighbors(j) for j in owners], axis=0)
                close = np.maximum(close, near)
                alike.append((like(songs), near, owners))
            for g in guests:
                near = np.zeros(len(a.artists), dtype=np.float32)
                for j, x in g.near.items():
                    near = np.maximum(near, x * self.neighbors(j) if x > 0.85 else 0)
                    near[j] = max(near[j], x)
                close = np.maximum(close, near)
                songs = np.concatenate([a.artist_songs(j)[:8] for j in list(g.near)[:5]])
                alike.append((like(songs), near, list(g.near)))
            for j in named:
                near = self.neighbors(j)
                close = np.maximum(close, near)
                alike.append((like(a.artist_songs(j)[:20]), near, [j]))
            for i in r.songs:
                near = self.neighbors(int(a.owner[i]))
                close = np.maximum(close, 0.95 * near)
                alike.append((like(np.array([i])), near, [int(a.owner[i])]))
            close[named] = 1.3
            parts["artist"] = close[a.owner]
            parts["reference"] = np.max([songs for songs, _, _ in alike], axis=0)
            if r.artists:
                parts["reference"][np.isin(a.owner, r.artists)] = parts["reference"].max()
            if f.shift and not f.before:
                gap = (a.sound - np.mean(compared, axis=0)) / _GAPS
                parts["sound"] = 2.0 * np.exp(-(gap ** 2).sum(axis=1) / 5)
            if r.songs or r.like:
                parts["beside"] = self._beside(r)
            if not r.artists:
                need = 40 if f.cues or f.asks else 25
                close = next((x for x in (0.6, 0.45, 0.3, 0.2, 0.1) if len(
                    np.unique(a.owner[allowed & (parts["artist"] >= x)])) >= need), 0.0)
                listed = (member > 0) | (parts.get("beside", member) >= 0.3)
                allowed &= listed | (parts["artist"] >= close)
            if any(max(near[theirs].max(), other[whose].max()) < 0.3
                   for (_, near, whose), (_, other, theirs) in combinations(alike, 2)):
                groups += [songs * (0.5 + 0.5 * near[a.owner]) for songs, near, _ in alike]

        if f.topics or f.about or f.words:
            subjects = self._about(f)
            theme = np.max(subjects, axis=0)
            if f.about or max(f.topics.values(), default=0) >= 1:
                plenty = all((allowed & (s >= 0.7)).sum() >= 15 for s in subjects)
                groups += subjects if f.apart and plenty and len(subjects) > 1 else []
                enough = (x for x in (0.7, 0.5, 0.3) if (allowed & (theme >= x)).sum() >= 30)
                allowed &= theme >= next(enough, 0.0)
                share = 0.2 if f.apart else 0.5
                theme = 1.6 * ((1 - share) * theme + share * np.mean(subjects, axis=0))
                theme += _KNOWN_FOR * self._listed_for(f, subjects)
            parts["theme"] = theme
        parts["picked"] = self._picked(r, parts.get("genre"))
        if f.moments:
            each = [w * self.picks.worth([(picks.MOMENT, name, 1.0)]) for name, w in f.moments.items()]
            parts["moment"] = (np.max(each, axis=0) + np.sum(each, axis=0) / sum(f.moments.values())) / 2
        parts["popularity"] = self._popular * self._fame(r)
        if r.essentials:
            known = (a.pop + 0.1 * np.log1p(self.picks.times)).astype(np.float32)
            parts["popularity"] = np.where(np.isin(a.owner, r.artists), _ESSENTIAL * known, parts["popularity"])
        if f.popularity or f.before:
            self._step(f, parts, allowed)
        parts["version"] = a.alternate.astype(np.float32) * (f.take in (None, "duet", "collab"))
        if taste:
            parts["taste"] = np.array([taste(k) for k in self.artist_keys], dtype=np.float32)[a.owner]
        if not (f.languages or f.avoid_languages):
            parts["language"] = self._foreign(r, parts.get("genre"))
        parts = {k: WEIGHTS[k] * x for k, x in parts.items()}
        group = np.argmax(groups, axis=0) if groups else np.zeros(n, dtype=int)
        return parts, allowed, group

    def _step(self, f: Facets, parts: dict[str, np.ndarray], allowed: np.ndarray) -> None:
        """Aim a step away from what a request got before, for "dinner jazz → more upbeat", or at songs that
        are better or less known than what it gets otherwise. For hits that means the best known ones that
        fit, as long as they leave a choice.

        Experts' lists are for the request without that step, so a song on them counts as far as it goes along.
        """
        a, near = self.atlas, np.ones(len(self.atlas), dtype=np.float32)
        usual = dict(parts)
        if f.before:
            before = replace(f, cues=f.before.cues, energy=f.before.energy, shift=f.before.shift)
            usual |= {"sound": self._sound(before), "mood": self._mood(before) if before.cues else near}
        score = sum(WEIGHTS[k] * x for k, x in usual.items())
        best = np.argsort(-np.where(allowed, score, -np.inf), kind="stable")[:_FITTING]
        best = best[allowed[best]]
        top = best[:_USUAL]
        if f.before and len(top):
            step = np.subtract(f.shift, f.before.shift or (0, 0, 0))
            gap = (a.sound - np.clip(a.sound[top].mean(axis=0) + step, 1, 9)) / _GAPS
            gap *= np.where(gap * np.sign(step) > 0, 0.5, 1.0)
            near = np.exp(-(gap ** 2).sum(axis=1) / _WIDTH)
            parts["sound"] = _STEP * near
        if f.popularity and len(top):
            goal = float(self._popular[top].mean()) - _DEEP
            if f.popularity > 0:
                goal = max(goal + _DEEP + _HIT, float(np.sort(self._popular[best])[::-1][:_CHOICE][-1]))
            known = np.exp(-(np.maximum(0, f.popularity * (goal - self._popular)) / _KNOWN) ** 2)
            parts["popularity"] = (known + 0.4 * f.popularity * self._popular) * _STEP / WEIGHTS["popularity"]
            near = near * known
        for name in {"picked", "moment", "beside", "reference"} & parts.keys():
            parts[name] = parts[name] * near

    @staticmethod
    def _fame(r: Request) -> float:
        """How much being well known speaks for a song. Next to a song asked for, the hits of the
        neighborhood are the obvious picks that rarely have what makes it special."""
        if r.facets.popularity:
            return 0.0
        return -4.0 if r.songs or r.like and not r.artists else 1.0

    def popularity(self, r: Request) -> float:
        """What a song's own popularity adds to its score, from none to all of it."""
        return _SONG_SHARE * (WEIGHTS["popularity"] * self._fame(r) or 2 * _STEP * r.facets.popularity)

    def _ask(self, ask: Ask) -> np.ndarray:
        """Fit to one requested sound, in [0, 1].

        One dance single doesn't make a pop star a house act, so a song's own label counts
        for less when the rest of the artist's work is something else. A Christmas song is one anyway.
        """
        a = self.atlas
        labels = [ask.style] if ask.style in vocab.GENRES else ask.genres
        genre, work = a.genre_fit(labels), a.artist_fit(labels)[a.owner]
        fit = genre if _OCCASIONS.issuperset(labels) else (genre + work) / 2
        if ask.style:
            school = schools()[ask.style]
            member = np.zeros(len(a.artists), dtype=np.float32)
            for rank, name in enumerate(school.artists):
                if (j := self.names.find(name)) is not None:
                    member[j] = max(member[j], 1.0 - 0.25 * rank / len(school.artists))
            if ask.style in vocab.GENRES:
                fit = 0.85 * fit + 0.15 * member[a.owner] * (genre >= 0.45)
            else:
                each = [(a.genre_fit([g]) + a.artist_fit([g])[a.owner]) / 2 for g in (labels[0], *labels)]
                fit = np.maximum(0.6 * np.mean(each, axis=0), member[a.owner] * np.maximum(0.45, (1 + genre) / 2))
            if school.years and not ask.era:
                fit = np.where(self._era(school.years) > 0, fit, 0.6 * fit)
        if ask.also:
            fit = fit if ask.style and ask.style not in vocab.GENRES else genre
            own = np.any([a.has_genre(g) for g in labels], axis=0)
            fit = (0.3 * fit + 0.7 * np.sqrt(fit * a.genre_fit(ask.also))) * np.where(own, 1.0, 0.6)
        return fit * self._era(ask.era) if ask.era else fit

    def _vouched(self, f: Facets, ask: Ask) -> np.ndarray:
        """How sure experts' lists make it that a song is of the sound asked for, whatever its labels say.

        Only lists of just that style in a situation asked for count. Experts put Norah Jones on pop to fall
        asleep to, but not on pop for a party.
        """
        if ask.also:
            return np.zeros(len(self.atlas), dtype=np.float32)
        cues = [cue for cue, weight in f.cues.items() if weight >= 0.5]
        fitting = {x for cue in cues for x, fit in picks.SITUATIONS.get(cue, {}).items() if fit >= 0.5}
        styles = picks.near_styles(self.picks, replace(f, asks=[ask]))
        listed = self.picks.worth((style, x, 1.0) for style, near in styles.items() if near >= 1
                                  for x in (fitting if cues else ("essentials",)))
        return listed * self._era(ask.era) if ask.era else listed

    def _picked(self, r: Request, genre: np.ndarray | None = None) -> np.ndarray:
        """How well experts' lists for requests like this one speak for each song, in [0, 1]."""
        a, f = self.atlas, r.facets
        if r.artists or r.like or r.songs:
            styles = dict.fromkeys([*self.picks.styles, picks.ANY], 1.0) if f.cues else {}
        elif f.asks or f.cues or f.era or not (r.guests or f.sets or f.like_sets or f):
            styles = picks.near_styles(self.picks, f)
        else:
            styles = {}
        suited = self.picks.suited(f, styles)
        if genre is not None:
            suited = suited * (genre / max(float(genre.max()), 1e-6))
        if len(f.asks) == 1 and f.asks[0].also:
            suited = suited * a.genre_fit(f.asks[0].also)
        cues = {cue: weight for cue, weight in f.cues.items() if weight >= 0.5}
        for j in r.artists:
            songs = a.artist_songs(j)
            own = np.array([picks.suits(a.suits[i], cues) for i in songs])
            if own.any():
                suited[songs] = 1.5 * self._part_of_act(j) * np.maximum(own, 0.8 * suited[songs])
        return suited

    def _part_of_act(self, j: int) -> float:
        """How well known someone's own songs are next to those with their band, or the other way around."""
        a = self.atlas
        leader = a.leader.get(j, j)
        most = max(a.artists[k].fans for k in (leader, *a.bands.get(leader, ())))
        return math.sqrt(max(a.artists[j].fans, 1) / max(most, 1))

    def _beside(self, r: Request) -> np.ndarray:
        """How well experts' lists say each song goes next to the songs and artists to sound like."""
        a = self.atlas
        alike = [self.picks.beside(i, int(a.ids[i])) for i in r.songs]
        for j in r.like:
            votes = np.sum([self.picks.beside(i, int(a.ids[i])) for i in a.artist_songs(j).tolist()
                            if self.picks.listed(int(a.ids[i]))] or [np.zeros(len(a))], axis=0)
            own = self.picks.worth([(f"@{a.artists[j].id}", "", 1.0)])
            alike.append(np.maximum(own, votes / (2 + votes.max())))
        return np.max(alike, axis=0) * (0.3 if r.facets.shift else 1.0)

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

    def _mood(self, f: Facets) -> np.ndarray:
        """How well songs suit the moods and uses in a request: on average, and the one they suit least."""
        step = np.array(f.shift or (0, 0, 0), dtype=np.float32)
        suits = {}
        for cue in f.cues:
            wanted = vocab.CUES[cue].feel
            fit = np.zeros(len(self.atlas), dtype=np.float32)
            for name, weight in wanted.items():
                goal = min(9.0, 9.0 + float(np.dot(_STEPS.get(name, (0, 0, 0)), step)))
                fit += weight * (1 - np.abs(self.atlas.rated(name) - goal) / 9)
            suits[cue] = fit / sum(wanted.values())
        average = sum(w * suits[c] for c, w in f.cues.items()) / sum(f.cues.values())
        least = np.min([suits[c] for c, w in f.cues.items() if w >= 0.8] or [average], axis=0)
        return 0.6 * average + 0.4 * least

    def _sound(self, f: Facets) -> np.ndarray:
        a = self.atlas
        described = [(vocab.CUES[c], w) for c, w in f.cues.items() if c in vocab.DESCRIPTIVE]
        used = described or [(vocab.CUES[c], w) for c, w in f.cues.items()]
        total, weight = np.zeros(len(a), dtype=np.float32), 0.0
        if f.energy:
            total, weight = a.range_fit(0, f.energy), 1.0
        columns = (0, "energy", 0.0 if f.energy else 1.0), (1, "valence", 0.6), (2, "dance", 0.4)
        step = f.shift or (0.0, 0.0, 0.0)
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

    def _in_time(self, span: tuple[int, int]) -> np.ndarray:
        """Songs at this tempo. A fast song may be listed at half its speed, and a slow one or rap at twice."""
        a, (low, high) = self.atlas, span
        bpm, energy = a.tempo, a.sound[:, 0]
        slow = (energy <= 4) | (energy <= 7) & (a.genre_fit(["hip-hop"]) >= 0.45)
        return ((bpm >= max(low, 1)) & (bpm <= high)
                | (2 * bpm >= low) & (2 * bpm <= min(high, 200)) & (bpm >= 65) & (energy >= 6)
                | (bpm >= 2 * low) & (bpm <= 2 * high) & (bpm >= 120) & slow)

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

    def known_for(self, name: str) -> np.ndarray:
        """What each song is worth on the experts' list of songs about a topic."""
        return self.picks.worth([(picks.ABOUT, name, 1.0)])

    def _on(self, name: str, trust: float = 1.0) -> np.ndarray:
        """How well each song fits a topic: it's on the list of songs known for it, or its labels say so.

        `trust` is what the labels count for when there is such a list.
        """
        listed = self.known_for(name)
        labels = self.atlas.subject_fit(self.topic(name))
        return np.maximum(labels * trust, listed) if listed.any() else labels

    def _about(self, f: Facets) -> list[np.ndarray]:
        """How well what each song is about fits each subject in the request."""
        fits = [w * self._on(name, 0.85) for name, w in f.topics.items()]
        if f.about:
            said, words = self._theme(f.about, self.words), {*f.about}
            same = (k for k, t in enumerate(f.topics)
                    if any(words <= {*s.split()} for s in topics()[t].subjects))
            if (k := next(same, None)) is None:
                fits.append(said)
            else:
                fits[k] = np.maximum(fits[k], said)
        elif f.words and not fits:
            fits.append(0.35 * self._theme(f.words, self.subjects))
        return fits

    def _listed_for(self, f: Facets, subjects: list[np.ndarray]) -> np.ndarray:
        """How well experts' lists say each song is about what a request names, or about all of it together."""
        known = np.zeros(len(self.atlas), dtype=np.float32)
        for k, (name, weight) in enumerate(f.topics.items()):
            listed = weight * self.known_for(name)
            others = [x for j, x in enumerate(subjects) if j != k and (x >= 0.5).sum() >= 30]
            if others and not f.apart:
                listed = listed * (0.25 + 0.75 * np.min(others, axis=0))
            known = np.maximum(known, listed)
        return known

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

    def title(self, song: int | Track) -> tuple[str, ...]:
        return tokens(song.name) if isinstance(song, Track) else self.titles[song]

    def plain(self, song: int | Track) -> tuple[str, ...]:
        """Its title without what's in brackets."""
        return bare(song.name if isinstance(song, Track) else self.atlas.titles[song])

    def performers(self, song: int | Track) -> set[str]:
        """Everyone credited on a song, by normalized name. Guests may only be named in its title."""
        if isinstance(song, Track):
            title, billed = song.name, [song.artist]
        else:
            a = self.atlas
            title, billed = a.titles[song], [a.artists[a.owner[song]].name, *a.credits[song]]
        guests = {x for text in _GUESTS.findall(title) for x in _people(text)}
        guests |= {x.rpartition(" of ")[2] for x in guests}
        return {norm(x) for x in guests}.union(*(self._billing.get(x) or self._billed(x) for x in billed))

    def _billed(self, name: str) -> set[str]:
        """Who a credit stands for: both of Macklemore & Ryan Lewis, and Dion of Dion & The Belmonts.

        Any other everyday word is only part of the name. "Belle and Sebastian" doesn't include SebastiAn.
        """
        index, artists, leader = self.atlas.artist_index(), self.atlas.artists, _LEADER.match(name)
        return {norm(name)} | {key for x in _people(name) if (key := norm(x)) not in index
                               or "w" not in artists[index[key]].common or leader and x == leader[1]}

    def left_out(self, r: Request) -> tuple[set[str], list[tuple[str, ...]]]:
        """Every name of the artists a request leaves out, and the words that can only mean them in a title.

        "Drake Diss" is about Drake, but "Shape of My Heart" isn't about Heart. Who doesn't want to hear a
        singer doesn't want the songs with their group either.
        """
        index = self.atlas.artist_index()
        known = {name: self.atlas.artists[index[name]] for name in r.banned if name in index}
        names = r.banned.union(norm(x) for artist in known.values() for x in artist.aka)
        asked = {norm(self.atlas.artists[j].name) for j in (*r.artists, *r.like)}
        names |= {group for name in names for group in self.atlas.groups.get(name, ())} - asked
        spared = {norm(x) for x in r.facets.covers}
        plain = (x for x in r.banned - spared if len(x) > 3 and (not known[x].common if x in known else " " in x))
        return names, [*filter(None, map(tokens, plain))]

    def seasonal(self, title: str) -> bool:
        """Whether a title is about the holidays. The atlas knows that "Santa Monica" isn't."""
        if not vocab.SEASONAL.search(title):
            return False
        a, song = self.atlas, self.names.song(title)
        return song is None or bool(a.holiday[song]) or not vocab.SEASONAL.search(a.titles[song])

    def _takes(self, kind: str) -> np.ndarray:
        """Songs that are a duet, cover, live recording or remix, or "drums": all but still music and quiet acoustic songs."""
        if kind == "drums" and kind not in self._kinds:
            energy, _, dance = self.atlas.sound.T
            still = self._most([vocab.genre_index(g) for g in _STILL]) >= 0.6
            self._kinds[kind] = ~((dance <= 3) & (still & (energy <= 4) | self.atlas.acoustic & (energy <= 3)))
        if kind not in self._kinds:
            shown = np.array([bool(TAKES[kind].search(t)) for t in self.atlas.titles], dtype=bool)
            if kind in ("duet", "collab"):
                shown |= np.array([any(map(self._sings, c)) for c in self.atlas.credits], dtype=bool)
                shown |= (kind == "duet") & (self._duets() > 0)
            elif kind == "cover":
                shown |= self.atlas.alternate & ~self._takes("live") & ~self._takes("remix")
            self._kinds[kind] = shown
        return self._kinds[kind]

    def _duets(self) -> np.ndarray:
        """Songs known to be sung by two people. A second name on a song is often only a guest's."""
        return self._members([songsets.DUETS] if songsets.DUETS in songsets.by_name() else [])

    def _sings(self, guest: str) -> bool:
        """Whether a second name on a song is a singer's, and not a backing group's like The Jordanaires."""
        return not _BACKING.search(guest) and (not guest.startswith("The ") or self.names.find(guest) is not None)

    def limits(self, r: Request, insist: bool = True) -> np.ndarray:
        """Constraints a good playlist never breaks, with or without the collections it can insist on."""
        f, ok = r.facets, self.facts(r) & self.usual(r)
        if r.clean:
            ok &= ~self.atlas.explicit
        if not _SLOW.isdisjoint(f.avoid_cues):
            ok &= self.atlas.sound[:, 0] >= 5
        names, telling = self.left_out(r)
        for name in names:
            ok[self._performed.get(name, [])] = False
        for words in telling:
            ok[self._titled(words)] = False
        ok[r.songs] = False
        for song in [*r.songs, *r.missing]:
            if title := self.title(song):
                ok[[k for name in self.performers(song) for k in self._performed.get(name, ())
                    if self.titles[k][:len(title)] == title]] = False
        for name, _ in f.avoid_songs:
            ok[[k for k in self._versions(tokens(name)) if self.avoids(f, k)]] = False
        if f.take:
            ok &= self._covering(f.covers) if f.covers else self._takes(f.take)
        for take in f.avoid_takes:
            ok &= ~(self._unplugged() if take == "acoustic" else self._takes(take))
        for words in filter(None, map(tokens, f.titled)):
            has = np.zeros(len(ok), dtype=bool)
            has[self._titled(words)] = True
            ok &= has
        only = self._insisted(f)
        return ok & only if insist and (ok & only).sum() >= 40 else ok

    def within(self, r: Request) -> np.ndarray:
        """`limits`, or in a blend those of the side a song is on: "some Drake and 90s r&b" wants any song of his."""
        if not r.halves:
            return self.limits(r)
        return np.where(np.isin(self.atlas.owner, r.artists), *map(self.limits, r.sides()))

    def _insisted(self, f: Facets) -> np.ndarray:
        """Songs "produced by X", "with a sax solo" or sung by two, a requirement while enough songs meet it."""
        met = [self._members(needed) > 0] if (needed := [s for s in f.sets if songsets.kind(s) in _REQUIRED]) else []
        met += [self._duets() > 0] if f.take == "duet" else []
        return np.all(met, axis=0) if met else np.zeros(len(self.atlas), dtype=bool)

    def _most(self, labels: list[int]) -> np.ndarray:
        """How much each song is of the one it's most of among these genres."""
        return np.where(np.isin(self.atlas.genres, labels), self.atlas.strength, 0).max(axis=1)

    def avoids(self, f: Facets, song: int | Track) -> bool:
        """Whether a song is one the request leaves out, in any version. "Hello by Adele" leaves Lionel Richie's."""
        if not f.avoid_songs:
            return False
        name = song.name if isinstance(song, Track) else self.atlas.titles[song]
        same = [artist for title, artist in f.avoid_songs if tokens(title) in (tokens(name), bare(name))]
        covers = TAKES["cover"].search(name) or not isinstance(song, Track) and self._takes("cover")[song]
        return any(not artist or covers or norm(artist) in self.performers(song) for artist in same)

    def _versions(self, title: tuple[str, ...]) -> list[int]:
        """Every song with this title, whatever is added in brackets or after a dash."""
        songs = self.words.get(title[0], ()) if title else ()
        return [i for i in songs if self.titles[i] == title or bare(self.atlas.titles[i]) == title]

    def originals(self, artists: Iterable[str]) -> dict[tuple[str, ...], int]:
        """The titles of these artists' songs, and the year of each."""
        out: dict[tuple[str, ...], int] = {}
        for j in (j for name in artists if (j := self.artist(name)) is not None):
            for i in self.atlas.artist_songs(j):
                title = bare(self.atlas.titles[i])
                out[title] = min(out.get(title, 9999), int(self.atlas.years[i]))
        return out

    def _covering(self, artists: Iterable[str]) -> np.ndarray:
        """Covers of songs these artists had first. A title that several others gave to songs of their own says too little."""
        a, ok = self.atlas, np.zeros(len(self.atlas), dtype=bool)
        theirs = [j for name in artists if (j := self.artist(name)) is not None]
        for title, year in self.originals(artists).items():
            songs = np.array(self._versions(title), dtype=int)
            songs = songs[~np.isin(a.owner[songs], theirs)]
            covers = self._takes("cover")[songs]
            if (~covers).sum() < 5 and (covers | (a.years[songs] > year)).all():
                ok[songs[covers & (a.years[songs] > year)]] = True
        return ok

    def _titled(self, words: tuple[str, ...]) -> list[int]:
        """Songs with these words next to each other in the title."""
        return [i for i in self.words.get(words[0], ()) if contains(self.titles[i], words)]

    def facts(self, r: Request) -> np.ndarray:
        """The limits asked for that need what only the atlas knows about a song, like its language."""
        a, f = self.atlas, r.facets
        ok = np.ones(len(a), dtype=bool)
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
        if f.seconds:
            ok &= (a.seconds >= f.seconds[0]) & (a.seconds <= f.seconds[1])
        if f.tempo:
            ok &= self._in_time(f.tempo)
        for genre in f.avoid_genres:
            near, narrower = _refused(genre, f)
            carries = (np.isin(a.genres, near) & (a.strength >= 0.3)
                       | np.isin(a.genres, narrower) & (a.strength >= 0.45)).any(axis=1)
            if genre == "hip-hop":
                carries &= ~a.instrumental
            elif kinds := [vocab.genre_index(g) for g in f.genres if genre in vocab.ancestors(g)]:
                carries &= self._most(near + narrower) > self._most(kinds)
            ok &= ~carries
        for style in f.avoid_styles:
            known = [j for x in schools()[style].artists if (j := self.names.find(x)) is not None]
            ok &= ~(np.isin(a.owner, known) & (a.genre_fit(schools()[style].labels) >= 0.4))
        if f.avoid_about:
            ok &= self._theme(f.avoid_about, self.words) == 0
        for name in f.avoid_topics:
            ok &= self._on(name) < 0.45
        for name in f.avoid_cues:
            if name == "ballad":
                energy, dance = a.sound[:, 0], a.sound[:, 2]
                ok &= ~((energy <= 4.5) & (dance <= 5.5) | (energy <= 6) & (dance <= 4) | self._ballads())
            elif span := vocab.CUES[name].energy:
                if span[0] >= 6:
                    ok &= a.sound[:, 0] < span[0]
                elif span[1] <= 4.5:
                    ok &= a.sound[:, 0] > span[1] - 1
            if name != "ballad":
                ok &= a.feel_fit(vocab.CUES[name].feel) < 0.65
        if f.avoid_sets:
            ok &= self._members(f.avoid_sets) == 0
        return ok

    def _unplugged(self) -> np.ndarray:
        a = self.atlas
        return a.acoustic | (a.sound[:, 0] <= 4) & ~a.has_genre("electronic") | (a.feel_fit(vocab.CUES["soft"].feel) >= 0.55) & (a.sound[:, 0] <= 6)

    def _ballads(self) -> np.ndarray:
        a = self.atlas
        labels = [k for k, g in enumerate(vocab.GENRES) if "ballad" in g or g == "slow jams"]
        return (np.isin(a.genres, labels) & (a.strength >= 0.5)).any(axis=1)

    def usual(self, r: Request) -> np.ndarray:
        """All but the holiday and children's songs nobody asked for."""
        a, f = self.atlas, r.facets
        ok = self._members(s for s in f.sets if songsets.kind(s) != "sound") > 0
        family = f.clean or "family" in f.cues or {"children's", "disney", "holiday"} & set(f.genres)
        return ok | (r.seasonal | ~a.holiday) & (bool(family) | ~a.kids)


def contains(title: tuple[str, ...], words: tuple[str, ...]) -> bool:
    """Whether a title has these words next to each other."""
    return any(title[x:x + len(words)] == words for x in range(len(title) - len(words) + 1))


def _people(text: str) -> set[str]:
    """The names in "Tyler, The Creator & Kali Uchis", those with a comma or "&" of their own included."""
    cuts = [m.span() for m in _JOINT.finditer(text)]
    starts, stops = [0, *(stop for _, stop in cuts)], [*(start for start, _ in cuts), len(text)]
    return {name for k, at in enumerate(starts) for stop in stops[k:k + 4] if (name := text[at:stop].strip())}


def _refused(genre: str, f: Facets) -> tuple[list[int], list[int]]:
    """What leaving out a genre covers: labels that mean nearly the same, and its other kinds.

    Never what the request asks for. "Indie pop, not bedroom pop" still wants indie pop, close as they are.
    """
    close = vocab.SIMILARITY[vocab.genre_index(genre)]
    near = [k for k, x in enumerate(close) if x >= 0.75]
    kinds = [k for k, g in enumerate(vocab.GENRES) if _kind_of(g, genre) and k not in near]
    covered = {vocab.GENRES[k] for k in near + kinds}
    asked = covered.intersection(f.genres)
    near, kinds = ([k for k in ks if asked.isdisjoint({vocab.GENRES[k], *vocab.ancestors(vocab.GENRES[k])})]
                   for ks in (near, kinds))
    return near, [] if _HOME.get(genre) in f.languages else kinds


def _kind_of(g: str, genre: str) -> bool:
    """Whether one genre is a kind of another. "Latin trap" is filed under Latin music, but is rap too."""
    return genre in vocab.ancestors(g) or genre == "hip-hop" and bool(_RAP.search(g))


_lock = threading.Lock()
_loaded: list[Matcher | None] = []


def load_matcher() -> Matcher | None:
    """One matcher per process, shared by every account. It holds nothing about a listener.

    Garbage collection waits, or it would look through millions of new objects over and over.
    """
    with _lock:
        if not _loaded:
            gc.disable()
            try:
                atlas = load_atlas()
                _loaded.append(Matcher(atlas, picks.lines()) if atlas else None)
            finally:
                gc.enable()
        return _loaded[0]
