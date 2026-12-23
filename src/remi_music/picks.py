"""What an expert would put on: the best songs of a style in a situation, and songs like a song or an artist.

`resources/picks.tsv` has one list per line: the songs that are just right, best first, then after a "|" the
ones that come close. Songs are ids from atlas.tsv, so a list only has songs the atlas knows. The picks
don't replace the match with a request. They count for songs that suit it in ways the ratings can't tell,
like a wedding standard. See docs/atlas.md.

`SITUATIONS` says which lists of a style suit each cue. `LETTERS` stand for the same situations in the last
columns of atlas.tsv, which tell what a song suits among its artist's songs. A capital is for their best
ones, and * and ! for the songs that show what the artist is about.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from functools import cached_property, lru_cache
from importlib.resources import files

import numpy as np

from . import vocab
from .models import Facets

ANY = "any"
ABOUT = "about"
MOMENT = "moment"
_RIGHT, _CLOSE = (1.0, 0.8), (0.5, 0.35)


def _weights(text: str) -> dict[str, dict[str, float]]:
    out = {}
    for line in text.strip().splitlines():
        cue, _, rest = line.partition(": ")
        parts = (part.strip().partition("=") for part in rest.split(","))
        out[cue] = {name: float(weight or 1) for name, _, weight in parts}
    return out


SITUATIONS = _weights("""
chill: chill and relaxed
mellow: chill and relaxed
soft: chill and relaxed=.7, falling asleep=.5
smooth: chill and relaxed=.7, dinner=.6
sad: sad
melancholy: sad=.9, rainy day=.6
heartbreak: heartbreak
moody: dark=.7, late night=.7
dark: dark
happy: happy and feel-good
uplifting: hopeful and uplifting, happy and feel-good=.6
hopeful: hopeful and uplifting
playful: happy and feel-good=.7
funny: happy and feel-good=.5
romantic: romantic
love: romantic
sensual: romantic=.7, late night=.5
dreamy: dreamy
atmospheric: dreamy=.8
nostalgic: nostalgic
bittersweet: nostalgic=.7, sad=.6
calm: chill and relaxed=.8, falling asleep=.7
energetic: workout=.8, hyped and confident=.8, dancing=.5
hype: hyped and confident
aggressive: angry
rebellious: angry=.7, hyped and confident=.6
intense: angry=.6, workout=.6
epic: hyped and confident=.5, hopeful and uplifting=.4
confident: hyped and confident
empowering: hyped and confident=.7, hopeful and uplifting=.7
ballad: romantic=.5, heartbreak=.5, sad=.4
lonely: sad=.7, heartbreak=.5, late night=.4
gritty: dark=.7, angry=.5
spiritual: hopeful and uplifting=.7
cozy: rainy day=.8, chill and relaxed=.6
late night: late night
night: late night=.9
morning: morning
sunday morning: morning
afternoon: chill and relaxed=.6, summer day=.5, morning=.5
sunset: chill and relaxed=.6, summer day=.6, driving=.4
summer: summer day
winter: rainy day=.7
autumn: rainy day=.7, nostalgic=.4
rainy: rainy day
workout: workout
lifting: workout, hyped and confident=.5
running: running
yoga: chill and relaxed=.6, falling asleep=.5
party: party
club: dancing, party=.6
pregame: party=.8, hyped and confident=.8
danceable: dancing
driving: driving
road trip: driving, singing along=.5
night drive: late night=.7, driving=.7
commute: driving=.7, morning=.5
travel: driving=.7
focus: studying
study: studying
work: studying=.7, chill and relaxed=.5
sleep: falling asleep
relax: chill and relaxed
dinner: dinner
cooking: dinner=.6, happy and feel-good=.6, cleaning the house=.5
cleaning: cleaning the house
brunch: morning=.7, dinner=.6
coffee: morning=.9, chill and relaxed=.5
cookout: summer day=.8, party=.6
pool: summer day=.9, party=.5
beach: summer day
rooftop: summer day=.6, late night=.5, dancing=.4
date night: romantic=.9, dinner=.5
wedding: wedding
first dance: romantic=.8, wedding=.6
breakup: heartbreak
moving on: hopeful and uplifting=.5, heartbreak=.5, hyped and confident=.4
singalong: singing along
campfire: singing along=.6, chill and relaxed=.6
gaming: hyped and confident=.6, workout=.5
stadium: singing along=.7, hyped and confident=.7
celebration: party=.7, happy and feel-good=.7, wedding=.5
girls night: singing along=.7, party=.7
family: happy and feel-good=.6, singing along=.5
church: hopeful and uplifting=.7
line dance: dancing=.9
tailgate: party=.8, singing along=.6
stargazing: dreamy=.9
bath: chill and relaxed=.8
shower: singing along=.7, happy and feel-good=.6
""")


LETTERS = dict(zip("abcdefghijklmnopqrstuvwxyz", (
    "chill and relaxed", "sad", "heartbreak", "romantic", "happy and feel-good", "hopeful and uplifting",
    "angry",
    "hyped and confident", "dark", "dreamy", "nostalgic", "party", "dancing", "workout", "running",
    "singing along", "driving", "late night", "morning", "rainy day", "summer day", "cleaning the house",
    "dinner", "wedding", "studying", "falling asleep"), strict=True))
_LETTER = {situation: letter for letter, situation in LETTERS.items()}


def suits(letters: str, cues: dict[str, float]) -> float:
    """How well a song suits a request among its artist's songs, up to 1."""
    def worth(letter: str) -> float:
        return 1.0 if letter.upper() in letters else 0.8 if letter in letters else 0.0

    if not cues:
        return 1.0 if "!" in letters else 0.8 if "*" in letters else 0.0
    fits = [weight * max((x * worth(_LETTER[s]) for s, x in SITUATIONS.get(cue, {}).items()), default=0.0)
            for cue, weight in cues.items()]
    return sum(fits) / sum(cues.values())


class Picks:
    """The lists, read when a request needs them."""

    def __init__(self, lines: Iterable[str], row: dict[int, int]):
        self._row, self._size = row, len(row)
        self._on: dict[int, list[tuple[int, float]]] | None = None
        self._said: dict[tuple[str, str], str] = {}
        self._lists: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for line in lines:
            if line[:1] not in "#\n":
                key, situation, songs = line.rstrip("\n").split("\t")
                self._said[key, situation] = songs
        styles = (key for key, situation in self._said if situation and key not in (ANY, ABOUT, MOMENT))
        self.styles = dict.fromkeys(styles)

    def _list(self, key: str, situation: str) -> tuple[np.ndarray, np.ndarray]:
        """A list's rows in the atlas, best first, and what each is worth."""
        found = self._lists.get((key, situation))
        if found is None:
            rows, worth = [], []
            said = self._said.get((key, situation), "").split("|")
            for part, (first, last) in zip(said, (_RIGHT, _CLOSE), strict=False):
                songs = [self._row[int(x)] for x in part.split(",") if x and int(x) in self._row]
                rows += songs
                worth += np.linspace(first, last, len(songs)).tolist()
            found = self._lists[key, situation] = np.array(rows, dtype=int), np.array(worth, dtype=np.float32)
        return found

    def songs(self, key: str, situation: str = "") -> np.ndarray:
        """Rows in the atlas, best first. Songs like a song are kept by its id, like an artist by "@id"."""
        return self._list(key, situation)[0]

    @cached_property
    def times(self) -> np.ndarray:
        """On how many lists each song is."""
        said = ",".join(self._said.values()).replace("|", ",").split(",")
        songs = np.array([x for x in said if x], dtype=np.int64)
        idents = np.fromiter(self._row, dtype=np.int64, count=self._size)
        order = np.argsort(idents)
        at = order[np.minimum(np.searchsorted(idents, songs, sorter=order), self._size - 1)]
        rows = np.fromiter(self._row.values(), dtype=np.int64, count=self._size)
        return np.bincount(rows[at[idents[at] == songs]], minlength=self._size)

    def listed(self, ident: int) -> bool:
        """Whether a song has a list of songs to play next to it."""
        return len(self.songs(str(ident))) > 0

    def worth(self, lists: Iterable[tuple[str, str, float]]) -> np.ndarray:
        """What each song is worth on the best for it of these (key, situation, weight) lists, up to 1."""
        out = np.zeros(self._size, dtype=np.float32)
        for key, situation, weight in lists:
            songs, worth = self._list(key, situation)
            out[songs] = np.maximum(out[songs], weight * worth)
        return out

    def beside(self, song: int, ident: int) -> np.ndarray:
        """How well each song goes next to one, up to 1. Its own list says more than other songs' lists."""
        if self._on is None:
            self._on = defaultdict(list)
            for key, situation in self._said:
                if not situation and key.isdigit() and int(key) in self._row:
                    for k, worth in zip(*self._list(key, ""), strict=True):
                        self._on[int(k)].append((int(key), float(worth)))
        hosts, shared = np.zeros((2, self._size), dtype=np.float32)
        found = self._on.get(song, [])
        for host, near in found:
            others, worth = self._list(str(host), "")
            hosts[self._row[host]] = near
            shared[others] += near * worth
        out = np.minimum(0.4, 0.2 * hosts + 1.2 * shared / (3 + len(found)))
        own, worth = self._list(str(ident), "")
        out[own] = np.maximum(out[own], worth)
        out[song] = 0
        return out

    def suited(self, f: Facets, styles: dict[str, float]) -> np.ndarray:
        """How well the lists of these styles, each with how close it is, answer a request's situations."""
        cues = {cue: weight for cue, weight in f.cues.items() if weight >= 0.5}
        if not cues:
            return self.worth((s, "essentials", near) for s, near in styles.items())
        out = np.zeros(self._size, dtype=np.float32)
        for cue, weight in cues.items():
            lists = [(s, x, near * suits) for s, near in styles.items()
                     for x, suits in SITUATIONS.get(cue, {}).items()]
            out += weight * self.worth([*lists, (ANY, cue, styles.get(ANY, 0.0))])
        return out / sum(cues.values())


def near_styles(picks: Picks, f: Facets) -> dict[str, float]:
    """The styles with lists that a request asks for, and close ones, with how close they are.

    A song from the list of a wider or a related style still has to be of the one asked for, so those count
    for little next to the style's own lists.
    """
    near: dict[str, float] = {}

    def add(style: str, close: float) -> None:
        if style in picks.styles:
            near[style] = max(near.get(style, 0.0), close)

    for ask in f.asks:
        add(ask.style, 1.0)
        labels = [ask.style] if ask.style in vocab.GENRES else ask.genres
        exact = 0.4 if ask.style and ask.style not in vocab.GENRES else 1.0
        dated = ask.style[:1].isdigit()
        wider = set.intersection(*({label, *vocab.ancestors(label)} for label in labels)) if labels else ()
        for decade in _decades(ask.era or f.era):
            for k, label in enumerate(labels):
                add(f"{decade} {label}", 1.0 if dated else exact if k == 0 else 0.4)
            for genre in wider:
                add(f"{decade} {genre}", 0.8 if dated else 0.4)
        for k, label in enumerate(labels):
            similar = vocab.SIMILARITY[vocab.genre_index(label)]
            for style in picks.styles:
                if style in vocab.GENRES:
                    wider = 0.5 * (style in vocab.ancestors(label))
                    close = max(wider, similar[vocab.genre_index(style)] - 0.3)
                    if style == label or close >= 0.4:
                        add(style, exact if style == label and k == 0 else min(0.4, close))
    for era in {ask.era for ask in f.asks} | {f.era}:
        for decade in _decades(era):
            add(decade, 0.4 if f.asks else 1.0)
    if not f.asks:
        near[ANY] = 0.8 if near else 1.0
    return near


def _decades(era: tuple[int, int] | None) -> list[str]:
    """The decades a span of years is in: "90s", "2000s". A year or two at an end don't count."""
    return [f"{first}s" if first >= 2000 else f"{first % 100}s" for first in range(1950, 2030, 10)
            if era and min(era[1], first + 9) - max(era[0], first) >= min(2, era[1] - era[0])]


@lru_cache(maxsize=1)
def lines() -> tuple[str, ...]:
    table = files("remi_music") / "resources" / "picks.tsv"
    return tuple(table.read_text(encoding="utf-8").splitlines()) if table.is_file() else ()
