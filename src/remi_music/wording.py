"""The words Remi knows: names for sounds, everyday situations and what songs are about.

They are plain lists in `resources/`: `styles.tsv` and `schools.tsv` (names for a sound), `phrases.tsv`
and `moments.tsv` (feelings and situations) and `topics.tsv` (subjects). A listed word also stands for
its other forms, so "study" covers "studying", but an exact spelling wins: afrobeats and afrobeat are
different styles.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Generic, TypeVar

from . import vocab
from .intent import MOOD_LEXICON

T = TypeVar("T")
GAP = "\x00"
SKIP = frozenset("a an the my our your his her their this that these those some".split())
_LINKS = frozenset("of at in on to from with".split())
STOP = frozenset("""
a an the and or of for to in on at by with from into it its is are was be i im me my mine we our you your
they them he she this that these those there here what when while where which who how so too very really
just only all every each any some more most much many something anything everything stuff kind type sort
music song songs track tracks playlist playlists mix vibe vibes sound sounds sounding feel feeling feels
like similar want need give play get got make making made put getting going go up down out over back until
before after then but also have has had can could will would anyone else around about through today lately
year years day days time times things thing good great best nice little bit kinda sorta please find show
help know both same half together between were ill ive energy style friendly appropriate killer sick iconic
amazing awesome cool beautiful perfect favorite favourite underrated classic classics hits early late
sitting staying being trying should lots without everyone someone somebody nobody everybody people again
still even maybe actually literally mixed mashup next new old long short whole full end start starting
instead slowly bigger longer shorter older newer women men girls guys ladies female male switch change bars
cuts take keep other spare greatest biggest top ultimate folks non id youre theyre thats lets dont didnt
doesnt isnt arent wasnt cant autotune wont transition transitions
""".split())


_JOINT = re.compile(r"(?<=\w)[-/_](?=\w)|[&+](?=\d)|(?<=\d)[&+](?=\w)|(?<=\d0s)[&+]")
_WORD = re.compile(r"[\w&+$]+|[^\w\s]")


def split(text: str) -> list[str]:
    """Comparable words. Hyphens split words, and other punctuation is a word of its own."""
    if text.isalpha() and text.isascii():
        return [text.lower()]
    text = text.lower().replace("'", "").replace("’", "")
    if not text.isascii():
        text = unicodedata.normalize("NFC", text)
    return _WORD.findall(apart(text))


def apart(text: str) -> str:
    """The text with spaces between words that are joined."""
    return _JOINT.sub(" ", text)


def slashes(text: str) -> list[int]:
    """The words that come right after a slash, like the second one of "jazz/house"."""
    if "/" not in text:
        return []
    words = split(re.sub(r"(?<=\w)/(?=\w)", " \0 ", text))
    marks = [k for k, word in enumerate(words) if word == "\0"]
    return [k - before for before, k in enumerate(marks)]


def blank(m: re.Match) -> str:
    """Gaps in place of matched text, one for each word, so the words after it keep their positions."""
    return f" {' '.join(GAP for _ in split(m[0]))} "


def gapped(words: list[str], text: str) -> list[str]:
    """The words of a text in which some are now blank. A gap in the middle of one would move the others."""
    left = split(text)
    return left if len(left) == len(words) else words


def holds(text: str, parts: tuple[str, ...]) -> bool:
    """Whether one of these occurs in the text, even in a word: saves trying long patterns that need one."""
    return any(map(text.lower().__contains__, parts))


_THINGS = frozenset("""box boxes sky skies tire tires scar scars dust tube tubes tub tubs race races
spoon spoons row rows""".split())


_DOUBLES = re.compile(r"[^aeiou]*[aeiou][^aeiouwxy]")


@lru_cache(maxsize=20_000)
def roots(word: str) -> frozenset[str]:
    """The words this could be a form of: "studies" is study, "making" is make, but "staring" is no star."""
    out = {word}
    if len(word) > 3 and word[-1] == "s" and word[-2] != "s":
        out.add(word[:-1])
        if word.endswith("ies"):
            out.add(word[:-3] + "y")
        elif re.search(r"(?:[sxzo]|[cs]h)es$", word):
            out.add(word[:-2])
    for ending in ("ing", "ed"):
        stem = word.removesuffix(ending)
        if stem != word and len(stem) > 1 and re.search(r"[aeiouy]", stem):
            out |= {stem + "e"} if _DOUBLES.fullmatch(stem) else {stem, stem + "e"}
            if stem[-1] == stem[-2]:
                out.add(stem[:-1])
            elif stem[-1] == "i":
                out.add(stem[:-1] + "y")
    return frozenset(out)


class Table(Generic[T]):
    """Listed names and what they mean, for finding them in running text.

    With `exact`, one-word names only count as spelled: "trapped" isn't trap music. With `loose`,
    "first day at college" is also "first day of college".
    """

    def __init__(self, rows: Iterable[tuple[str, T]], exact: bool = False, loose: bool = False):
        self.exact, self.loose = exact, loose
        self.names = dict(rows)
        self._tree: dict = {}
        self._forms: dict[str, set[str]] = defaultdict(set)
        self._listed = lru_cache(maxsize=20_000)(self._like)
        for name, value in self.names.items():
            words = split(name)
            node = self._tree
            for word in [w for w in words if w not in SKIP] or words:
                for root in roots(word):
                    self._forms[root].add(word)
                node = node.setdefault(word, {})
            node[GAP] = value

    def _like(self, word: str) -> list[str]:
        """The listed words that a word is a form of."""
        known = {w for root in roots(word) for w in self._forms.get(root, ())}
        return sorted(w for w in known if word not in _THINGS or not w.endswith(("ing", "ed")))

    def at(self, words: Sequence[str], i: int) -> tuple[int, T] | None:
        """The longest name that starts at a word, as its number of words and its meaning."""
        best = None
        paths = [(self._tree, 0)]
        for n, word in enumerate(words[i:], 1):
            forms, known = roots(word), self._listed(word)
            reached = [(node[w], off + (w != word) + (w not in forms))
                       for node, off in paths for w in known if w in node]
            ends = [(off, node[GAP]) for node, off in reached if GAP in node
                    and (n > 1 or not off or not (self.exact or word in STOP))]
            if ends:
                best = n, min(ends, key=lambda end: end[0])[1]
            if self.loose and n > 1 and word in _LINKS:
                reached += [(node[w], off + 1) for node, off in paths for w in _LINKS - {word} if w in node]
            paths = reached + (paths if word in SKIP and n > 1 else [])
            if not paths:
                break
        return best

    def find(self, text: str) -> tuple[list[tuple[int, int, T]], list[str]]:
        """Every name in a text as (position, words, meaning), and the words with the names blanked out."""
        words = split(text)
        found, i = [], 0
        while i < len(words):
            hit = self.at(words, i)
            if hit and hit[0] > 1 and re.fullmatch(r"\d+s", words[i]):
                later = self.at(words, i + 1)
                if later and later[0] >= hit[0]:
                    hit = None
            longer = (self.at(words, j) for j in range(i + 1, i + hit[0])) if hit and self.exact else ()
            if hit and any(later and later[0] > hit[0] for later in longer):
                hit = None
            if hit:
                found.append((i, *hit))
                words[i:i + hit[0]] = [GAP] * hit[0]
            i += hit[0] if hit else 1
        return found, words

    def __contains__(self, name: str) -> bool:
        """Whether the whole text is one listed name."""
        words = split(name)
        hit = self.at(words, 0) if words else None
        return hit is not None and hit[0] == len(words)


def rows(name: str) -> Iterable[list[str]]:
    with (files("remi_music") / "resources" / name).open(encoding="utf-8") as lines:
        for line in lines:
            if not line.startswith("#") and line.strip():
                yield line.rstrip("\n").split("\t")


@dataclass(frozen=True)
class School:
    """A style that particular artists define, such as Memphis rap or riot grrrl."""

    name: str
    labels: tuple[str, ...]
    years: tuple[int, int] | None
    artists: tuple[str, ...]


@lru_cache(maxsize=1)
def schools() -> dict[str, School]:
    out = {}
    for names, labels, years, artists in rows("schools.tsv"):
        for name in names.split("|"):
            span = tuple(map(int, years.split("-"))) if years else None
            out[name] = School(names.split("|")[0], tuple(labels.split(",")), span, tuple(artists.split("|")))
    return out


@dataclass(frozen=True)
class Style:
    labels: tuple[str, ...]
    school: str = ""


@lru_cache(maxsize=1)
def styles() -> Table[Style]:
    named = [(name, Style(tuple(labels.split(",")))) for name, labels in rows("styles.tsv")]
    for name, s in schools().items():
        labels = (s.name,) if s.name in vocab.GENRES else s.labels
        named.append((name, Style(labels, s.name)))
    return Table(named, exact=True)


@dataclass(frozen=True)
class Phrase:
    """What a listed way to say a mood or a situation stands for. `moments` are names in moments.tsv."""

    cues: tuple[str, ...]
    energy: tuple[float, float] | None = None
    topics: tuple[str, ...] = ()
    moments: tuple[str, ...] = ()


_MOODS = (*((c, c) for c in vocab.CUES), *vocab.CUE_ALIASES.items(), *MOOD_LEXICON.items())


@lru_cache(maxsize=1)
def moods() -> frozenset[str]:
    """Words that say outright how the music should feel, such as "sad" and "upbeat"."""
    return frozenset(name for name, tag in _MOODS if vocab.cue_label(tag) in vocab.DESCRIPTIVE)


@lru_cache(maxsize=1)
def phrases() -> Table[Phrase]:
    """Moods and situations by the ways people say them."""
    def phrase(cues: str, energy: str, about: str, moments: str) -> Phrase:
        span = tuple(map(float, energy.split("-"))) if energy else None
        return Phrase(tuple(cues.split(",")), span, *(tuple(x.split("|")) if x else ()
                                                      for x in (about.replace(",", "|"), moments)))

    table = {name: Phrase((cue,)) for name, tag in reversed(_MOODS) if (cue := vocab.cue_label(tag))}
    for name, cues, energy, about, *moments in rows("phrases.tsv"):
        table[name] = phrase(cues, energy, about, "".join(moments))
    for name, said, cues, energy, about in rows("moments.tsv"):
        table |= dict.fromkeys(said.split("|"), phrase(cues, energy, about, name))
    return Table(table.items(), loose=True)


@lru_cache(maxsize=1)
def moments() -> dict[str, tuple[str, ...]]:
    """The moods of every situation in moments.tsv."""
    return {name: tuple(cues.split(",")) for name, _, cues, *_ in rows("moments.tsv")}


@dataclass(frozen=True)
class Topic:
    """A subject from topics.tsv, and how well songs with each label fit it.

    The names of a `broad` one are sides of one theme ("war" of protest), not other words for it.
    """

    name: str
    subjects: dict[str, float]
    broad: bool


@lru_cache(maxsize=1)
def topics() -> dict[str, Topic]:
    """Subjects by their first name."""
    out = {}
    for names, subjects, *broad in rows("topics.tsv"):
        pairs = (x.partition("=") for x in subjects.split(","))
        weights = {subject: float(weight or 1) for subject, _, weight in pairs}
        same = [name.lstrip(_ONLY_ABOUT) for name in names.split("|")]
        out[same[0]] = Topic(same[0], {**dict.fromkeys(same, 1.0), **weights}, bool(broad))
    return out


_ONLY_ABOUT = "+"


def _named_topics() -> list[tuple[str, str]]:
    return [(name, names.split("|")[0].lstrip(_ONLY_ABOUT)) for names, *_ in rows("topics.tsv")
            for name in names.split("|")][::-1]


@lru_cache(maxsize=1)
def topic_names() -> Table[str]:
    """Subjects by words that say one wherever they stand."""
    return Table((name, topic) for name, topic in _named_topics() if not name.startswith(_ONLY_ABOUT))


@lru_cache(maxsize=1)
def subject_names() -> Table[str]:
    """Subjects by every name for them. "Doors" is one, but only in "songs about doors"."""
    return Table((name.lstrip(_ONLY_ABOUT), topic) for name, topic in _named_topics())


def explained(text: str) -> bool:
    """Whether a stretch of text is a sound, a scene or everyday words, so it needn't be a name."""
    for table in (styles(), phrases(), topic_names()):
        text = " ".join(w for w in table.find(text)[1] if w != GAP)
    return all(w in STOP or w in SKIP or not w.isalnum() for w in split(text))
