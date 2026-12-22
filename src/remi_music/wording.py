"""The words Remi knows: names for sounds, everyday situations and what songs are about.

They are plain lists in `resources/`: `styles.tsv` and `schools.tsv` (names for a sound), `phrases.tsv`
(situations and feelings) and `topics.tsv` (subjects). A listed word also stands for its other forms, so
"study" covers "studying", but an exact spelling wins: afrobeats and afrobeat are different styles.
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
GAP = "\x00"  # stands in for text that was already understood, so names can't match across it
SKIP = frozenset("a an the my our your his her their this that these those some".split())
# Words that say nothing about the music on their own.
STOP = frozenset("""
a an the and or of for to in on at by with from into it its is are was be i im me my mine we our you your
they them he she this that these those there here what when while where which who how so too very really
just only all any some more most much many something anything everything stuff kind type sort music song
songs track tracks playlist playlists mix vibe vibes sound sounds sounding feel feeling feels like similar
want need give play get got make making made put getting going go up down out over back until before after
then but also have has had can could will would anyone else around about through today lately year years day
days time times things thing good great best nice little bit kinda sorta please find show help know both
same half together between were ill ive energy style friendly appropriate killer sick iconic amazing awesome
cool beautiful perfect favorite favourite underrated classic classics hits early late sitting staying being
trying should lots without everyone someone somebody nobody everybody people again still even maybe actually
literally mixed mashup next new old long short whole full end start starting instead slowly bigger longer
shorter older newer women men girls guys ladies female male switch change bars cuts take keep other spare
greatest biggest top ultimate folks non id youre theyre thats lets dont didnt doesnt isnt arent wasnt cant
wont
""".split())


def split(text: str) -> list[str]:
    """Comparable words. Hyphens split words, and other punctuation is a word of its own."""
    text = unicodedata.normalize("NFC", text.lower()).translate({39: None, 8217: None})  # apostrophes
    text = re.sub(r"(?<=\w)[-/_](?=\w)", " ", text)
    return re.findall(r"[\w&+$]+|[^\w\s]", text)


def blank(m: re.Match) -> str:
    """Gaps in place of matched text, one for each word, so the words after it keep their positions."""
    return f" {' '.join(GAP for _ in split(m[0]))} "


@lru_cache(maxsize=20_000)
def roots(word: str) -> frozenset[str]:
    """The words this could be a form of: "studies" is study, "making" is make."""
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
            out |= {stem, stem + "e"}
            if stem[-1] == stem[-2]:
                out.add(stem[:-1])
            elif stem[-1] == "i":
                out.add(stem[:-1] + "y")
    return frozenset(out)


class Table(Generic[T]):
    """Listed names and what they mean, for finding them in running text."""

    def __init__(self, rows: Iterable[tuple[str, T]], exact: bool = False):
        self.exact = exact  # whether one-word names only count as spelled: "trapped" isn't trap music
        self.names = dict(rows)
        self._tree: dict = {}
        self._forms: dict[str, set[str]] = defaultdict(set)  # root -> the listed words it stands for
        for name, value in self.names.items():
            words = split(name)
            node = self._tree
            for word in [w for w in words if w not in SKIP] or words:
                for root in roots(word):
                    self._forms[root].add(word)
                node = node.setdefault(word, {})
            node[GAP] = value

    def at(self, words: Sequence[str], i: int) -> tuple[int, T] | None:
        """The longest name that starts at a word, as its number of words and its meaning."""
        best = None
        paths = [(self._tree, 0)]  # where in the tree, and how many words are spelled differently
        for n, word in enumerate(words[i:], 1):
            known = {w for root in roots(word) for w in self._forms.get(root, ())}
            reached = [(node[w], off + (w != word)) for node, off in paths for w in known if w in node]
            ends = [(off, node[GAP]) for node, off in reached if GAP in node
                    and (n > 1 or not off or not (self.exact or word in STOP))]
            if ends:
                best = n, min(ends, key=lambda end: end[0])[1]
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
                if later and later[0] >= hit[0]:  # "2000s pop punk" is pop punk, not 2000s pop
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
    return Table([*named, *((name, Style(s.labels, s.name)) for name, s in schools().items())], exact=True)


@dataclass(frozen=True)
class Phrase:
    cues: tuple[str, ...]
    energy: tuple[float, float] | None = None
    topics: tuple[str, ...] = ()


@lru_cache(maxsize=1)
def phrases() -> Table[Phrase]:
    plain = [*((c, c) for c in vocab.CUES), *vocab.CUE_ALIASES.items(), *MOOD_LEXICON.items()]
    table = {name: Phrase((cue,)) for name, tag in reversed(plain) if (cue := vocab.cue_label(tag))}
    for name, cues, energy, about in rows("phrases.tsv"):
        span = tuple(map(float, energy.split("-"))) if energy else None
        table[name] = Phrase(tuple(cues.split(",")), span, tuple(about.split(",")) if about else ())
    return Table(table.items())


@dataclass(frozen=True)
class Topic:
    name: str
    subjects: dict[str, float]  # what songs are about -> how well that fits
    broad: bool  # its names are sides of one theme ("war" of protest), not other words for it


@lru_cache(maxsize=1)
def topics() -> dict[str, Topic]:
    """Subjects by their first name."""
    out = {}
    for names, subjects, *broad in rows("topics.tsv"):
        pairs = (x.partition("=") for x in subjects.split(","))
        weights = {subject: float(weight or 1) for subject, _, weight in pairs}
        name = names.split("|")[0]
        out[name] = Topic(name, {**dict.fromkeys(names.split("|"), 1.0), **weights}, bool(broad))
    return out


@lru_cache(maxsize=1)
def topic_names() -> Table[str]:
    named = [(name, names.split("|")[0]) for names, *_ in rows("topics.tsv") for name in names.split("|")]
    return Table(reversed(named))


def explained(text: str) -> bool:
    """Whether a stretch of text is a sound, a scene or everyday words, so it needn't be a name."""
    for table in (styles(), phrases(), topic_names()):
        text = " ".join(w for w in table.find(text)[1] if w != GAP)
    return all(w in STOP or w in SKIP or not w.isalnum() for w in split(text))
