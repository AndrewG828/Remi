"""How much each everyday phrase of a request counts, once all of them are known.

"Angry rock for a bad day" is angry, whatever a bad day needs otherwise. "Walking through an empty museum"
is about the museum. And "clean vocals", "a driving beat" and "guitar heavy" describe a sound, not something
to do.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence, Set
from dataclasses import dataclass
from functools import lru_cache

from . import vocab
from .wording import GAP, SKIP, STOP, Phrase, moods, phrases, roots, split

_SOUND = frozenset("""bass bassline basslines beat beats drum drums drumming percussion rhythm rhythms
groove grooves guitar guitars riff riffs tone tones vocal vocals singing voice voices sound sounds
production synth synths key keys keyboard keyboards strings horn horns brass melody melodies chord chords
hook hooks chorus choruses drop drops loop loops sample samples reverb autotune organ piano harmony
harmonies saxophone sax trumpet trombone flute clarinet harmonica violin fiddle cello banjo lyric
lyrics""".split())
_OF_A_SOUND = frozenset("clean driving walking strong dirty".split())  # before one: "a walking bass line"
_ALONE = frozenset("""trip trips travel traveling travelling traveler dinner date dates night nights drive
drives driving road walk walks hike hikes hiking evening weekend camping vacation flight living life journey
adventure morning time day lunch brunch movie cooking dance dancing party tonight again now
mission""".split())
_DOING = frozenset("""flying riding going rolling living traveling travelling dancing eating drinking
sitting driving home being stay staying""".split())
_CLUB = frozenset(("electronic", "house", "techno", "trance", "edm", "drum and bass", "dance pop"))
_FLOOR = frozenset("""club clubs rave raves party afterparty banger bangers dancefloor dj warehouse
peak""".split())
_HOURS = frozenset("1am 2am 3am 4am 5am".split())
_EARLY = frozenset("6am 7am 8am".split())
_IDLE = vocab.DESCRIPTIVE | {"sleep", "night", "late night"}  # moods and hours, next to which nothing goes on
# Say little about what is going on where something else does.
_VAGUE = frozenset("""walk walking empty getting ready stand standing sit sitting wait waiting go going
boring""".split())
_WHEN = frozenset("""night nights evening morning afternoon day weekend monday tuesday wednesday thursday
friday saturday sunday january february march april may june july august september october november december
am pm dark dusk dawn midnight after before late early spring summer autumn fall winter first warm cold hot
sunny sun rain raining rainy snow snowy snowing cloudy""".split()) | _HOURS
_OCCASION = frozenset("""birthday bday anniversary wedding graduation funeral prom date party shift
christmas""".split())
_BREAKS = frozenset(". , ; ! ? so because but".split())
_WISH = frozenset("""need needs want wants give play make find put please something anything song songs
music mix playlist tunes tracks hear suggest recommend soundtrack
ballads hits""".split()) | {GAP}  # sounds are gaps here
_ME = frozenset("i im ive we us me".split())
_TELLS = _ME | frozenset("was were he hes she shes they theyre theres my our his her".split())
_AND = frozenset(("and", "&", ",", "or", "+", "/", "then", "plus"))


@dataclass
class Scene:
    at: int  # position of the first word
    n: int  # and how many there are
    phrase: Phrase
    mood: float = 1.0  # how much its moods count
    moment: float = 1.0  # and what is going on
    dropped: tuple[str, ...] = ()  # moods of the phrase that the request says otherwise
    sets_energy: bool = True
    told: bool = False  # part of what is going on, next to a mood that is wished for


def scenes(words: Sequence[str], found: list[tuple[int, int, Phrase]], genres: Set[str],
           subject: Set[int]) -> list[Scene]:
    """The phrases that mean a mood or a situation here, with their weights."""
    club = bool(_CLUB & genres or _FLOOR.intersection(words))
    busy = any(p.cues[0] not in _IDLE and words[at] not in _HOURS | _EARLY for at, _, p in found)
    out = []
    for at, n, phrase in found:
        if n == 1 and _describes_a_sound(words, at) or at in subject and moods().isdisjoint(words[at:at + n]):
            continue  # "songs about driving" may be for anything
        if "metal" in genres and phrase.cues[0] in ("mellow", "calm") and words[at].startswith("slow"):
            continue  # slow metal is heavy, not gentle
        if n == 1 and words[at] in _HOURS and (club or busy and words[at] != "5am"):
            # nobody lies awake: "techno for 2am", "4am workout"
            phrase = phrases().names["late night"]
        elif n == 1 and words[at] == "warehouse" and _CLUB & genres:
            phrase = phrases().names["rave"]
        early = n == 1 and words[at] in _EARLY and busy  # "on a treadmill at 6am" isn't a slow start
        out.append(Scene(at, n, phrase, moment=at not in subject, sets_energy=not early))
    _tell(words, out, bool(genres))
    _yield_to_moods(words, out)
    _rank(words, [s for s in out if s.moment and s.phrase.moments], out)
    return out


def _tell(words: Sequence[str], found: list[Scene], sound: bool) -> None:
    """In "my neighbors were fighting, I need calm piano" only the calm is wished for."""
    wished, stories, at = set(), [], 0
    for i, word in enumerate([*words, "."]):
        if word not in _BREAKS:
            continue
        part = words[at:i]
        felt = [s for s in found if at <= s.at < i and s.phrase.cues[0] in vocab.DESCRIPTIVE]
        if _TELLS.isdisjoint(part) or not _WISH.isdisjoint(part):
            wished |= {s.phrase.cues[0] for s in felt}
        else:
            stories += [(s, not _ME.isdisjoint(part)) for s in felt]
        at = i + 1
    for s, mine in stories:
        # What I feel counts unless I ask for the opposite. What others feel only does if nothing
        # else is asked for, or if it's a loss: "my dog died, I want country".
        against = any(vocab.opposite(s.phrase.cues[0], x) for x in wished)
        if against if mine else wished or sound and s.n == 1:
            s.told, s.mood = True, 0.5 * s.mood


def _describes_a_sound(words: Sequence[str], at: int) -> bool:
    """Whether an everyday word is about a sound: "clean guitars", "piano heavy", "12 bar blues"."""
    word, before = words[at], words[at - 1] if at else ""
    after, then = [*words[at + 1:at + 3], "", ""][:2]
    if word in _OF_A_SOUND:
        return after in _SOUND or then in _SOUND and after not in SKIP and after not in STOP
    if word in ("run", "runs"):
        return before in _SOUND
    if word == "heavy":
        return before in _SOUND or before == GAP or after == "on"  # styles are gaps here: "synth heavy pop"
    if word in ("solo", "solos"):  # "George Michael solo songs", "solo artists of the 80s"
        alone = after in _ALONE or then in _ALONE and after not in _SOUND and after not in STOP
        return not alone and before not in _DOING
    return word == "bar" and before in ("8", "12", "16", "eight", "twelve", "sixteen")


def _yield_to_moods(words: Sequence[str], found: list[Scene]) -> None:
    """A mood said outright beats what a phrase implies: "sad EDM for getting over someone" isn't hopeful."""
    said = {s.phrase.cues[0] for s in found if s.n == 1 and not s.told and words[s.at] in moods()}
    if not said:
        return
    for s in found:
        lead = s.phrase.cues[0]
        if s.told:
            continue
        if s.n == 1 and lead in vocab.DESCRIPTIVE and (words[s.at] in moods() or not s.phrase.moments):
            continue  # another mood: "heavy and dreamy"
        s.dropped = tuple(c for c in s.phrase.cues if any(vocab.opposite(c, mood) for mood in said))
        s.sets_energy &= lead not in vocab.DESCRIPTIVE
        if lead in s.dropped:
            s.moment *= 0.5


def _rank(words: Sequence[str], going_on: list[Scene], found: list[Scene]) -> None:
    """The most telling situation leads. Others said on equal terms ("cooking and cleaning") count as much."""
    if not going_on:
        return
    score = {id(s): _telling(words, s) for s in going_on}
    first = max(going_on, key=lambda s: score[id(s)])
    for s in found:
        vague = _VAGUE.issuperset(_content(words, s))
        if vague and s is not first and s.phrase.cues[0] != first.phrase.cues[0]:
            s.mood = 0.4
    for s in going_on:
        one, other = sorted((s, first), key=lambda x: x.at)
        between = words[one.at + one.n:other.at]
        joined = between and _AND.issuperset(between)
        if s is not first and not (joined and score[id(s)] > 0.5 * score[id(first)]):
            s.moment *= 0.3 if score[id(s)] < 0.4 * score[id(first)] else 0.5


def _telling(words: Sequence[str], s: Scene) -> float:
    """How much a phrase tells: rare words say more than usual ones, and what comes "with" it says less."""
    content = _content(words, s)
    before = [w for w in words[max(0, s.at - 3):s.at] if w != GAP]
    beside = s.at > 2 and "with" in before and all(w.isalnum() for w in before)
    light = beside or (_VAGUE | _WHEN).issuperset(content)
    weight = 0.3 if _VAGUE.issuperset(content) else 0.5 if light else 1.0
    if _OCCASION.intersection(content):
        weight *= 1.6
    elif content[0].endswith("ing"):  # "hiking to a waterfall"
        weight *= 1.25
    elif s.n == 1 and s.phrase.cues[0] in vocab.DESCRIPTIVE:  # "a first date, kinda nervous"
        weight *= 0.7
    rare = sorted((_rarity(w) for w in content), reverse=True)
    return s.moment * weight * (rare[0] + 0.3 * sum(rare[1:]))


def _content(words: Sequence[str], s: Scene) -> list[str]:
    said = words[s.at:s.at + s.n]
    return [w for w in said if w == "up" or w not in STOP and w not in SKIP] or list(said)


@lru_cache(maxsize=20_000)
def _rarity(word: str) -> float:
    counts = _counts()
    return math.log(len(phrases().names) / max(1, *(counts[root] for root in roots(word))))


@lru_cache(maxsize=1)
def _counts() -> Counter[str]:
    return Counter(w for name in phrases().names for w in {*split(name)})
