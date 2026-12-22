"""Read what a request asks for beyond names: sound, scene, era, language and what to leave out.

This is local text matching over reviewable lists in `resources/`: `styles.tsv` and `schools.tsv`
(names for a sound), `phrases.tsv` (everyday situations and feelings) and `topics.tsv` (what songs
are about). It makes no lookups.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from importlib.resources import files

from . import vocab
from .intent import MOOD_LEXICON, NEGATION, normalize_request
from .models import Ask, Facets
from .names import MARK, Mention, mask

_ANY = (1900, date.today().year + 1)
_GAP = "\x00"  # stands in for text that was already understood, so phrases can't match across it

# ---- phrase matching ---------------------------------------------------------
_SKIP = frozenset("a an the my our your his her their this that these those some".split())
_WHOLE = frozenset("""morning evening wedding spring something nothing anything everything during longing crushing
weeding ceiling string bless dress glass class boss less yes news lens rowing sexy flows""".split())


def _words(text: str) -> list[str]:
    """Comparable tokens. Hyphens split words, other punctuation ends a phrase."""
    text = unicodedata.normalize("NFC", text.lower()).replace("'", "")
    text = re.sub(r"(?<=\w)[-/_](?=\w)", " ", text)
    return re.findall(r"[\w&+$]+|[^\w\s]", text)


def _stem(word: str) -> str:
    """Crude on purpose: both sides of a comparison go through it."""
    if len(word) <= 3 or word in _WHOLE:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)]
            break
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiouls":
        return word[:-1]
    return word[:-1] if word.endswith("e") else word


def shape(words: Iterable[str]) -> tuple[str, ...]:
    return tuple(_stem(w) for w in words if w not in _SKIP)


def _rows(name: str) -> Iterable[list[str]]:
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
    for names, labels, years, artists in _rows("schools.tsv"):
        for name in names.split("|"):
            span = tuple(map(int, years.split("-"))) if years else None
            out[name] = School(names.split("|")[0], tuple(labels.split(",")), span, tuple(artists.split("|")))
    return out


@dataclass(frozen=True)
class Style:
    labels: tuple[str, ...]
    school: str = ""


@lru_cache(maxsize=1)
def styles() -> dict[tuple[str, ...], Style]:
    table = {shape(_words(name)): Style(tuple(labels.split(","))) for name, labels in _rows("styles.tsv")}
    table.update((shape(_words(name)), Style(s.labels, s.name)) for name, s in schools().items())
    return table


@dataclass(frozen=True)
class Phrase:
    cues: tuple[str, ...]
    energy: tuple[float, float] | None = None
    topics: tuple[str, ...] = ()


@lru_cache(maxsize=1)
def phrases() -> dict[tuple[str, ...], Phrase]:
    table = {}
    for name, cues, energy, about in _rows("phrases.tsv"):
        span = tuple(map(float, energy.split("-"))) if energy else None
        table[shape(_words(name))] = Phrase(tuple(cues.split(",")), span, tuple(about.split(",")) if about else ())
    for name, tag in [*((c, c) for c in vocab.CUES), *vocab.CUE_ALIASES.items(), *MOOD_LEXICON.items()]:
        if cue := vocab.cue_label(tag):
            table.setdefault(shape(_words(name)), Phrase((cue,)))
    return table


@lru_cache(maxsize=1)
def topics() -> dict[str, dict[str, float]]:
    """Lyric subjects that count as each topic, and how well they fit it."""
    out = {}
    for names, subjects in _rows("topics.tsv"):
        pairs = (x.partition("=") for x in subjects.split(","))
        weights = {subject: float(weight or 1) for subject, _, weight in pairs}
        out[names.split("|")[0]] = {**dict.fromkeys(names.split("|"), 1.0), **weights}
    return out


@lru_cache(maxsize=1)
def _topic_names() -> dict[tuple[str, ...], str]:
    table = {}
    for names, _ in _rows("topics.tsv"):
        for name in names.split("|"):
            table.setdefault(shape(_words(name)), names.split("|")[0])
    return table


_SONG = "song"
_SONGS = frozenset("song songs anthem anthems track tracks tune tunes ballad ballads bangers playlist mix theme themed".split())


def _match(text: str, table: dict, longest: int = 5) -> tuple[list[tuple[int, int, object]], list[str]]:
    """Longest-first matches as (position, words, value), and the words with matches blanked out."""
    words = _words(text)
    found, i = [], 0
    while i < len(words):
        for n in range(min(longest + 2, len(words) - i), 0, -1):
            # Start and end on a content word, so blanking doesn't eat a neighbor's determiner.
            if words[i] in _SKIP or words[i + n - 1] in _SKIP:
                continue
            if (hit := table.get(shape(words[i:i + n]))) is not None:
                found.append((i, n, hit))
                words[i:i + n] = [_GAP] * n
                i += n - 1
                break
        i += 1
    return found, words


# ---- words that only look like genres ------------------------------------------
_MUSIC = r"(?:music|songs?|tracks?|beats?|tunes?|bangers?|playlists?|mix(?:es)?|sets?|bands?|classics|hits|anthems?|ballads?)"
_NOT_GENRE = re.compile(rf"""
    \b(?:my|our|your|their|his|her|the|a|an|new|old|beach|lake|tree|whole|empty|full|coffee|haunted|open|parents|moms?|
        dads?|grandmas?|friends?)\ house\b(?!\ {_MUSIC})
  | \bhouse\ ?(?:part(?:y|ies)|warming|cleaning|work|chores?|plants?|guests?|hunting|keeping|sitting|painting)\b
  | \b(?:around|clean(?:ing)?|paint(?:ing)?|leaving|building)\ (?:the\ |my\ |our\ )?house\b
  | \brock(?:ing)?\ (?:climb\w*|chair|garden|bottom|wall)\b | \brocking\ (?:my|the|our|a)\b
  | \b(?:my|the|our|a)\ garage\b | \bgarage\ (?:sale|gym|door)\b
  | \b(?:the|another|foreign|cross|across\ the|this)\ country\b(?!\ {_MUSIC}) | \bcountry\ (?:side|roads?|house|club|walk|lane)\b
  | \bmetal\ (?:detect\w*|work\w*|shop)\b | \bpop\ (?:quiz|up|ups|culture|in|over|by|out)\b
  | \bsoul\ (?:search\w*|mates?|food|cycle)\b | \b(?:my|your|his|her)\ soul\b
  | \b(?:feeling|got|have|having|with|monday|winter|sunday|baby)\ (?:the\ )?blues\b(?!\ {_MUSIC})
  | \b(?:in|out\ of)\ a\ (?:funk|trance)\b | \b(?:fire|running|football|basketball|soccer)\ drills?\b
  | \b(?:chips\ and|making|homemade|fresh)\ salsa\b | \blatin\ (?:class|exam|homework)\b
  | \bporch\ swing\b | \bswing\ (?:by|set)\b | \bsoap\ operas?\b | \bindie\ (?:games?|films?|movies?|bookstore)\b
  | \b(?:good|bad|great|big|little|mood|hard|soft)\ (?:pop|surf)\b | \bsurf(?:ing)?\ (?:trip|lesson|session|board|spot)\b
  | \b(?:english|korean|japanese|french|spanish|german|italian|chinese|indian|mexican)\ (?:class|exam|food|restaurant|homework|bbq|barbecue|dinner)\b
  | \b(?:drama|movie|film|kdrama)\ (?:night|marathon)\b | \bdance\ (?:floor|class|practice|studio|battle|party|recital)\b
""", re.I | re.X)
_INSTRUMENT = (r"(?:piano|strings?|violins?|cello|trumpets?|brass|horns?|sax(?:ophone)?|guitars?|guitar solos?|choirs?|harmonies|synths?|bass(?:lines?)?|"
               r"drums?|beats?|samples?|riffs?|flute|organ|banjo|fiddle|accordion|breakdowns?|vocals?)")
_WITH_SOUND = re.compile(rf"\b(?:with|and|lots of|plenty of|big|heavy on)\s+(?:(?!with\b|and\b)[\w&-]+\s+){{0,3}}?{_INSTRUMENT}\b(?:\s+(?:and|or)\s+(?:\w+\s+)?{_INSTRUMENT}\b)?|"
                         rf"\b(?:soul|jazz|funk|disco|gospel|r&b|classical|latin)\s+samples?\b", re.I)
_VERB = re.compile(r"\b(?:i|we|you|they|she|he|who|that)\s+(?:(?:really|just|still|also|always)\s+)*"
                   r"(?:love|loved|loves|like|liked|enjoy|want|need|miss(?= (?:the )?(?:sound|days)))\b|"
                   r"\bif (?:i|you) (?:love|like|liked)\b|\bin the mood\b|\bin love with (?=this|that)", re.I)

# ---- era -----------------------------------------------------------------------
_PART = r"(?:(?P<part>early|mid|late)[\s-]+)?"
_DECADE = re.compile(rf"\b{_PART}(?:the\s+)?'?(?P<dec>(?:19|20)?[0-9]0)'?s\b(?P<style>[\s-]+(?:inspired|sounding|style|influenced|"
                     r"sound|vibes?|feel|flavou?r)\b)?|"
                     rf"\b{_PART.replace('part', 'part2')}(?P<word>fifties|sixties|seventies|eighties|nineties|noughties|aughts|two thousands|"
                     r"twenty tens)\b", re.I)
_AGE = re.compile(r"\bin (?:my|his|her|their|your|our) (?:early |mid |late )?(?:\d0s|twenties|thirties|forties|fifties|sixties|seventies)\b", re.I)
_WORD_DECADE = {"fifties": 1950, "sixties": 1960, "seventies": 1970, "eighties": 1980, "nineties": 1990,
                "noughties": 2000, "aughts": 2000, "two thousands": 2000, "twenty tens": 2010}
_YEAR = r"(19[2-9]\d|20[0-3]\d)"
_SPAN = re.compile(rf"\b(?:from|between)?\s*{_YEAR}\s*(?:-|–|to|and|through|until)\s*{_YEAR}\b", re.I)
_BEFORE = re.compile(rf"\b(?:(?:nothing|no\w*|not)\s+(?:\w+\s+)?(?:newer|later|more recent|after|past)(?:\s+than)?|before|pre|older than|up to|"
                     rf"until)[\s-]*(?:the\s+)?(?:{_YEAR}\b|'?((?:19|20)?\d0)'?s\b)", re.I)
_AFTER = re.compile(rf"\b(?:(?:nothing|no\w*|not)\s+(?:\w+\s+)?(?:older|earlier|before)(?:\s+than)?|after|since|post|newer than|from)[\s-]*"
                    rf"(?:the\s+)?(?:{_YEAR}(?:\s+(?:on|onwards?|and later|or later|to (?:now|today|present)))\b|(?<!from ){_YEAR}\b)", re.I)
_LAST = re.compile(r"\b(?:last|past)\s+(\d+|two|three|four|five|six|seven|eight|ten|fifteen|twenty|few|couple(?: of)?)\s+(years|decades)\b|"
                   r"\b(?:last|past) (decade|year)\b", re.I)
_NUMBER = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "ten": 10, "fifteen": 15,
           "twenty": 20, "few": 4, "couple": 2, "couple of": 2, "one": 1, "a": 1, "an": 1, "half": .5, "half an": .5}
_GENERATION = re.compile(r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)[\s-]gen(?:eration)?\b", re.I)
_GENERATIONS = ((1996, 2004), (2004, 2012), (2012, 2018), (2018, 2023), (2023, 2099))
_ORDINALS = "first 1st second 2nd third 3rd fourth 4th fifth 5th".split()
_IN_YEAR = re.compile(rf"\b(?:from|of|in|circa|released in)\s+{_YEAR}\b|\b{_YEAR}(?=\s+(?:{_MUSIC}|era|summer|vibes?)\b)", re.I)
_NEW = re.compile(r"\b(?:brand new|newest|new releases?|newly released|latest|just (?:came out|released)|this year'?s?|recent(?:ly released)?|current hits?)\b", re.I)
_NEW_STYLE = re.compile(r"\bnew\b(?! (?:wave|age|york|orleans|jack|metal|years?|school|to me|music))", re.I)
_MODERN = re.compile(r"\b(?:modern|contemporary|present day|today'?s|new school|newer)\b(?! (?:country|jazz|classical|christian|worship|composers?))", re.I)
_OLD = re.compile(rf"\bold[\s-]?school\b|\bold(?:er)?\s+(?:(?!men|man|people|friends?|town|flames?|money|soul)[\w&-]+\s+){{0,2}}?{_MUSIC}\b", re.I)
_OLDIES = re.compile(r"\b(?:oldies|golden oldies)\b", re.I)
_Y2K = re.compile(r"\b(?:y2k|turn of the (?:millennium|century))\b", re.I)
_THROWBACK = re.compile(r"\bthrowbacks?\b", re.I)


def _decade(value: str) -> int:
    n = int(value)
    return n if n > 100 else (2000 + n if n <= 20 else 1900 + n)


def _limits(text: str) -> tuple[int, int, str]:
    """Hard bounds on release year, with their words blanked out."""
    now = date.today().year
    lo, hi = 1900, now + 1

    def span(m: re.Match) -> str:
        nonlocal lo, hi
        lo, hi = sorted((int(m[1]), int(m[2])))
        return f" {_GAP} "

    def before(m: re.Match) -> str:
        nonlocal hi
        limit = int(m[1]) if m[1] else _decade(m[2])
        hi = min(hi, limit if re.match(r"n|up", m[0], re.I) else limit - 1)
        return f" {_GAP} "

    def after(m: re.Match) -> str:
        nonlocal lo
        lo = max(lo, int(m[1] or m[2]))
        return f" {_GAP} "

    def last(m: re.Match) -> str:
        nonlocal lo
        years = 10 if (m[3] or "").lower() == "decade" else 1
        if not m[3]:
            years = (_NUMBER.get(m[1].lower()) or int(m[1])) * (10 if m[2].lower() == "decades" else 1)
        lo = max(lo, now - int(years))
        return f" {_GAP} "

    for pattern, use in ((_AGE, lambda m: _GAP), (_SPAN, span), (_BEFORE, before), (_AFTER, after), (_LAST, last)):
        text = pattern.sub(use, text)
    return lo, hi, text


def _period(text: str, genres: Iterable[str]) -> tuple[tuple[int, int] | None, str]:
    """The years a stretch of text names or implies, with their words blanked out."""
    now = date.today().year
    spans: list[tuple[int, int]] = []

    def generation(m: re.Match) -> str:
        spans.append(_GENERATIONS[_ORDINALS.index(m[1].lower()) // 2])
        return f" {_GAP} "

    def decade(m: re.Match) -> str:
        if not m["style"]:  # "with an 80s sound" describes the sound, not the release date
            start = _decade(m["dec"]) if m["dec"] else _WORD_DECADE[m["word"].lower()]
            first, final = {"early": (0, 4), "mid": (3, 7), "late": (6, 9)}.get((m["part"] or m["part2"] or "").lower(), (0, 9))
            spans.append((start + first, start + final))
        return f" {_GAP} "

    def year(m: re.Match) -> str:
        spans.append((int(m[1] or m[2]),) * 2)
        return f" {_GAP} "

    for pattern, use in ((_GENERATION, generation), (_DECADE, decade), (_IN_YEAR, year)):
        text = pattern.sub(use, text)
    if spans:
        return (min(a for a, _ in spans), max(b for _, b in spans)), text
    roots = set(genres) | {a for g in genres for a in vocab.ancestors(g)}
    if genres and _NEW_STYLE.search(text):
        return (now - 7, now + 1), _NEW_STYLE.sub(f" {_GAP} ", text)
    for pattern, span in ((_NEW, (now - 2, now + 1)), (_MODERN, (now - 11, now + 1)), (_OLDIES, (1900, 1972)),
                          (_OLD, None if "country" in roots else (1900, 2010 if roots & {"latin", "k-pop"} else 2003 if "rnb" in roots else 1999)),
                          (_Y2K, (1997, 2005)), (_THROWBACK, (1995, 2013))):
        if span and pattern.search(text):
            return span, pattern.sub(f" {_GAP} ", text)
    return None, text


# ---- language --------------------------------------------------------------------
LANGUAGES = {
    "english": "en", "spanish": "es", "french": "fr", "german": "de", "italian": "it", "portuguese": "pt", "korean": "ko",
    "japanese": "ja", "chinese": "zh", "mandarin": "zh", "cantonese": "zh", "hindi": "hi", "punjabi": "pa", "tamil": "ta",
    "telugu": "te", "arabic": "ar", "turkish": "tr", "russian": "ru", "greek": "el", "swedish": "sv", "dutch": "nl",
    "polish": "pl", "hebrew": "he", "yoruba": "yo", "swahili": "sw", "zulu": "zu", "thai": "th", "vietnamese": "vi",
    "tagalog": "tl", "filipino": "tl", "indonesian": "id", "persian": "fa", "farsi": "fa", "ukrainian": "uk",
    "romanian": "ro", "irish gaelic": "ga", "welsh": "cy", "norwegian": "no", "danish": "da", "finnish": "fi",
}
_LANG = "|".join(sorted(LANGUAGES, key=len, reverse=True))
_IN_LANGUAGE = re.compile(
    rf"\b(?:(?P<neg>no|not|nothing|without|non|avoid|skip|except)[\s-]+(?:\w+\s+)?)?(?:"
    rf"(?:(?:only|all|fully|entirely|sung|mostly|just|completely)\s+)*(?:in\s+)(?P<a>{_LANG})\b(?!\s+(?:class|exam|harlem|food))"
    rf"|(?:only|all|fully|entirely|just)\s+(?P<b>{_LANG})\b"
    rf"|(?P<c>{_LANG})[\s-](?:language|speaking|sung|lyrics|vocals|songs?|music|tracks?|only|singers?|artists?)\b"
    rf"|(?<=no )(?P<d>{_LANG})\b|(?<=non.)(?P<e>{_LANG})\b)", re.I)
_STYLE_LANGUAGE = {"french pop": "fr", "french rap": "fr", "german rap": "de", "german pop": "de", "italian pop": "it",
                   "bollywood": "hi", "punjabi": "pa", "turkish pop": "tr", "arabic pop": "ar", "greek pop": "el"}

# ---- vocals, lyrics, popularity, length and shape -----------------------------------
_NO_VOCALS = re.compile(r"\binstrumentals?\b(?: (?:only|music|versions?))?|\b(?:no|without|zero|minus)\s+(?:any\s+)?(?:vocals?|lyrics|words|singing|"
                        r"singers?|voices?)(?: at all)?\b|\bwordless\b|\bno one singing\b", re.I)
_ACOUSTIC = re.compile(r"\b(?:acoustic|unplugged|stripped[\s-]?(?:down|back)|campfire guitar)\b", re.I)
_FEMALE = re.compile(r"\b(?:female|women|woman|girl|lady|ladies|female[\s-]fronted|women[\s-]led|female[\s-]led)[\s-]+(?:singers?|vocals?|vocalists?|"
                     r"artists?|rappers?|voices?|led|fronted|groups?|bands?|only|songwriters?|mcs?|djs?|country)\b|\b(?:by|only|just|all|mostly|more) (?:women|girls|ladies|female)\b|"
                     r"\b(?:pop|rock|rap|country) girl(?:s|ies)\b|\b(?:women|girls) (?:who|that|in|of)\b|\bqueens of\b|\bfemcees?\b|\briot gr+l\b|"
                     r"\b(?:all[\s-])?(?:female|women|girl)[\s-]+(?:\w[\w&-]*\s+){1,2}?(?:singers?|vocalists?|artists?|rappers?|groups?|bands?|songwriters?|mcs?|djs?)\b", re.I)
_MALE = re.compile(r"\b(?:male|men|boy|guy)[\s-]+(?:singers?|vocals?|vocalists?|artists?|rappers?|voices?|groups?|bands?|only)\b|\bboybands?\b|\b(?:by|only|just|all) (?:men|guys|males?)\b|"
                   r"\b(?:all[\s-])?male[\s-]+(?:\w[\w&-]*\s+){1,2}?(?:singers?|vocalists?|artists?|rappers?|groups?|bands?|songwriters?|mcs?|djs?)\b", re.I)
_TAKES = {"duet": re.compile(r"\b(?:duets?|collabs?|collaborations?)\b", re.I),
          "cover": re.compile(r"\b(?:covers?(?= (?:of|songs?|versions?|playlist|mix|only)\b)|(?<!album )(?<!record )(?<!under )(?<!the )covers|cover (?:songs?|versions?))\b", re.I),
          "live": re.compile(r"\blive (?:versions?|recordings?|albums?|performances?|takes?|cuts?|concert recordings?)\b|\brecorded live\b", re.I),
          "remix": re.compile(r"\bremix(?:es|ed)?\b", re.I)}
_CLEAN = re.compile(
    r"\bclean (?:lyrics|versions?|songs?|music|only|rap|hip|pop|edits?)\b|\b(?:no|without|zero|minus|nothing) (?:any )?(?:swear\w*|curs\w*|cuss\w*|"
    r"profanity|explicit\w*|bad words|f[\s-]bombs|dirty|inappropriate)(?: \w+)?|\bnothing explicit\b|\b(?:kid|family|child|school|office|church|work)[\s-]"
    r"(?:friendly|safe|appropriate)\b|\b(?:appropriate|safe|ok|okay) for (?:kids|children|school|work|church|the office|class)\b|\bpg\b|"
    r"\b(?:for|with|and) (?:my |the |our |a |some )?(?:\w+ )?(?:kids?|children|toddlers?|kindergart\w*|classroom|class party|students|grandkids|grandparents|"
    r"grandma|grandpa|niece|nephew|daughter|son|baby|little (?:brother|sister|ones|cousins)|abuela|sunday school)(?:'?s'?)?\b", re.I)
_SWEARING = re.compile(r"\b(?:no|without|zero|nothing)\s+(?:any\s+)?(?:swear\w*|curs\w*|cuss\w*|profanity|explicit\w*|bad words)", re.I)
_HITS = re.compile(r"\b(?:biggest|greatest|top|popular|famous|well[\s-]known|mainstream|iconic|number one|#1|radio)\s+(?:\w+\s+){0,2}(?:hits?|songs?|tracks?|bangers?|anthems?)\b|"
                   r"\bhits\b|\bcrowd[\s-]?pleas\w+\b|\beveryone (?:knows|will know|can sing)\b|\bboth know\b|\bsongs? (?:we|people) all know\b|\bclassics\b|"
                   r"\bmore (?:popular|famous|mainstream|recogni[sz]able|well[\s-]known)\b|\bbigger (?:songs|names)\b|\bbetter[\s-]known\b", re.I)
_VIRAL = re.compile(r"\b(?:tik[\s-]?tok|(?:going |went |gone )?viral|trending|reels)\b(?! (?:shoegaze|pop punk|rap))", re.I)
_DEEP = re.compile(r"\bdeep(?:er)? cuts?\b|\bmore (?:obscure|underground|niche)\b|\bunderground\b|\bhidden gems?\b|\bobscure\b|\bles(?:s|ser)[\s-]?known\b|\bb[\s-]sides?\b|\bunderrated\b|\boverlooked\b|"
                   r"\bless (?:popular|mainstream|obvious)\b|\b(?:not|nothing|no|skip the|avoid the)\s+(?:too\s+|so\s+)?(?:mainstream|obvious(?: \w+)?|popular|overplayed(?: \w+)?|hits|radio hits|big hits)\b", re.I)
_MINUTES = re.compile(r"\b(?P<n>\d+(?:\.\d+)?|half an|half|an|a|one|two|three|four|five|six|couple(?: of)?)[\s-]*(?P<unit>hours?|hrs?|minutes?|mins?)\b"
                      r"(?P<half> and a half)?", re.I)
_SONG_LENGTH = re.compile(r"\b(?P<cmp>under|less than|shorter than|below|over|more than|longer than|at least)\s+(?P<n>\d+|two|three|four|five|six|seven|eight|ten)\s+"
                          r"minutes?(?:\s+(?:long|each|songs?))?\b", re.I)
_TEMPO = re.compile(r"\b(?:(?P<cmp>under|below|less than|over|above|at least|around|about|at)\s+)?(?P<n>\d{2,3})\s*(?:-\s*(?P<m>\d{2,3})\s*)?bpm\b"
                    r"(?:\s+(?:or|and)\s+(?P<more>faster|slower|above|below|up))?", re.I)
_BUILD = re.compile(r"\b(?:start|begin)\w*\s+(?:off\s+|out\s+)?(?:\w+\s+){0,2}?(?:slow|soft|quiet|calm|mellow|chill|easy|low|gentle)\w*\b|\bbuild(?:s|ing)?\s+(?:up|to|into)\b|"
                    r"\bramp(?:s|ing)?\s+up\b|\bgets?\s+(?:faster|louder|bigger|more (?:intense|hype|upbeat|energetic))\b|\bslow build\b|\bcrescendo\w*\b|"
                    r"\bgradually (?:faster|louder|more)\b", re.I)
_FADE = re.compile(r"\b(?:start|begin)\w*\s+(?:off\s+|out\s+)?(?:\w+\s+){0,2}?(?:hyped?|fast|loud|high|upbeat|energetic|strong|big)\b|\b(?:then|and|slowly|gradually)\s+(?:slowly\s+|gradually\s+)?"
                   r"(?:wind|calm|slow|cool|mellow)\w*\s+(?:down|out)\b|\bgets?\s+(?:slower|calmer|softer|quieter|sleepier)\b|\bend(?:s|ing)?\s+(?:slow|soft|calm|quiet|mellow)\w*\b", re.I)
_ABOUT = re.compile(rf"\b(?:{_MUSIC}|lyrics|stuff|something|anything|ones?|rap|pop|country|folk|lullabies)\s+(?:that(?:'?s| are| is)?\s+(?:talk(?:s|ing)?\s+|sing(?:s|ing)?\s+)?)?"
                    r"(?:all\s+|mostly\s+|only\s+)?about\s+"
                    r"([^,.;:!?\n]+?)(?=[,.;:!?\n]|\s+(?:but|for|while|when|with|that|to (?:play|listen|help))\b|$)", re.I)
_AND = re.compile(r"\s*(?:,\s*(?:and\s+|or\s+)?|\s+(?:and|or|plus)\s+|&|/)\s*", re.I)
_LISTED = re.compile(rf"{_AND.pattern}([\w' -]+?)(?=[,.;:!?\n&/]|\s+(?:and|or|plus|but|for|while|when|with|that)\b|$)", re.I)
_CLAUSE_END = re.compile(r"[,.;:!?\n]|\bbut\b|\bjust\b|\bonly\b|\binstead\b|\bplease\b|\band (?:lots|plenty|keep|make|mostly)\b|(?<!\bno )(?:\band )?\bmore\b(?! than)", re.I)
_NOT_NEGATIVE = re.compile(r"\btrying (?:so hard )?not to(?: \w+){1,2}\b|\bnothing but\b|\bno (?:one|idea|matter|worries|problem|reason)\b|\bcan(?:'?t|not) (?:\w+)\b|\b(?:less|not) (?:boring|alone|lonely|awkward|painful)\b|"
                           r"\bnot (?:just|only|sure|gonna|ready|even)\b|\btrying not to\b|\bwithout (?:thinking|a care|waking|stopping|crying|falling)\b", re.I)
_BALLADS = re.compile(r"\b(?:power |slow |sad |love |soft )?(?:ballads?|slow (?:songs?|ones|dances?|stuff|jams?))\b", re.I)
_QUIET = {"drums": "energetic", "percussion": "energetic", "screaming": "aggressive", "guitar solos": "intense", "drops": "energetic"}

# How far "sadder" or "more upbeat" moves from the music it's compared to: energy, positivity, danceability.
_DEGREES = {
    "sad": (-.7, -2.5, -.5), "melancholic": (-.7, -2, -.3), "emotional": (-.5, -1, -.3), "moody": (-.7, -1.7, 0), "dark": (0, -2.2, -.2),
    "angry": (1.5, -2, 0), "happy": (.7, 2.5, .5), "bright": (.7, 2, .5), "uplifting": (.5, 2, .3), "dreamy": (-1, 0, -.5), "warm": (-.7, 1, 0),
    "romantic": (-.5, .7, 0), "sexy": (0, .3, .5), "slow": (-2, 0, -1), "fast": (1.8, .3, .7), "heavy": (1.8, -.7, 0), "soft": (-2, 0, -.7),
    "calm": (-2, 0, -1), "chill": (-1.8, .3, -.3), "relaxed": (-1.8, .3, -.3), "loud": (1.5, 0, 0), "quiet": (-2.2, 0, -1),
    "mellow": (-1.8, 0, -.5), "hard": (1.7, -.5, .3), "gentle": (-2, 0, -.7), "light": (-1, 1.5, 0), "lively": (1.7, 1.2, .8),
    "upbeat": (1.5, 1.5, 1), "energetic": (2, .7, .7), "intense": (1.7, -.7, 0), "aggressive": (1.8, -1.2, 0), "danceable": (.7, .5, 2),
    "groovy": (0, .7, 1.8), "funky": (.3, .7, 1.8), "hype": (2, .5, .7),
}
_FEELINGS = frozenset("sad melancholic emotional moody dark angry happy bright uplifting dreamy warm romantic sexy".split())
_MORE_OF = {"jazzier": "jazz", "folkier": "folk", "poppier": "pop", "rockier": "rock", "punkier": "punk", "bluesier": "blues",
            "twangier": "country", "grungier": "grunge", "cozier": "cozy", "grittier": "gritty", "trippier": "trippy", "catchier": "catchy",
            "bouncier": "bouncy", "weirder": "weird", "spookier": "spooky"}
_DEGREE = re.compile(r"\b(?:(?:a (?:little |tiny )?(?:bit|lot|touch|tad)|slightly|somewhat|much|way|even|far)\s+)?(?:more\s+(?P<more>[a-z]+)|(?P<er>[a-z]{2,}er))\b", re.I)
_MOST = re.compile(r"\b(?!latest\b)[a-z]{2,}est\b", re.I)

STOP = frozenset("""a an the and or of for to in on at by with from into it its is are was be i im me my mine we our you your they them he she
this that these those there here what when while where which who how so too very really just only all any some more most much many
something anything everything stuff kind type sort music song songs track tracks playlist playlists mix vibe vibes sound sounds
sounding feel feeling feels like similar want need give play get got make making made put getting going go up down out over back
until before after then but also have has had can could will would before anyone else around about through today lately year years day days time
times things thing good great best nice really little bit kinda sorta please find show help know both same half together between while were ill ive
energy style friendly appropriate killer sick iconic amazing awesome cool beautiful perfect favorite favourite underrated classic classics hits
early late sitting staying being trying should lots without everyone someone somebody nobody everybody people again still even maybe actually literally mixed
mashup next new old long short whole full end start starting instead slowly bigger longer shorter older newer women men girls guys ladies
female male switch change""".split()) | LANGUAGES.keys()


_FUSE = re.compile(r"\b(?:meets?|(?:mixed|fused|blended|crossed|combined|infused) with|fusion|crossover|cross between|blend of|mash[\s-]?up)\b", re.I)
_JOIN = frozenset("and with plus meet meets next alongside then half vs , & + /".split())
_KEEP_MOOD = frozenset("""sad emotional romantic chill dark party festival epic relaxing calm peaceful uplifting sexy moody sensual funny
late night love slow happy summer wedding dance heavy""".split())


def read(prompt: str, mentions: Sequence[Mention] = ()) -> tuple[Facets, set[int]]:
    """Describe a request, and say which of the names already found in it should be left out."""
    f = Facets()
    text = _VERB.sub(" ", normalize_request(mask(prompt, mentions)))

    # Limits are often phrased as negations ("nothing newer than 1985"), so read them first.
    lo, hi, text = _limits(text)
    viral = None
    for m in _IN_LANGUAGE.finditer(text):
        code = LANGUAGES[next(filter(None, (m["a"], m["b"], m["c"], m["d"], m["e"]))).lower()]
        (f.avoid_languages if m["neg"] else f.languages).append(code)
    text = re.sub(rf"\b(?:no|not|nothing|without)\s+(?:\w+\s+)?(?:in\s+)?(?:{_LANG})\b", f" {_GAP} ", text, flags=re.I)
    if _NO_VOCALS.search(text):
        f.vocals, text = "i", _NO_VOCALS.sub(f" {_GAP} ", text)
    elif _FEMALE.search(text):
        f.vocals = "f"
    elif _MALE.search(text):
        f.vocals = "m"
    f.acoustic = bool(_ACOUSTIC.search(text))
    for take, pattern in _TAKES.items():
        if m := pattern.search(text):
            if not re.search(r"\b(?:no|not|without|skip|avoid|hate|minus)\s+(?:\w+\s+)?$", text[:m.start()], re.I):
                f.take, text = take, pattern.sub(f" {_GAP} ", text)
            break
    if _CLEAN.search(text):
        f.clean = True
        text = re.sub(r"\bclean (?=lyrics|versions?|songs?|music|only|rap|hip|pop|edits?)", " ", _SWEARING.sub(f" {_GAP} ", text), flags=re.I)
    if _DEEP.search(text):
        f.popularity, text = -1, _DEEP.sub(f" {_GAP} ", text)
    elif _HITS.search(text) or _VIRAL.search(text):
        f.popularity = 1
        if _VIRAL.search(text):  # songs of any age go viral, but most are recent
            text, viral = _VIRAL.sub(f" {_GAP} ", text), (2016, _ANY[1])
    text = _superlatives(_measures(f, text))
    text = _degrees(f, text, any(m.like or m.title for m in mentions))
    # What to leave out runs from a negation to the end of its clause.
    text = _NOT_NEGATIVE.sub(f" {_GAP} ", text)
    positive, start, skipped = [], 0, set()
    for m in NEGATION.finditer(text.lower()):
        if m.start() < start:
            continue
        stop = _CLAUSE_END.search(text, m.end())
        stop = stop.start() if stop else len(text)
        positive.append(text[start:m.start()])
        skipped |= {ord(c) - MARK for c in text[m.end():stop] if 0 <= ord(c) - MARK < len(mentions)}
        _leave_out(f, text[m.end():stop])
        start = stop
    text = f" {_GAP} ".join([*positive, text[start:]])

    for k, m in enumerate(mentions):
        if m.collection:
            (f.avoid_sets if k in skipped else f.like_sets if m.like else f.sets).append(m.collection)
    if m := _ABOUT.search(text):
        said, end = m[1], m.end()
        # "Love, loss and hope" is a list of subjects. "Summer, upbeat and fun" isn't.
        while (n := _LISTED.match(text, end)) and shape(_words(n[1])) in _topic_names():
            said, end = f"{said} and {n[1]}", n.end()
        f.topics, f.about = _subjects(said)
        f.apart = _AND.search(said) is not None
    text = _asks(f, text, lo, hi)
    f.era = f.era or viral
    if not f.languages and not f.avoid_languages and len(f.genres) == 1:
        f.languages = [_STYLE_LANGUAGE[g] for g in f.genres if g in _STYLE_LANGUAGE]
    if _BALLADS.search(text) and not {"k-pop ballads", "latin ballad", "slow jams"} & set(f.genres):
        f.cues["ballad"] = 1.0
    _scenes(f, text)
    f.avoid_genres = [g for g in f.avoid_genres if g not in f.genres]
    return f, skipped


def _plain(word: str, known: Callable[[str], bool]) -> str | None:
    """"Sadder", "heavier" and "gentlest" to the word they came from, if it's a known one."""
    root = re.sub(r"e(?:r|st)$", "", word)
    forms = (root[:-1] + "y" if root.endswith("i") else "", root, root + "e", root[:-1] if root[-1:] == root[-2:-1] else "")
    return next((x for x in forms if x and known(x)), None)


def _superlatives(text: str) -> str:
    """"The saddest songs" asks for sad ones."""
    def use(m: re.Match) -> str:
        word = m[0].lower()
        return _MORE_OF.get(word[:-3] + "er") or _plain(word, lambda x: x in _DEGREES or shape([x]) in phrases()) or m[0]

    return _MOST.sub(use, text)


_STEP = re.compile(
    r"\b(?P<less>less|not (?:so|as|too)|too|tone down the)\s+(?P<a>[a-z]+)\b|\bmore\s+(?P<b>[a-z]+)\b|\b(?P<er>[a-z]{2,}er)\b", re.I)
_SAID = {"energy": "energetic", "energized": "energetic", "peppy": "upbeat", "danceable": "danceable", "dance": "danceable",
         "groove": "groovy", "gloomy": "sad", "depressing": "sad", "downbeat": "sad", "cheerful": "happy", "positive": "happy",
         "joyful": "happy", "sleepy": "slow", "boring": "slow", "noisy": "loud", "harsh": "aggressive", "tense": "intense",
         "relaxing": "relaxed", "laidback": "relaxed", "lowkey": "chill", "hyped": "hype", "melancholy": "melancholic"}
_PACE = ((re.compile(r"\b(?:slow|calm|tone|bring|take|turn|mellow)\s+(?:it|things|the energy)\s+down\b|\btone down\b", re.I), (-1.8, 0, -.7)),
         (re.compile(r"\b(?:speed|turn|amp|crank|pick|liven|bring|pump|hype)\s+(?:it|things|the (?:pace|energy|tempo))\s+up\b|"
                     r"\bpick up the (?:pace|tempo|energy)\b", re.I), (1.8, .5, .7)))


def move(text: str) -> tuple[tuple[float, float, float] | None, str]:
    """How far "slower", "less sad" or "turn it up" asks to go: energy, positivity, danceability.

    Also returns the text without what it asks for less of, so that isn't read as a wish for it.
    """
    total = [0.0, 0.0, 0.0]
    for pattern, step in _PACE:
        if pattern.search(text):
            total = [x + y for x, y in zip(total, step, strict=True)]
            text = pattern.sub(" ", text)
    for m in _STEP.finditer(text.lower()):
        word = m["a"] or m["b"] or _plain(m["er"], _DEGREES.__contains__) or ""
        word = _SAID.get(word, word)
        for k, x in enumerate(_DEGREES.get(word, (0, 0, 0))):
            total[k] += -x if m["less"] else x
        if m["less"] and word in _DEGREES:
            text = re.sub(re.escape(m[0]), " ", text, flags=re.I)
    return tuple(round(max(-3.0, min(3.0, x)), 1) for x in total) if any(total) else None, text


def _degrees(f: Facets, text: str, compared: bool) -> str:
    """Read "sadder" as sad, or as a step away from the music the request compares to."""
    total = [0.0, 0.0, 0.0]

    def use(m: re.Match) -> str:
        word = (m["more"] or m["er"]).lower()
        if word in _MORE_OF:
            return _MORE_OF[word]
        base = word if m["more"] and word in _DEGREES else _plain(word, _DEGREES.__contains__) if m["er"] else None
        if base is None:
            return m[0]
        if not compared:
            return base
        for k, x in enumerate(_DEGREES[base]):
            total[k] += x
        if base in _FEELINGS:
            for phrase in _match(base, phrases())[0]:
                f.cues[phrase[2].cues[0]] = 0.6
        return f" {_GAP} "

    text = _DEGREE.sub(use, text)
    if any(total):
        f.shift = tuple(round(max(-3.0, min(3.0, x)), 1) for x in total)
    return text


def _measures(f: Facets, text: str) -> str:
    """Song length, playing time, shape and tempo."""
    if m := _SONG_LENGTH.search(text):
        limit = 60 * (int(m["n"]) if m["n"].isdigit() else _NUMBER[m["n"].lower()])
        f.seconds = (0, limit) if re.match(r"under|less|short|below", m["cmp"], re.I) else (limit, 3600)
        text = text[:m.start()] + f" {_GAP} " + text[m.end():]
    if m := _MINUTES.search(text):
        n = _NUMBER.get(m["n"].lower())
        n = float(m["n"]) if n is None else n
        n = (n + (.5 if m["half"] else 0)) * (60 if m["unit"][0].lower() == "h" else 1)
        if 10 <= n <= 600:
            f.minutes = int(n)
        text = text[:m.start()] + f" {_GAP} " + text[m.end():]
    if _FADE.search(text) and not re.search(r"\bstart\w*\s+(?:\w+\s+){0,2}?slow", text, re.I):
        f.arc, text = "fade", _FADE.sub(f" {_GAP} ", text)
    elif _BUILD.search(text):
        f.arc, text = "build", _BUILD.sub(f" {_GAP} ", text)
    if m := _TEMPO.search(text):
        f.energy = _tempo_energy(m)
        text = text[:m.start()] + f" {_GAP} " + text[m.end():]
    return text


def _asks(f: Facets, text: str, lo: int, hi: int) -> str:
    """Split the request into the sounds it names. Years stay with a sound only if another part differs."""
    words = _words(text)
    inside = {i for at, n, _ in _match(text, styles())[0] for i in range(at, at + n)}
    rows, rest, at = [], [], 0
    for i in [i for i, w in enumerate(words) if w in _JOIN and i not in inside] + [len(words)]:
        part = " ".join(words[at:i])
        labels = _styles(part)
        era, part = _period(part, [g for style in labels for g in style.labels])
        rows.append((labels, era, any(ord(c) >= MARK for c in part)))
        rest.append(part)
        at = i
    eras = [era for _, era, _ in rows if era]
    named = {era for labels, era, name in rows if labels or name}
    # "90s and 2000s r&b" is one range. "70s disco and modern house" is two.
    split = len(named) > 1 and all(labels or name for labels, era, name in rows if era) and any(labels for labels, era, _ in rows if era)
    for labels, era, _ in rows:
        for style in labels:
            years = (max(lo, era[0]), min(hi, era[1])) if split and era else None
            if (list(style.labels), style.school) not in [(a.genres, a.style) for a in f.asks]:
                f.asks.append(Ask(list(style.labels), years, style.school))
    if not f.asks:
        f.asks = [Ask(list(style.labels), style=style.school) for style in _styles(text, instruments=True)]
    if len(f.asks) == 2 and not split and _FUSE.search(text):
        one, other = (ask.genres[0] for ask in f.asks)
        if both := vocab.fusion(one, other):  # "jazz meets hip hop" is a sound of its own
            f.asks = [Ask(list(both))]
    if eras and not split:
        lo, hi = max(lo, min(a for a, _ in eras)), min(hi, max(b for _, b in eras))
    if (lo, hi) != _ANY and lo <= hi:
        f.era = lo, hi
    f.genres = list(dict.fromkeys(g for a in f.asks for g in a.genres))
    return " ".join(rest)


def _styles(text: str, instruments: bool = False) -> list[Style]:
    """The sounds named. "With piano" describes a sound unless nothing else does."""
    text = _NOT_GENRE.sub(_GAP, text)
    found, _ = _match(text if instruments else _WITH_SOUND.sub(f" {_GAP} ", text), styles())
    out: list[Style] = []
    for k, (at, n, style) in enumerate(found):
        near = [other for j, (b, m, other) in enumerate(found) if j != k and (b + m == at or at + n == b)]
        # "downtempo electronic" is one sound, described twice.
        broader = {x for other in near if other != style for o in other.labels for x in vocab.ancestors(o)}
        if broader.issuperset(style.labels) or style in out:
            continue
        out.append(style)
    return out


def _scenes(f: Facets, text: str) -> None:
    """Moods and situations. Descriptions ("sad", "upbeat") decide the energy before settings do."""
    words = _words(text)
    sounds = [i for at, n, _ in _match(_NOT_GENRE.sub(_GAP, text), styles())[0] for i in range(at, min(at + n, len(words)))]
    for i in sounds:
        if words[i] not in _KEEP_MOOD:
            words[i] = _GAP
    metal = any("metal" in vocab.ancestors(g) or g == "metal" for g in f.genres)
    found, rest = _match(" ".join(words), phrases())
    direct, setting = [], []
    implied: dict[str, float] = {}
    for at, n, phrase in found:
        cues = phrase.cues
        if metal and cues[0] in ("mellow", "calm"):
            continue  # slow metal is heavy, not gentle
        for weight, cue in zip((1.0, 0.6, 0.4), cues, strict=False):
            f.cues[cue] = max(f.cues.get(cue, 0), weight if n > 1 else 0.9 * weight)
        company = [w for w in words[max(0, at - 2):at] if w not in ("my", "the", "some", "our", "a")][-1:] == ["with"]
        for weight, topic in zip((0.9, 0.75, 0.6), () if company else phrase.topics, strict=False):
            implied[topic] = max(implied.get(topic, 0), weight)
        (direct if cues[0] in vocab.DESCRIPTIVE else setting).append(phrase.energy or vocab.CUES[cues[0]].energy)
    for cue in f.avoid_cues:
        f.cues.pop(cue, None)
    if not f.topics and not f.about:
        _topic_songs(f, rest, [_SONG if i in sounds else w for i, w in enumerate(_words(text))])
    if not f.topics and not f.about:
        for cue, weight in f.cues.items():
            for topic, x in vocab.CUE_TOPICS.get(cue, {}).items():
                implied[topic] = max(implied.get(topic, 0), 0.7 * x * weight)
        f.topics = {t: round(w, 2) for t, w in implied.items() if t not in f.avoid_topics}
    if not f.arc and not f.energy:
        f.energy = _meet([s for s in direct if s] or [s for s in setting if s])
    f.words = [w for w in rest if w.isalpha() and len(w) > 2 and w not in STOP and w.isascii()][:8]


def _topic_songs(f: Facets, left: list[str], words: list[str]) -> None:
    """"War songs", "queer pop" and "songs with a money theme" ask for a subject as "songs about war" does."""
    for at, n, topic in _match(" ".join(left), _topic_names())[0]:
        if topic == "music" or STOP.issuperset(left[at:at + n]) or not _SONGS.intersection(words[at + n:at + n + 1]):
            continue
        f.topics, f.about = _subjects(" ".join(left[at:at + n]))
        left[at:at + n] = [_GAP] * n
        return


def _meet(spans: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Overlap of energy ranges, or their middle ground when they disagree ("heavy and dreamy")."""
    if not spans:
        return None
    lo, hi = max(a for a, _ in spans), min(b for _, b in spans)
    if lo > hi:
        lo, hi = sum(a for a, _ in spans) / len(spans), sum(b for _, b in spans) / len(spans)
    slack = max(0.0, 2 - (hi - lo)) / 2
    return max(1.0, round(lo - slack, 1)), min(9.0, round(hi + slack, 1))


def explained(text: str) -> bool:
    """Whether a stretch of text is a sound, scene or everyday words, so it needn't be a name."""
    for table in (styles(), phrases(), _topic_names()):
        text = " ".join(w for w in _match(text, table)[1] if w != _GAP)
    return all(w in STOP or w in _SKIP or not w.isalnum() for w in _words(text))


def _subjects(text: str) -> tuple[dict[str, float], list[str]]:
    """What "about ..." names: known topics, and the words to look for in what each song is about.

    War belongs to the protest topic, but songs about war itself come first.
    """
    found, words = _match(text, _topic_names(), 7)
    asked, named = _words(text), {}
    for at, n, topic in found:
        exact = " ".join(w for w in asked[at:at + n] if w not in _SKIP)
        named[topic] = 1.0 if exact == topic else 0.8
        if exact != topic:
            words[at:at + n] = asked[at:at + n]
    return named, [w for w in words if w.isalnum() and w not in STOP][:4]


def _leave_out(f: Facets, text: str) -> None:
    if m := re.search(r"\babout\s+(.+)", text, re.I):
        found, rest = _match(m[1], _topic_names(), 7)
        f.avoid_topics.extend(topic for *_, topic in found)
        f.avoid_about.extend([w for w in rest if w.isalnum() and w not in STOP][:4])
        return
    if _BALLADS.search(text):
        f.avoid_cues.append("ballad")
        text = _BALLADS.sub(" ", text)
    found, rest = _match(_NOT_GENRE.sub(_GAP, text), styles())
    f.avoid_genres.extend(label for *_, style in found for label in style.labels if label not in f.avoid_genres)
    rest = " ".join(rest)
    for name, cue in _QUIET.items():
        if re.search(rf"\b{name}\b", rest, re.I):
            f.avoid_cues.append(cue)
    f.avoid_cues.extend(phrase.cues[0] for *_, phrase in _match(rest, phrases())[0])
    f.avoid_cues = list(dict.fromkeys(f.avoid_cues))


def _tempo_energy(m: re.Match) -> tuple[float, float]:
    """Tempo isn't in the song facts. Fast songs are usually loud ones and slow songs quiet ones."""
    bpm = int(m["n"])
    if (m["cmp"] or "").lower() in ("under", "below", "less than") or (m["more"] or "").lower() in ("slower", "below"):
        return (1, 4.5) if bpm <= 100 else (1, 7)
    if (m["cmp"] or "").lower() in ("over", "above", "at least") or (m["more"] or "").lower() in ("faster", "above", "up"):
        return (6.5, 9) if bpm >= 110 else (4, 9)
    return (1, 4.5) if bpm < 85 else (3, 6) if bpm < 105 else (5.5, 8) if bpm < 130 else (7, 9)
