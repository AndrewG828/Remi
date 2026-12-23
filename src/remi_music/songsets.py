"""Songs people ask for by where they know them from: films, games, producers, instruments, famous lists.

`resources/collections.tsv` holds them as plain text, so a wrong song is a one-line fix: a line
`@names<TAB>kind`, then one `title<TAB>artist` per line with the most fitting songs first.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

from .names import Mention, Names
from .wording import SKIP, Table, explained, phrases, split, styles, topic_names

ORIGINS = frozenset({"film", "show", "game"})  # their songs come first, similar ones fill the rest
KEPT = frozenset({"event"})  # "prom" is a collection of songs and a mood, so its words are read too
_WORK = (r"(?:movies?|films?|trilogy|franchise|saga|(?:tv\s+)?(?:shows?|series)|sitcom|musical|(?:video\s+)?games?|anime|"
         r"k-?dramas?|cartoon)")
_HEARD = r"(?:soundtracks?|scores?|ost|theme(?:\s+songs?|\s+music)?|themes|needle\s?drops?|songs?|music|tracks?|tunes?|hits|playlist|radio|mixtape)"
_SONGS = rf"\b(?:{_HEARD}|nothing|anything|something|everything|stuff|ones?|any|all)"
_PLAYED = r"\s+(?:(?:played|heard|used|featured|sung|that|which|are|is|were|was|plays?)\s+){0,3}"
_ARTICLE = r"(?:(?:the|an?|my|that)\s+)?"
_ITS_NAME = rf"\s+(?:the\s+)?(?:{_WORK}\s+)?{_ARTICLE}[\"“'‘]?$"
_FROM = re.compile(rf"{_SONGS}{_PLAYED}(?:from|in|of|on){_ITS_NAME}", re.I)
_FOR = re.compile(rf"{_SONGS}{_PLAYED}(?:for|to){_ITS_NAME}", re.I)
# "Songs from X" and "music like in X" leave little but a title to follow, so everyday words will do.
_OUT_OF = re.compile(rf"(?:{_SONGS}{_PLAYED}from|\blike\s+(?:in|from)){_ITS_NAME}", re.I)
_ENDS = re.compile(r"[\"”'’]?\s*(?:$|[,.;:!?\n)&+]|(?:and|or|but|for|to|with|without|please|no|not|when|while)\b)", re.I)
_AND_MORE = re.compile(r"\s*(?:&|and\b)", re.I)  # "songs from friends and family"
_WORK_BEFORE = re.compile(rf"(?:\bthe\s+)?\b{_WORK}\s+{_ARTICLE}[\"“'‘]?$", re.I)
_HEARD_AFTER = re.compile(rf"[\"”'’]?(?:['’]?s)?\s+(?:{_WORK}\s+)?(?:(?:battle|boss|menu|opening|ending)\s+)?{_HEARD}\b|\s+(?=(?:piano|lo-?fi|covers?|instrumentals?)\b)", re.I)
_MUSIC_AFTER = re.compile(r"\s+(?:music|playlist|radio|mixtape)\b", re.I)  # "high fidelity music" isn't about the film
_WORK_AFTER = re.compile(rf"[\"”'’!.]*\s+(?:{_WORK}|soundtracks?|scores?|ost|seasons? (?:\d+|one|two|three|finale))\b", re.I)
_TOLD = re.compile(rf"\s(?:{_WORK}|{_HEARD})$", re.I)
_THE = re.compile(r"\bthe\s+$", re.I)
_VIBE = re.compile(r"[\"”'’]?[\s-]*(?:vibes?|aesthetic|energy|core|type|style|inspired|coded|feel)\b", re.I)
_LIKE = re.compile(r"\b(?:like|similar to|reminds? (?:me|us) of|in the style of|inspired by)\s+(?:(?:i'?m|we'?re|you'?re|being|living)\s+in\s+)?"
                   rf"(?:(?:an?|the)\s+)?(?:(?:scene|ones|{_HEARD})\s+)?(?:(?:from|in|out of|of)\s+)?(?:the\s+)?(?:{_WORK}\s+)?[\"“'‘]?$", re.I)
_MADE = re.compile(r"\b(?:produced|written|co-?written|penned|made|composed|crafted|mixed|productions?|beats?)\s+(?:(?:and|or)\s+\w+\s+)?by\s+$", re.I)
_PRODUCED = re.compile(r"(?:['’]s)?[\s-]+(?:productions?|produced|beats?|co-?writes|penned|wrote|written)\b", re.I)
_TYPE_BEAT = re.compile(r"[\s-]+type[\s-]+beats?\b", re.I)
_JOINED = re.compile(r"\s*(?:,|&|\+|,?\s*\b(?:and|or)\b)\s*(?:the\s+)?", re.I)
# "Prince covers" and "songs by Max Martin" are names of collections, but the first is about an artist.
_BY_ARTIST = re.compile(r"(?:covers of|songs by) (?:the )?(.+?)(?: songs)?|(.+?) (?:covers|songs|hits|ballads|type beats?|"
                        r"songs (?:covered )?by other artists)", re.I)
_KNOWN = 200_000  # fans of an artist who is meant by "songs from Elvis", rather than the film
_BUILDS = re.compile(r"^\w+ that builds? (?!(?:up|to|and|slowly|gradually|in|into|with|over|then|for|or|but|please|until)\b)[a-z]", re.I)
_PLAYED = re.compile(r"\s+(?:and|with|over)\s+(?:an?\s+)?(?:\w+\s+)?(?:piano|guitar)\b", re.I)
_VOICES = re.compile(r"\b(?:(?:fe)?male|wom[ae]n'?s?|m[ae]n'?s?|girls?|boys?)\s+$", re.I)
_WITH = re.compile(r"\b(?:with|featuring|has|have|having|full of|lots of|plenty of|heavy on|driven by|that use|using)\s+(?:[\w-]+\s+){0,2}$", re.I)
_KIN = re.compile(r"\w+ (?:son|daughter)", re.I)  # "mother son road trip"
_LISTED = re.compile(r"\s+(?:songs?|music|tracks?|playlist|mix|hits|classics|anthems)\b|\s*$", re.I)
_TOKEN = re.compile(r"[\w&+$]+(?:['’]\w+)*")
# A child is a fan of the film, not of Madonna's "Frozen". Nor did anybody watch a song.
_FAN_OF = re.compile(r"\b(?:kids?|child|children|toddlers?|twins|(?:grand|step)?(?:daughter|son)s?|nieces?|nephews?|little (?:one|girl|boy|brother|sister)s?|students|class)"
                     r"(?:\s+[A-Z]\w+)?(?:['’]s|\s+(?:is|are))?\s+(?:(?:really|also|just|so|totally|absolutely|completely|both|all|only|currently)\s+)*"
                     r"(?:obsessed\s+with|into|loves?|adores?|crazy\s+about)\s+(?:the\s+(?:movie|film|show)\s+)?(?:the\s+)?$", re.I)
_WATCHED = re.compile(r"\b(?:watch(?:ed|ing)?|saw|seen|finished|binged)\s+(?:(?:the\s+)?(?:movie|film|show|series)\s+)?(?:the\s+)?$", re.I)
_IN_CONCERT = re.compile(r"\s+(?:live\b|in concert|at the|on tour|play\b)", re.I)
# Films and shows without a collection whose names are also a band or a song.
_UNLISTED = re.compile(r"\b(?:Zombies|Batman|Ghost|Brave|Soul|Lost|Cats|Cinderella|Godzilla|Sonic|Sesame Street|Outlander|The Office|"
                       r"(?:drake|DRAKE) (?:and|&|AND) (?:josh|JOSH)|Drake (?:and|&) Josh)\b")
_TITLED = re.compile(r"\b(?:with|has|have|having|containing|includ\w+)\s+(?:the\s+)?(?:words?\s+|names?\s+)?[\"“'‘]?([\w' ]{2,30}?)[\"”'’]?\s+in\s+(?:the|their|its)\s+(?:title|name)s?\b", re.I)


@dataclass(frozen=True)
class SongSet:
    name: str
    kind: str  # film, show, game, event, producer, sound or list
    songs: tuple[tuple[str, str], ...]  # title and artist


@lru_cache(maxsize=1)
def song_sets() -> list[tuple[list[str], SongSet]]:
    """Every collection with its names."""
    out: list[tuple[list[str], SongSet]] = []
    names, kind, songs = [], "", []
    source = files("remi_music") / "resources" / "collections.tsv"
    lines = source.read_text(encoding="utf-8").splitlines() if source.is_file() else []
    for line in [*lines, "@"]:
        first, _, second = line.partition("\t")
        if line.startswith("@"):
            if songs:
                out.append((names, SongSet(names[0], kind, tuple(songs))))
            names, kind, songs = first[1:].split("|"), second, []
        elif second:
            songs.append((first, second))
    return out


@lru_cache(maxsize=1)
def _table() -> Table[tuple[SongSet, str]]:
    """Collections by name, each with the small word a one-word name needs: "The Office" isn't "office"."""
    rows = []
    for names, found in reversed(song_sets()):  # the first collection with a name keeps it
        for name in names:
            words = _words(name)
            if found.kind == "sound" and "with" in words[1:-1] and " ".join(words[:words.index("with")]) in styles():
                words = words[words.index("with"):]  # "rock with strings" is rock too
            alone = len(words) == 2 and words[0] in SKIP
            rows.append((" ".join(words), (found, words[0] if alone else "")))
    return Table(rows)


@lru_cache(maxsize=1)
def by_name() -> dict[str, SongSet]:
    return {found.name: found for _, found in reversed(song_sets())}


def _words(text: str) -> list[str]:
    return [w for m in _TOKEN.finditer(text.lower()) for w in split(m[0].replace("’", "'"))]


def kind(name: str) -> str:
    return by_name()[name].kind


def scan(prompt: str, names: Names) -> tuple[list[Mention], list[tuple[int, int]]]:
    """The collections a request names, each with the words around it that say so ("the ... soundtrack").

    Also returns where other films and shows are named, whose words are no artist's: "Game of Thrones".
    """
    tokens = [(m.start(), m.end(), *_words(m[0])) for m in _TOKEN.finditer(prompt)]
    words = [word for *_, word in tokens]
    found, i = [], 0
    aside = [m.span() for m in _UNLISTED.finditer(prompt) if " " in m[0] or _seen(prompt, *m.span())]
    while i < len(tokens):
        hit = _table().at(words, i) if words[i] not in SKIP else None
        if hit:
            n, (songs, article) = hit
            more = _table().at(words, i + n - 1) if n > 1 else None
            if more and more[1][0] is songs:
                n += more[0] - 1  # "with strings" goes on in "with a string section"
            spelled = n > 1 or songs.kind == "sound" or prompt[tokens[i][0]].isupper() and _seen(prompt, *tokens[i][:2]) or f"{article} {words[i]}".strip() in _table().names
            if article and article != (words[i - 1:i] or [""])[0]:
                spelled = songs.kind == "sound" and _WITH.search(prompt, 0, tokens[i][0]) is not None  # "with lots of trumpet"
            place = tokens[i][0], tokens[i + n - 1][1]
            if spelled and (mention := _named(prompt, *place, songs, names, found[-1] if found else None)):
                found.append(mention)
                i += n - 1
            elif n > 1 and songs.kind in ORIGINS and prompt[place[0]].isupper() and tuple(words[i:i + n]) not in names.titles:
                aside.append(place)
        i += 1
    return found, aside


def _seen(prompt: str, lo: int, hi: int) -> str:
    """"loved" for a title that stands where somebody tells what their children love, "watched" for what they saw."""
    before = re.sub(r"(?:[A-Z][\w'’]+(?: [A-Z][\w'’]+)*\s*(?:,|and|&)\s+)+$", "", prompt[:lo])  # "Frozen and Moana"
    if _FAN_OF.search(before):
        return "loved"
    return "watched" if _WATCHED.search(before) and not _IN_CONCERT.match(prompt, hi) else ""


def _named(prompt: str, lo: int, hi: int, hit: SongSet, names: Names, last: Mention | None) -> Mention | None:
    """Whether the words around a name mean the collection. Many film titles are also ordinary words."""
    before, raw, after = prompt[:lo], prompt[lo:hi], prompt[hi:]
    joined = last and _JOINED.fullmatch(prompt[last.end:lo]) and kind(last.collection)
    if hit.kind in ORIGINS:
        found = _origin(prompt, lo, hi, hit, names)
        if not found and joined in ORIGINS and (len(split(raw)) > 1 or not explained(raw)):  # "songs from Star Wars and the hunger games"
            found = Mention(lo, hi, "", like=last.like, collection=hit.name)
        return found
    if hit.kind == "producer":
        made, told = _MADE.search(before), _PRODUCED.match(after)
        by = _BY_ARTIST.fullmatch(raw)
        artist = names.find(raw) is not None and not (made or told or joined == "producer")
        if artist or by and names.find(by[1] or by[2]) is not None:
            return None
        told = told or _TYPE_BEAT.match(after)
        lo, hi = made.start() if made else lo, hi + told.end() if told else hi
    elif hit.kind == "sound":
        if raw in styles() and not _WITH.search(before) or _VOICES.search(before) or _BUILDS.search(raw + after):
            return None  # "piano for studying", "female vocals only", "songs that build confidence"
        if hit.name == "a cappella" and _PLAYED.match(after):
            return None  # "just a voice and a piano"
    elif (len(raw.split()) == 1 or _KIN.fullmatch(raw)) and not _LISTED.match(after):
        return None
    return Mention(lo, hi, "", collection=hit.name, kept=hit.kind in KEPT)


def _origin(prompt: str, lo: int, hi: int, hit: SongSet, names: Names) -> Mention | None:
    """A film, show or game that a request takes its songs from or compares to."""
    before, raw, after = prompt[:lo], prompt[lo:hi], prompt[hi:]
    seen = _seen(prompt, lo, hi) if raw[:1].isupper() or not _common(raw, names) else ""
    if seen and not re.match(r"\s+(?:songs?|music)\b|\s+by\s", after):
        return Mention(lo, hi, "", like=seen == "watched", collection=hit.name)
    work, told, like = _WORK_BEFORE.search(before), _WORK_AFTER.match(after), bool(_LIKE.search(before))
    if not (work or told or _TOLD.search(raw)):
        plain, listed = raw == raw.lower(), len(split(raw)) > 1 and raw in topic_names() and raw not in phrases()
        everyday = plain and not listed and _common(raw, names)
        if names.find(raw) is None and not (everyday and _MUSIC_AFTER.match(after)):
            told = _HEARD_AFTER.match(after)
        if not (_only_a_title(before, raw, after, names) or told and listed):
            telling = told and re.match(r"(?!just\b)\S+\s\S", raw) and raw not in phrases() and raw not in styles()  # "top gun songs", not "just dance songs"
            if plain and explained(raw) and not telling:
                return None  # "music for the office"
            if not (told or names.find(raw) is None and (_FROM.search(before) or _FOR.search(before) and not everyday)):
                told = _VIBE.match(after)
                if not (told or like) or not _reads_as_title(prompt, raw, names):
                    return None
                like = True
    like = like or _VIBE.match(after, told.end() if told else 0) is not None  # "Scarface movie vibes"
    return Mention(work.start() if work else lo, hi + told.end() if told else hi, "", like=like, collection=hit.name)


def _only_a_title(before: str, raw: str, after: str, names: Names) -> bool:
    """Whether nothing but a title fits here, even in lower case: "songs from mean girls", or a request that is one."""
    artist, several = names.find(raw), len(split(raw)) > 1
    fans = names.atlas.artists[artist].fans if artist is not None else 0
    if artist is not None and not several and _THE.search(before) and names.atlas.artists[artist].name.startswith("The "):
        return False  # "songs from the cars"
    if _OUT_OF.search(before) and _ENDS.match(after):
        return (several or fans < _KNOWN) and (several or not explained(raw) or not _AND_MORE.match(after))
    if artist is not None or before.strip().lower() not in ("", "the", "a", "my") or after.strip(" .!?") or names.famous(before + raw):
        return False
    return raw not in phrases() and raw not in styles() if several else not _common(raw, names)


def _reads_as_title(prompt: str, raw: str, names: Names) -> bool:
    """Whether "X vibes" and "like X" can only mean the film: no artist or famous song has its name."""
    proper = raw[:1].isupper() and not prompt.istitle() and not prompt.isupper()
    telling = proper or len(split(raw)) > 1 or not _common(raw, names)
    return telling and names.find(raw) is None and not names.famous(raw)


def _common(raw: str, names: Names) -> bool:
    """Whether a name is made of words that many song titles have: "songs to begin again", "songs for the departed"."""
    return all(w in names.usual or explained(w) for w in split(raw))


def titled(prompt: str) -> tuple[list[str], str]:
    """"Songs with moon in the title": the words asked for, and the request without them."""
    words = [m[1].strip().lower() for m in _TITLED.finditer(prompt) if not re.match(r"an?\s", m[1], re.I)]
    return words, _TITLED.sub(" ", prompt) if words else prompt
