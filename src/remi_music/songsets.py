"""Songs people ask for by where they know them from: films, games, producers, instruments, famous lists.

`resources/collections.tsv` holds them as plain text, so a wrong song is a one-line fix: a line
`@names<TAB>kind`, then one `title<TAB>artist` per line with the most fitting songs first. Albums are in
`resources/albums.tsv`, one per line, and `albums.py` finds them in a request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

from .names import Mention, Names, tokens
from .wording import SKIP, Table, explained, holds, phrases, roots, split, styles, topic_names

ORIGINS = frozenset({"film", "show", "game"})
WORKS = ORIGINS | {"album"}
DUETS = "duets"
KEPT = frozenset({"event"})
_WORK = (r"(?:movies?|films?|trilogy|franchise|saga|(?:tv\s+)?(?:shows?|series)|sitcom|musical|(?:video\s+)?games?|anime|"
         r"k-?dramas?|cartoon)")
_HEARD = r"(?:soundtracks?|scores?|ost|theme(?:\s+songs?|\s+music)?|themes|needle\s?drops?|songs?|music|tracks?|tunes?|hits|playlist|radio|mixtape)"
_SONGS = rf"\b(?:{_HEARD}|nothing|anything|something|everything|stuff|ones?|any|all)"
_PLAYED = r"\s+(?:(?:played|heard|used|featured|sung|that|which|are|is|were|was|plays?)\s+){0,3}"
_ARTICLE = r"(?:(?:the|an?|that)\s+)?"
_ITS_NAME = rf"\s+(?:the\s+)?(?:{_WORK}\s+)?{_ARTICLE}[\"“'‘]?$"
_FROM = re.compile(rf"{_SONGS}{_PLAYED}(?:from|in|of|on){_ITS_NAME}", re.I)
_FOR = re.compile(rf"{_SONGS}{_PLAYED}(?:for|to){_ITS_NAME}", re.I)
_OUT_OF = re.compile(rf"(?:{_SONGS}{_PLAYED}from|\b(?:like|used|featured)\s+(?:in|from)){_ITS_NAME}", re.I)
_PLAYED_IN = re.compile(rf"{_SONGS}\s+(?:that\s+)?(?:plays?|played|heard)\s+in{_ITS_NAME}", re.I)
_YEAR_AFTER = re.compile(r"\s+\(?(?:19|20)\d\d\b\)?(?!['’]?s)")
_ENDS = re.compile(r"[\"”'’]?\s*(?:$|[,.;:!?\n)&+]|(?:and|or|but|for|to|with|without|please|no|not|when|while)\b)", re.I)
_AND_MORE = re.compile(r"\s*(?:&|and\b)", re.I)
_WORK_BEFORE = re.compile(rf"(?:\bthe\s+)?\b(?:{_WORK}|(?:original |whole )?cast (?:of|from))\s+{_ARTICLE}[\"“'‘]?$", re.I)
_HEARD_AFTER = re.compile(rf"[\"”'’]?(?:['’]?s)?\s+(?:{_WORK}\s+)?(?:(?:battle|boss|menu|opening|ending)\s+)?{_HEARD}\b|\s+(?=(?:piano|lo-?fi|covers?|instrumentals?)\b)", re.I)
_MUSIC_AFTER = re.compile(r"\s+(?:music|playlist|radio|mixtape)\b", re.I)
_WORK_AFTER = re.compile(rf"[\"”'’!.]*\s+(?:{_WORK}|(?:original |broadway )?cast(?: (?:recording|album))?|soundtracks?|scores?|ost|themes?|seasons? (?:\d+|one|two|three|finale))\b", re.I)
_TOLD = re.compile(rf"\s(?:{_WORK}|{_HEARD})$", re.I)
_THE = re.compile(r"\bthe\s+$", re.I)
_BY = re.compile(r"\bby\s+(?:the\s+)?$", re.I)
_AN_ARTICLE = re.compile(r"(?:the|an?)\s+", re.I)
VIBE = re.compile(r"[\"”'’]?[\s-]*(?:vibes?|aesthetic|energy|core|type|style|inspired|coded|feel)\b", re.I)
LIKE = re.compile(r"\b(?:like|similar to|reminds? (?:me|us) of|in the style of|inspired by)\s+(?:(?:i'?m|we'?re|you'?re|being|living)\s+in\s+)?"
                   rf"(?:(?:an?|the)\s+)?(?:(?:scene|ones|{_HEARD})\s+)?(?:(?:from|in|out of|of)\s+)?(?:the\s+)?(?:{_WORK}\s+)?[\"“'‘]?$", re.I)
_MADE = re.compile(r"\b(?:produced|written|co-?written|penned|made|composed|crafted|mixed|productions?|beats?)\s+(?:(?:and|or)\s+\w+\s+)?by\s+$", re.I)
_PRODUCED = re.compile(r"(?:['’]s)?[\s-]+(?:productions?|produced|beats?|co-?writes|penned|wrote|written)\b", re.I)
_TYPE_BEAT = re.compile(r"[\s-]+type[\s-]+beats?\b", re.I)
AND = re.compile(r"\s*(?:,|&|\+|,?\s*\b(?:and|or)\b)\s*(?:the\s+)?", re.I)
_BY_ARTIST = re.compile(r"(?:covers of|songs by) (?:the )?(.+?)(?: songs)?|(.+?) (?:covers|songs|hits|ballads|type beats?|"
                        r"songs (?:covered )?by other artists)", re.I)
_HEARD_OF = 30_000
_KNOWN = 200_000
_BUILDS = re.compile(r"^\w+ that builds? (?!(?:up|to|and|slowly|gradually|in|into|with|over|then|for|or|but|please|until)\b)[a-z]", re.I)
_ACCOMPANIED = re.compile(r"\s+(?:and|with|over)\s+(?:an?\s+)?(?:\w+\s+)?(?:piano|guitar)\b", re.I)
_VOICES = re.compile(r"\b(?:(?:fe)?male|wom[ae]n'?s?|m[ae]n'?s?|girls?|boys?)\s+$", re.I)
_OURS = re.compile(r"\b(?:my|our)\s+$", re.I)
_WITH = re.compile(r"\b(?:with|featuring|has|have|having|full of|lots of|plenty of|heavy on|driven by|that use|using)\s+(?:[\w-]+\s+){0,2}$", re.I)
_KIN = re.compile(r"\w+ (?:son|daughter)", re.I)
_LISTED = re.compile(r"\s+(?:songs?|music|tracks?|playlist|mix|hits|classics|anthems)\b|\s*$", re.I)
TOKEN = re.compile(r"[\w&+$]+(?:['’]\w+)*")
_FAN_OF = re.compile(r"\b(?:kids?|child|children|toddlers?|twins|(?:grand|step)?(?:daughter|son)s?|nieces?|nephews?|little (?:one|girl|boy|brother|sister)s?|students|class)"
                     r"(?:\s+[A-Z]\w+)?(?:['’]s|\s+(?:is|are))?\s+(?:(?:really|also|just|so|totally|absolutely|completely|both|all|only|currently)\s+)*"
                     r"(?:obsessed\s+with|into|loves?|adores?|crazy\s+about)\s+(?:the\s+(?:movie|film|show)\s+)?(?:the\s+)?$", re.I)
_WATCHED = re.compile(r"\b(?:watch(?:ed|ing)?|saw|seen|finished|binged)\s+(?:(?:the\s+)?(?:movie|film|show|series)\s+)?(?:the\s+)?$", re.I)
_SEEN_WORDS = ("into", "obsess", "love", "adore", "crazy", "watch", "saw", "seen", "finished", "binged")
_IN_CONCERT = re.compile(r"\s+(?:live\b|in concert|at the|on tour|play\b)", re.I)
_UNLISTED = re.compile(r"\b(?:Zombies|Batman|Ghost|Brave|Soul|Lost|Cats|Cinderella|Godzilla|Sonic|Sesame Street|Outlander|The Office)\b")
_TITLED = re.compile(r"\b(?:with|has|have|having|containing|includ\w+)\s+(?:the\s+)?(?:words?\s+|names?\s+)?[\"“'‘]?([\w' ]{2,30}?)[\"”'’]?\s+in\s+(?:the|their|its)\s+(?:title|name)s?\b", re.I)


@dataclass(frozen=True)
class SongSet:
    """A collection of songs, each a title and an artist. `kind` is film, show, game, album, event, producer,
    sound, list, or take for one that only `Facets.take` asks for."""

    name: str
    kind: str
    songs: tuple[tuple[str, str], ...]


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
    listed = [(names, found) for names, found in song_sets() if found.kind != "take"]
    rows, plain = [], {name for names, _ in listed for name in names}
    for names, found in reversed(listed):
        for name in names:
            words = _words(name)
            short = re.sub(r":? (?:the musical|(?:the )?(?:movie|film))$", "", name)
            if found.kind in ORIGINS and short not in plain and short not in phrases() and short not in styles():
                rows.append((" ".join(_words(short)), (found, "from")))
            if found.kind == "sound" and "with" in words[1:-1] and " ".join(words[:words.index("with")]) in styles():
                words = words[words.index("with"):]
            alone = len(words) == 2 and words[0] in SKIP
            rows.append((" ".join(words), (found, words[0] if alone else "")))
    return Table(rows)


@lru_cache(maxsize=1)
def albums() -> dict[tuple[str, ...], list[SongSet]]:
    """Albums by the words of their titles, the best known first where several share one."""
    source, out = files("remi_music") / "resources" / "albums.tsv", {}
    for line in source.read_text(encoding="utf-8").splitlines() if source.is_file() else ():
        if not line.startswith("#"):
            names, artist, songs = line.split("\t")
            titles = names.split("|")
            found = SongSet(f"{titles[0]} by {artist}", "album", tuple((song, artist) for song in songs.split("; ")))
            for words in dict.fromkeys(map(tokens, titles)):
                for key in {words, words[1:] if words[:1] == ("the",) and len(words) > 3 else words} - {()}:
                    out.setdefault(key, []).append(found)
    return out


@lru_cache(maxsize=1)
def by_name() -> dict[str, SongSet]:
    return {found.name: found for same in albums().values() for found in same} | {
        found.name: found for _, found in reversed(song_sets())}


def _words(text: str) -> list[str]:
    return [w for m in TOKEN.finditer(text.lower()) for w in split(m[0].replace("’", "'"))]


def known(name: str) -> bool:
    return " ".join(_words(name)) in _table().names


def kind(name: str) -> str:
    return by_name()[name].kind


def scan(prompt: str, names: Names) -> tuple[list[Mention], list[tuple[int, int]]]:
    """The collections a request names, each with the words around it that say so ("the ... soundtrack").

    Also returns where other films and shows are named, whose words are no artist's: "Game of Thrones".
    """
    tokens = [(m.start(), m.end(), *_words(m[0])) for m in TOKEN.finditer(prompt)]
    words = [word for *_, word in tokens]
    found, i = [], 0
    aside = [m.span() for m in _UNLISTED.finditer(prompt) if " " in m[0] or _seen(prompt, *m.span())]
    while i < len(tokens):
        hit = _table().at(words, i) if words[i] not in SKIP else None
        if hit:
            n, (songs, article) = hit
            more = _table().at(words, i + n - 1) if n > 1 else None
            if more and more[1][0] is songs:
                n += more[0] - 1
            spelled = n > 1 or songs.kind == "sound" or article == "from" or prompt[tokens[i][0]].isupper() and _seen(prompt, *tokens[i][:2]) or f"{article} {words[i]}".strip() in _table().names
            if article and article != (words[i - 1:i] or [""])[0]:
                spelled = songs.kind == "sound" and _WITH.search(prompt, 0, tokens[i][0]) is not None
            place = tokens[i][0], tokens[i + n - 1][1]
            if spelled and (mention := _named(prompt, *place, songs, names, found[-1] if found else None)):
                found += [*_named_before(prompt, mention, found), mention]
                i += n - 1
            elif n > 1 and article != "from" and songs.kind in ORIGINS and prompt[place[0]].isupper() and tuple(words[i:i + n]) not in names.titles and names.find(prompt[slice(*place)]) is None:
                aside.append(place)
        i += 1
    return found, aside


def _named_before(prompt: str, found: Mention, others: list[Mention]) -> list[Mention]:
    """The film in front of another one: "Moana and Frozen songs"."""
    joined = re.search(rf"{AND.pattern}$", prompt[:found.start], re.I) if kind(found.collection) in ORIGINS else None
    tokens = [m.span() for m in TOKEN.finditer(prompt[:joined.start()])][-5:] if joined else []
    for lo, hi in [(lo, tokens[-1][1]) for lo, _ in tokens]:
        raw = prompt[lo:hi]
        hit = _table().at(words := _words(raw), 0)
        if hit and hit[0] == len(words) and hit[1][0].kind in ORIGINS and not _everyday(raw) and not any(m.end > lo for m in others):
            first = Mention(lo, hi, "", like=found.like, collection=hit[1][0].name)
            return [*_named_before(prompt, first, others), first]
    return []


def _seen(prompt: str, lo: int, hi: int) -> str:
    """"loved" for a title that stands where somebody tells what their children love, "watched" for what they saw."""
    before = prompt[max(0, lo - 150):lo]
    if not holds(before, _SEEN_WORDS):
        return ""
    before = re.sub(r"(?:(?:[A-Z][\w'’]+(?: [A-Z][\w'’]+)*|[a-z]+)\s*(?:,|and|&)\s+)+$", "", before)
    if _FAN_OF.search(before):
        return "loved"
    return "watched" if _WATCHED.search(before) and not _IN_CONCERT.match(prompt, hi) else ""


def _named(prompt: str, lo: int, hi: int, hit: SongSet, names: Names, last: Mention | None) -> Mention | None:
    """Whether the words around a name mean the collection. Many film titles are also ordinary words."""
    before, raw, after = prompt[:lo], prompt[lo:hi], prompt[hi:]
    joined = last and AND.fullmatch(prompt[last.end:lo]) and kind(last.collection)
    if hit.kind != "producer" and _performs(before, raw, names):
        return None
    if hit.kind in ORIGINS:
        found = _origin(prompt, lo, hi, hit, names)
        if not found and joined in ORIGINS and (len(split(raw)) > 1 or raw not in phrases() and raw not in styles()):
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
        if raw in styles() and not _WITH.search(before) or _VOICES.search(before) or _OURS.search(before) or _BUILDS.search(raw + after):
            return None
        if hit.name == "a cappella" and _ACCOMPANIED.match(after):
            return None
    elif (len(raw.split()) == 1 or _KIN.fullmatch(raw)) and not _LISTED.match(after):
        return None
    return Mention(lo, hi, "", collection=hit.name, kept=hit.kind in KEPT)


def _performs(before: str, raw: str, names: Names) -> bool:
    """Whether the words are whose songs a request wants: "songs by The Whispers", "by demon hunter"."""
    the = _THE.search(before)
    if names.find(before[the.start():].lstrip() + raw if the else raw) is None:
        return False
    titled = before.endswith("The ") and raw[:1].isupper() and not _FROM.search(before)
    return titled or _BY.search(before) is not None


def _origin(prompt: str, lo: int, hi: int, hit: SongSet, names: Names) -> Mention | None:
    """A film, show or game that a request takes its songs from or compares to."""
    before, raw, after = prompt[:lo], prompt[lo:hi], prompt[hi:]
    seen = _seen(prompt, lo, hi) if raw[:1].isupper() or not _everyday(raw) and _artist(raw, names) is None else ""
    if seen and not re.match(r"\s+(?:songs?|music)\b|\s+by\s", after):
        return Mention(lo, hi, "", like=seen == "watched", collection=hit.name)
    work, told, like = _WORK_BEFORE.search(before), _WORK_AFTER.match(after), bool(LIKE.search(before))
    told = told or _OUT_OF.search(before) and _YEAR_AFTER.match(after)
    if not (work or told or _TOLD.search(raw)):
        plain, listed = raw == raw.lower(), len(split(raw)) > 1 and raw in topic_names() and raw not in phrases()
        everyday = plain and not listed and _common(raw, names)
        if _artist(raw, names) is None and not (everyday and _MUSIC_AFTER.match(after)):
            told = _HEARD_AFTER.match(after)
        if not (_only_a_title(before, raw, after, names) or told and listed):
            telling = told and re.match(r"(?!just\b)\S+\s\S", raw) and raw not in phrases() and raw not in styles()
            if plain and explained(raw) and not telling:
                return None
            if not (told or _artist(raw, names) is None and (_FROM.search(before) or _FOR.search(before) and not everyday)):
                told = VIBE.match(after)
                if not (told or like) or not _reads_as_title(prompt, raw, names):
                    return None
                like = True
    like = like or VIBE.match(after, told.end() if told else 0) is not None
    return Mention(work.start() if work else lo, hi + told.end() if told else hi, "", like=like, collection=hit.name)


def _only_a_title(before: str, raw: str, after: str, names: Names) -> bool:
    """Whether nothing but a title fits here, even in lower case: "songs from mean girls", or a request that is one."""
    artist, several = _artist(raw, names), len(split(raw)) > 1
    fans = names.atlas.artists[artist].fans if artist is not None else 0
    if artist is not None and not several and _THE.search(before) and names.atlas.artists[artist].name.startswith("The "):
        return False
    if (_OUT_OF.search(before) or not explained(raw) and _PLAYED_IN.search(before)) and _ENDS.match(after):
        return (several or fans < _KNOWN) and (several or not explained(raw) or not _AND_MORE.match(after) or _is_film(after))
    if artist is not None or before.strip().lower() not in ("", "the", "a", "my") or after.strip(" .!?") or names.famous(before + raw):
        return False
    return raw not in phrases() and raw not in styles() if several else not _common(raw, names)


def _artist(raw: str, names: Names) -> int | None:
    """The artist with a film's name, unless hardly anybody knows them: "bond songs" are about the spy."""
    artist = names.find(raw)
    return artist if artist is not None and names.atlas.artists[artist].fans >= _HEARD_OF else None


def _is_film(after: str) -> bool:
    """Whether a list goes on with another film: "songs from cars and coco", but not "friends and family"."""
    more = AND.match(after)
    hit = _table().at(_words(after[more.end():more.end() + 60]), 0) if more else None
    return bool(hit and hit[1][0].kind in ORIGINS)


def outweighed(prompt: str, found: Mention, named: list[Mention], names: Names) -> bool:
    """Whether an artist or a song is meant by words that also name a collection: "Halo by Beyoncé",
    "Pearl Jam songs", "songs like Barbie Girl"."""
    for m in named:
        if m.end <= found.start or found.end <= m.start or m.name.lower() == found.collection:
            continue
        before = m.start < found.start and not _AN_ARTICLE.fullmatch(prompt[m.start:found.start])
        longer = before or m.start <= found.start and m.end > found.end
        if longer or m.song is not None and m.credited:
            return not _OUT_OF.search(prompt[:m.start])
        if found.like and m.song is not None and m.end >= found.end and names.atlas.pop[m.song] > .6:
            return True
    return False


def _everyday(raw: str) -> bool:
    """Whether a word says something about music besides being a title. "Trolls" is only a word for a topic."""
    topic = topic_names().at(split(raw), 0)
    return raw in phrases() or raw in styles() or bool(topic and raw in roots(topic[1]))


def _reads_as_title(prompt: str, raw: str, names: Names) -> bool:
    """Whether "X vibes" and "like X" can only mean the film: no artist or famous song has its name."""
    proper = raw[:1].isupper() and not prompt.istitle() and not prompt.isupper()
    telling = proper or len(split(raw)) > 1 or not _common(raw, names)
    return telling and _artist(raw, names) is None and not names.famous(raw)


def _common(raw: str, names: Names) -> bool:
    """Whether a name is made of words that many song titles have: "songs to begin again", "songs for the departed"."""
    return all(w in names.usual or explained(w) for w in split(raw))


def titled(prompt: str) -> tuple[list[str], str]:
    """"Songs with moon in the title": the words asked for, and the request without them."""
    words = [m[1].strip().lower() for m in _TITLED.finditer(prompt) if not re.match(r"an?\s", m[1], re.I)]
    return words, _TITLED.sub(" ", prompt) if words else prompt
