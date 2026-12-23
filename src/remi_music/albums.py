"""Albums people name in a request: "something like Rumours", "songs from Abbey Road", "folklore era Taylor".

`resources/albums.tsv` holds them as plain text. Many titles are also songs, years or ordinary words, so one
only counts next to its artist, next to a word like "album", or where nothing else fits.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from . import songsets
from .names import Mention, Names, tokens
from .songsets import AND, LIKE, TOKEN, VIBE, SongSet
from .wording import SKIP, STOP, phrases, split, styles, topic_names

_ALBUM = r"(?:albums?|records?|lp|ep|mixtape)"
_QUOTE = "[\"“'‘]?"
_CALLED = re.compile(rf"\b(?:the\s+)?{_ALBUM}\s+(?:(?:called|named|titled)\s+)?{_QUOTE}$", re.I)
_IS_ALBUM = re.compile(rf"[\"”'’]?,?\s+(?:the\s+|an?\s+)?{_ALBUM}\b", re.I)
_ERA = re.compile(r"[\"”'’]?[\s-]+(?:era|days|phase)\b", re.I)
_OFF = re.compile(r"\b(?:songs?|tracks?|music|tunes?|cuts|hits|\w+thing|stuff|ones?|any|all)\s+"
                  r"(?:that\s+(?:are|is)\s+)?(?P<out>from|off(?:\s+of)?|on)\s+(?:the\s+)?"
                  rf"(?:{_ALBUM}\s+)?{_QUOTE}$", re.I)
_PLAY = re.compile(rf"\s*(?:(?:please\s+)?(?:play|put on)\s+(?:(?:me|us|some)\s+)?)?{_QUOTE}", re.I)
_WHOSE = re.compile(r"(?P<own>['’]s?)?(?:\s+(?:in|from|during)\s+(?:her|his|their)\b)?"
                    rf"(?:\s+(?:the\s+)?{_ALBUM})?\s*[,:–—-]?\s*{_QUOTE}$", re.I)
_BY = re.compile(rf"[\"”'’]?(?:[\s-]+(?:the\s+)?(?:{_ALBUM}|era))?(?:\s*[,(–—-]\s*|\s+)(?P<by>by\s+)?", re.I)
_THEIRS = re.compile(r"\b(?:his|her|their)\s+$", re.I)
_BY_OTHERS = re.compile(r"[\"”'’]?\s+by\s", re.I)
_FEELS = re.compile(r"\bfe(?:els?|eling|lt)\s+like\b[^,.;]*$", re.I)
_JUST_ALBUM = re.compile(rf"(?:the\s+)?{_ALBUM}", re.I)
_MARKS_BEFORE, _MARKS_AFTER = re.compile(r"[(….]*$"), re.compile(r"(?:[)…!?.]+(?=\s|$))?")
_LONGEST_TITLE, _LONGEST_NAME = 12, 5
_WELL_KNOWN = 0.6
_STAR = 5_000_000


@dataclass(frozen=True)
class _Title:
    """A stretch of a request that is the title of albums."""

    start: int
    end: int
    albums: Sequence[SongSet]


def scan(prompt: str, named: Sequence[Mention], names: Names) -> list[Mention]:
    """The albums a request names, with the words around them. `named` are its artists and songs."""
    spots = [(m.start(), m.end(), word) for m in TOKEN.finditer(prompt) for word in tokens(m[0])[:1]]
    words, found, i = [word for *_, word in spots], [], 0
    last: _Title | None = None
    wanted = {m.artist for m in named if m.artist is not None and not m.title}
    while i < len(spots):
        for n in range(min(_LONGEST_TITLE, len(spots) - i), 0, -1):
            same = songsets.albums().get(tuple(words[i:i + n]), ())
            same = [album for album in same if names.find(album.songs[0][1]) is not None]
            if not same:
                theirs = songsets.albums().get(("the", *words[i:i + n]), ())
                same = [album for album in theirs if names.find(album.songs[0][1]) in wanted]
            if not same:
                continue
            title = _Title(_MARKS_BEFORE.search(prompt[:spots[i][0]]).start(),
                           _MARKS_AFTER.match(prompt, spots[i + n - 1][1]).end(), same)
            mention = _album(prompt, title, named, names, last) or found and _next(prompt, found[-1], title)
            if mention:
                found += [first] if last and (first := _before(prompt, last, mention)) else []
                found.append(mention)
            last = None if mention else title
            i += n - 1
            break
        i += 1
    return found


def _album(prompt: str, title: _Title, named: Sequence[Mention], names: Names,
           last: _Title | None = None) -> Mention | None:
    """The album meant by a title, if the words around it leave no doubt that one is. `last` is the title
    before it, which may be an album by the same artist: "Rumours and Tusk by Fleetwood Mac"."""
    lo, hi = title.start, title.end
    over = [m for m in named if m.start <= lo and hi <= m.end and m.end - m.start > hi - lo]
    if not all(m.title for m in over):
        return None
    before, raw, after = prompt[:lo], prompt[lo:hi], prompt[hi:]
    called, is_album, era = _CALLED.search(before), _IS_ALBUM.match(after), _ERA.match(after)
    off, vibe = _OFF.search(before), VIBE.match(after)
    said = bool(called or is_album or era or off)
    after_it = hi + max(m.end() if m else 0 for m in (is_album, era))
    first = min(called.start() if called else lo, off.start("out") if off else lo)
    singers = [names.find(album.songs[0][1]) for album in title.albums]

    def mention(album: SongSet, start: int, end: int) -> Mention:
        start = min(start, first)
        like = LIKE.search(prompt[:start]) and not _FEELS.search(prompt[:start]) or VIBE.match(prompt, end)
        return Mention(start, end, "", like=bool(like), collection=album.name)

    def follows(singer: int) -> bool:
        """Whether the title before this one can only be an album by the same artist."""
        name = prompt[last.start:last.end] if last and AND.fullmatch(prompt[last.end:lo]) else ""
        same = any(names.find(x.songs[0][1]) == singer for x in last.albums) if name else False
        return same and names.song(name, singer) is None

    for album, singer in zip(title.albums, singers, strict=True):
        start, end, tied = _beside(prompt, lo, hi, singer, names)
        surely = names.song(raw, singer) is None and (tied or not _plain(raw, singer, names))
        if (start, end) != (lo, hi) and (said or vibe or surely or follows(singer)):
            return mention(album, start, max(end, after_it))
    as_song = any(m.title and m.artist in singers and m.start < hi and lo < m.end for m in named)
    if over or as_song and not said or _JUST_ALBUM.fullmatch(raw) or _BY_OTHERS.match(after):
        return None
    wanted = {m.artist for m in named if m.artist is not None and not m.title}
    k = next((k for k, singer in enumerate(singers) if singer in wanted), 0)
    if wanted and singers[k] not in wanted and not called and (era or _THEIRS.search(before)):
        return None
    alone = _PLAY.fullmatch(before) and not after.strip(" .!?\"”'’")
    told = said or vibe or alone or LIKE.search(before) and not _FEELS.search(before)
    if not told or not called and _plain(raw, singers[k], names):
        return None
    if singers[k] in wanted or called or is_album or _only_an_album(prompt, title, singers[k], names):
        return mention(title.albums[k], lo, after_it)
    return None


def _next(prompt: str, last: Mention, title: _Title) -> Mention | None:
    """One more album by the artist of the last: "Rumours and Tusk"."""
    if AND.fullmatch(prompt[last.end:title.start]):
        artist = songsets.by_name()[last.collection].songs[0][1]
        for album in title.albums:
            if album.songs[0][1] == artist:
                return Mention(title.start, title.end, "", like=last.like, collection=album.name)
    return None


def _before(prompt: str, title: _Title, found: Mention) -> Mention | None:
    """The first of two albums by one artist: "Rumours and Tusk by Fleetwood Mac"."""
    joined = AND.fullmatch(prompt[title.end:found.start])
    artist = songsets.by_name()[found.collection].songs[0][1]
    album = next((x for x in title.albums if joined and x.songs[0][1] == artist), None)
    return Mention(title.start, title.end, "", like=found.like, collection=album.name) if album else None


def _beside(prompt: str, lo: int, hi: int, singer: int, names: Names) -> tuple[int, int, bool]:
    """Where an album stands with its artist, and whether a small word ties them: "Joni Mitchell's Blue"."""
    whose, by = _WHOSE.search(prompt[:lo]), _BY.match(prompt, hi)
    spots = [m.span() for m in TOKEN.finditer(prompt[:whose.start()])][-_LONGEST_NAME:]
    for start, _ in spots:
        if names.find(prompt[start:spots[-1][1]]) == singer:
            return start, hi, bool(whose["own"])
    spots = [m.span() for m in TOKEN.finditer(prompt, by.end())][:_LONGEST_NAME] if by else []
    for _, end in reversed(spots if spots and spots[0][0] == by.end() else []):
        if names.find(prompt[by.end():end]) == singer:
            return lo, end + (prompt[end:end + 1] == ")"), bool(by["by"])
    return lo, hi, False


def _only_an_album(prompt: str, title: _Title, singer: int, names: Names) -> bool:
    """Whether a name on its own can only mean the album: no year, artist, known song or everyday words."""
    raw = prompt[title.start:title.end]
    song = names.song(raw)
    known = song is not None and names.atlas.pop[song] >= _WELL_KNOWN and names.atlas.owner[song] != singer
    if known or raw.isdigit() or names.find(raw) is not None or raw in phrases() or raw in styles():
        return False
    words = split(raw)
    if any(w in styles() for w in words) or raw.lower() in topic_names().names and not _star(singer, names):
        return False
    inside = prompt[:title.start].strip() or re.search(r"\s[A-Z]", raw)
    proper = raw[:1].isupper() and inside and not prompt.istitle() and not prompt.isupper()
    return bool(proper) or not _plain(raw.lower(), singer, names)


def _plain(raw: str, singer: int, names: Names) -> bool:
    """Whether a name in lower case reads as plain words: "blue", "after hours", "the last"."""
    words, star = split(raw), _star(singer, names)
    return raw == raw.lower() and len(words) < 4 and all(
        len(w) < 4 or w.isdigit() or w in STOP or w in SKIP or w in names.frequent or w in phrases()
        or w in styles() or w in topic_names() and not star for w in words)


def _star(singer: int, names: Names) -> bool:
    return names.atlas.artists[singer].fans >= _STAR
