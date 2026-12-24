"""Say a request the way the reader expects it: "orbital's halcyon" as "halcyon by Orbital"."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from . import songsets, vocab
from .names import Names, tokens
from .wording import phrases, styles

_WORDS = r"[\w.&$!-]+(?:['’][\w]+)?"
_OWNED = re.compile(rf"(?<![\w'’])((?:[\w.&$!-]+ ){{0,3}}[\w.&$!-]+)['’]s ((?:{_WORDS} ?){{1,8}})")
_LIKE = re.compile(rf"\b(?:like|similar to|start(?:s|ing)? with|around|based on|inspired by)\s+((?:{_WORDS} ?){{2,10}})", re.I)
_QUOTED = re.compile(r"(?<![\w'’])((?:[\w.&$!-]+ ){0,3}[\w.&$!-]+)['’]s? [\"“‘]([^\"“”‘’]{2,60}?)[,.]?[\"”’]")
_THEIRS = re.compile(r"(?:\b(?:in|around|within|inside|near|from|with)\s+)?(?<![\w'’])((?:[\w.&$!-]+ ){0,3}[\w.&$!-]+)['’]s? ((?:[\w,-]+ ){0,4}?)"
                     r"(?:world|lane|orbit|universe|wheelhouse|mou?ld|vein|territory|sound|style|spirit|footsteps|realm|zone|corner|neighbou?rhood)\b(?! of)")
_SUCH_AS = re.compile(r"(?<!\bi )(?<!\bwe )(?<!\byou )(?<!n['’]t )(?<!\bto )\b(?:think|maybe|say|such as|something near|[àa] la|channel(?:l?ing)?|echoing|akin to|reminiscent of|shades of|nods? to|"
                      r"in the (?:orbit|lane|world|mou?ld|neighbou?rhood|zone|realm|footsteps) of|orbiting|adjacent to|next to|near)\s+"
                      r"((?:[\w.&$!()-]+ ?){1,4})")
_AFTER_LIKE = re.compile(r"\b(?:like|similar to|start(?:s|ing)? with|around)\s+(?:\w+\s+){0,3}$", re.I)
_NOT_A_TITLE = frozenset("""sound sounds style vibe vibes world music songs song stuff era side lane feel energy work catalog albums album
    best greatest biggest early late later older newer first last softer harder darker sadder slower faster more most kind type brand
    own whole entire deep cuts hits classics ballads anthems tracks records production approach voice vocals beats flow""".split())
_SONG_KINDS = re.compile(r"(?:features?|feats?|covers?|remix(?:es)?|duets?|collab(?:oration)?s?|instrumentals?|ballads?|skits?|interludes?|intros?|outros?|"
                         r"singles?|hits|bangers|anthems|lyrics|vocals?|words|singing|rapping|screaming|drums|guitars?|bass|drops?|ads?|filler|"
                         r"repeats?|duplicates?|live|acoustic|explicit|clean|christmas|holiday|slow|fast|sad|happy|new|old|more|less|one|ones)")
_NO = re.compile(r"\b(?:no|without|skip|skipping|avoid|avoiding|minus|except(?: for)?|not|leave out|leaving out)\s+(?:any\s+|the\s+)?"
                 r"((?:[\w.&$!-]+ ?){1,4}?)(?:\s+(?:songs?|tracks?|stuff|music|hits))?(?=\s*(?:$|[,.;!?]|\b(?:or|and|please|at all)\b))", re.I)
_NO_HITS = re.compile(r"\b(?:no|without|skip(?:ping)?|avoid(?:ing)?|minus|except|not|leav(?:e|ing) out|aren['’]?t|isn['’]?t|nothing|none of|instead of|"
                      r"beyond|other than|past|stay(?:ing)? away from|steer(?:ing)? clear of)\b[^,.;!?]{0,30}?"
                      r"\b(?:hits|singles|overplayed|obvious|radio|famous|mainstream|well[\s-]known|popular|viral)\b", re.I)
_LISTED = re.compile(r"\b(?:no|without|skip(?:ping)?|avoid(?:ing)?|minus|except|not|leav(?:e|ing) out|aren['’]?t|isn['’]?t|nothing)\b[^.;!?]*?\b(?:or|nor)\s+$", re.I)
_FULL_OF = re.compile(r"\b([a-z]+)-(?:heavy|laden)\b", re.I)


def plainly(text: str, names: Names) -> str:
    text = _FULL_OF.sub(lambda m: m[0] if songsets.known(m[0]) or m[0].lower() in styles() else m[1], text)
    text = _SUCH_AS.sub(lambda m: _such_as(m, names), text)
    text = _QUOTED.sub(lambda m: _quoted(m, names), text)
    text = _THEIRS.sub(lambda m: _theirs(m, names), text)
    text = _OWNED.sub(lambda m: _owned(m, names), text)
    return _LIKE.sub(lambda m: m[0][:m.start(1) - m.start()] + _song_then_artist(m[1], names), text)


def _such_as(m: re.Match, names: Names) -> str:
    words = m[1].split()
    for n in range(len(words), 0, -1):
        said = " ".join(words[:n]).rstrip(".,!?")
        if names.find(re.sub(r"['’]s$", "", said)) is not None and (n > 1 or said[:1].isupper()):
            return f"like {m[1]}"
    return m[0]


def _theirs(m: re.Match, names: Names) -> str:
    owner = m[1].split()
    for at in range(len(owner)):
        artist = names.find(" ".join(owner[at:]))
        if artist is not None:
            lead = m[0][:m.start(1) - m.start()] if at else ""
            return f"{lead}{' '.join(owner[:at])} {m[2]}like {names.atlas.artists[artist].name}".strip()
    return m[0]


def _quoted(m: re.Match, names: Names) -> str:
    owner = m[1].split()
    for at in range(len(owner)):
        artist = names.find(" ".join(owner[at:]))
        if artist is not None:
            return f"{' '.join(owner[:at])} “{m[2]}” by {names.atlas.artists[artist].name}".strip()
    return m[0]


def _owned(m: re.Match, names: Names) -> str:
    owner, rest = m[1].split(), m[2].split()
    for at in range(len(owner)):
        artist = names.find(" ".join(owner[at:]))
        if artist is None:
            continue
        for n in range(len(rest), 0, -1):
            title = " ".join(rest[:n]).rstrip(".,!?")
            if names.song(title, artist) is not None:
                tail = " ".join(rest[n:])
                return f"{' '.join(owner[:at])} {title} by {names.atlas.artists[artist].name} {tail}".strip() + (" " if m[0].endswith(" ") else "")
        if not _AFTER_LIKE.search(m.string[:m.start()] + " ".join(owner[:at]) + " "):
            continue
        for n in range(min(len(rest), 4), 0, -1):
            title, after = rest[:n], rest[n:]
            if (not after or after[0].lower() in ("for", "but", "with", "and", "while", "when")) and title[-1][-1:] not in ",.;!?" and not any(
                    w.lower() in _NOT_A_TITLE or w.lower() in styles() for w in title) and " ".join(title).lower() not in phrases():
                return (f"{' '.join(owner[:at])} “{' '.join(title)}” by {names.atlas.artists[artist].name} {' '.join(after)}".strip()
                        + (" " if m[0].endswith(" ") else ""))
        return m[0]
    return m[0]


def _song_then_artist(said: str, names: Names) -> str:
    words = said.split()
    if " by " in f" {said.lower()} ":
        return said
    for end in range(len(words), 1, -1):
        for size in range(1, min(4, end - 1) + 1):
            for title, name in ((words[:end - size], words[end - size:end]), (words[size:end], words[:size])):
                artist = names.find(" ".join(name).rstrip(".,!?"))
                spoken = " ".join(title).rstrip(".,!?")
                if artist is not None and len(tokens(spoken)) > (1 if title is words[:end - size] else 0) and names.song(spoken, artist) is not None:
                    tail = " ".join(words[end:])
                    return f"{spoken} by {names.atlas.artists[artist].name} {tail}".rstrip() + (" " if said.endswith(" ") else "")
    return said


def _family(genres: Sequence[str]) -> set[str]:
    return {x for g in genres for x in (g, *vocab.ancestors(g))} - {"pop", "rock", "electronic"} or set(genres)


def at_home(artist: int, genres: Sequence[str], names: Names) -> bool:
    """Whether an artist plays what the request is about."""
    return bool(genres and _family(names.atlas.artists[artist].genres) & _family(genres))


def refused(text: str, genres: Sequence[str], names: Names, by_word: Callable[[str], list[int]]) -> list[int]:
    """Artists a request leaves out by a name that needs its setting: "no poison" in glam metal, "no waylon" in outlaw country."""
    found = []
    for m in _NO.finditer(text):
        said = m[1].strip().lower()
        if said in styles() or said in phrases() or all(_SONG_KINDS.fullmatch(w) for w in said.split()):
            continue
        artist = names.find(said)
        if artist is not None and at_home(artist, genres, names):
            found.append(artist)
            continue
        if " " in said:
            continue
        fans = names.atlas.artists
        homes = sorted((j for j in by_word(said) if at_home(j, genres, names)), key=lambda j: -fans[j].fans)
        if homes and fans[homes[0]].fans >= 50_000 and (len(homes) == 1 or fans[homes[0]].fans >= 3 * fans[homes[1]].fans):
            found.append(homes[0])
    return found


def no_hits(text: str) -> bool:
    return _NO_HITS.search(text) is not None


def listed_after_refusal(text: str, start: int) -> bool:
    """The second thing a request turns down: "that aren't slow ballads or Shania Twain hits"."""
    clause = re.split(r"[,.;!?]", text[:start])[-1]
    return _LISTED.search(clause) is not None
