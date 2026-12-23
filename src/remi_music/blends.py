"""Read how the sounds of a request belong together: a list, one sound with a tinge of another, or what
covers sound like and what they are covers of."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from . import vocab
from .models import Ask
from .refusals import NAME
from .wording import GAP, Style, blank, split, styles
from .years import DECADES, MUSIC

INSTRUMENT = (r"(?:piano|strings?|violins?|cello|trumpets?|brass|horns?|sax(?:ophone)?|guitars?|guitar solos?|choirs?|"
              r"harmonies|synths?|bass(?:lines?)?|drums?|beats?|samples?|riffs?|flute|organ|banjo|fiddle|accordion|"
              r"breakdowns?|vocals?|percussion|harmonica|ukulele|mandolin|bagpipes|harp|clarinet|trombone|tuba|"
              r"xylophone|marimba|sitar|orchestras?|808s?|pedal steel|bongos|congas|tambourine|(?:hand ?)?claps|keys|"
              r"keyboards?|rhodes|moog|theremin|autotune|talkbox|vocoder|drops?|loops?|chords?|melod(?:y|ies))")
PLAYED = {"piano", "guitar", "orchestral", "choral", "a cappella"}
_BROAD = {"pop", "rock", "hip-hop", "rnb", "contemporary rnb", "soul", "funk", "jazz", "blues", "country", "folk", "reggae", "latin",
          "classical", "electronic", "edm", "metal", "punk", "disco", "k-pop", "j-pop"}
_MANNER = re.compile(r"(?<!countr)(?:y|ish)$")
_BOTH = re.compile(r"\b(?:meets?|(?:mixed|fused|blended|crossed|combined|infused) with)\b")
_BOTH_AFTER = re.compile(r"(?:\w+ )?(?:fusion|crossover|mash ?up|blend)\b")
_BOTH_BEFORE = re.compile(r"\b(?:fusion|blend|mash ?up|crossover|cross) (?:of|between)(?: \w+)?$")
_PREFERRED = re.compile(r"\b(?:prefer|choose|pick|rather|take)\b")
_TINGED = re.compile(r"(?:influenced|infused|tinged|flavou?red|inflected|inspired|leaning|laced|heavy|based)")
_OVER = re.compile(r"(?:.* )?(?:but make it|but(?: more)?|sampl(?:e|es|ing))(?: an?| some)?")
_WITH = re.compile(r"\bwith(?: an?| some| more| lots of| heavy| big)?$|"
                   r"\bwith(?: \w+){0,2} (?P<some>touch|hint|bit|dash|splash|lot|trace) of$")
_ALIKE = re.compile(r"\b(?:that|which)\s+(?:sounds?|feels?)\s+(?:like|similar to)\s+(?:it|that|this|them|those)\b|"
                    r"\b(?:inspired|influenced) by (?:it|that|them)\b", re.I)
_SOUNDING = re.compile(r"(?:(?!and|or|but|plus|&)\S+ ){0,2}?(?:(?:that|which|who)\s+)?(?:(?:sounds?|feels?|sounding)\s+(?:(?:(?:a|just|quite) )?(?:bit|little|lot|exactly|more|just) )?"
                       r"(?:like|similar to)|reminiscent of|reminds? (?:me|you|us) of)(?: (?:the|an?|some|old|classic))?")
_PLACED = {"celtic", "christian"}
_LISTING = {"and", "&", "or", "/", ",", "+"}
_KINDS = {"progressive", "indie", "alternative", "alt", "melodic", "acid", "industrial", "psychedelic", "symphonic",
          "death", "dark"}
_PART = re.compile(rf"(?:influences?|elements?|undertones?|overtones?|edge|twist|touch(?:es)?|feel|vibes?|flavou?rs?|"
                   rf"sound|twang|tinge|energy|attitude|grooves?|rhythms?|{INSTRUMENT}|hooks?|verses?|parts?|sections?|"
                   r"singing|rapper|raps?|flow|production|textures?|arrangements?|instruments?|instrumentation|backing|"
                   r"solos?|swing|breaks?)\b")

_VERSIONS = re.compile(rf"\b(?P<what>covers?|versions?|remix(?:es)?|renditions?|arrangements?|reworks?) of\s+(?P<source>"
                       rf"(?:(?!(?:by|for|from|with|but|and|that)\b)[\w'&-]+\s+){{1,5}}?(?:hits|{MUSIC}))\b", re.I)
_THEMES = {"holiday", "children's", "video game music", "soundtrack", "film score", "musical theatre", "anime",
           "disney", "christian", "worship", "comedy"}
_AGE = re.compile(rf"(?:{DECADES.pattern})|\b(?:old|modern|new|classic|recent|hits)\b", re.I)


def blend(asks: list[Ask], words: Sequence[str], sounds: Sequence[tuple[int, int]], listed: bool,
          apart: bool) -> list[Ask]:
    """Two sounds asked for as one song that is both, if that's what the words between them say.

    "Jazz and house" and "jazz/house" are a list. "Jazz house" is house.
    """
    one, other = asks
    if _ALIKE.search(" ".join(words)) and not set(one.genres) & set(other.genres):
        return [one, replace(other, style="", also=_core(one, other))]
    (at, n), (then, m) = sounds[0], sounds[-1]
    before, between, after = (" ".join(x) for x in (words[:at], words[at + n:then], words[then + m:then + m + 3]))
    if _SOUNDING.fullmatch(between):
        return [tinged(one, replace(other, genres=_core(other, one)), words)]
    if apart:
        return asks
    if _BOTH.search(between) or _BOTH_AFTER.match(after) or _BOTH_BEFORE.search(before):
        return [fused(one, other) or replace(one, also=other.genres)]
    if len(sounds) != 2 or set(one.genres) & set(other.genres):
        return asks
    between = " ".join(w for w in between.split(" ") if w != GAP)
    if between == "over":
        sung = one.genres[0] == "hip-hop" or "hip-hop" in vocab.ancestors(one.genres[0]) or _PART.match(after)
        return [replace(one, also=other.genres) if sung and not _PREFERRED.search(before) else one]
    if not between and (listed or not _MANNER.search(words[at + n - 1]) and _peers(one, other)):
        return asks
    if not between and PLAYED.intersection(other.genres):
        return [replace(one, also=other.genres)]
    if between in ("", "of") or _TINGED.fullmatch(between):
        return [replace(other, also=one.genres)]
    hint = _WITH.search(between)
    if _OVER.fullmatch(between) or hint and (hint["some"] or _PART.match(after) or re.match(NAME, after)):
        return [tinged(one, other, words)]
    return asks


def _core(ask: Ask, beside: Ask) -> list[str]:
    """What a song needs to sound like an ask, next to another one."""
    own = [g for g in ask.genres if g not in beside.genres] or ask.genres
    return own[:1] if ask.style else own


def fused(one: Ask, other: Ask) -> Ask | None:
    """Jazz and hip hop at once is jazz rap."""
    name = vocab.fusion(one.style or one.genres[0], other.style or other.genres[0])
    style = styles().names.get(name)
    return replace(one, genres=list(style.labels), style=style.school) if style else None


def tinged(one: Ask, other: Ask, words: Sequence[str]) -> Ask:
    """A sound with something of another. "Folk with electronic beats" is folktronica, but "jazz with hip hop
    beats" isn't jazz rap, which is hip hop."""
    both = None if "samples" in words else fused(one, other)
    near = vocab.SIMILARITY[vocab.genre_index(one.genres[0])]
    if both and max(near[vocab.genre_index(g)] for g in both.genres) >= 0.5:
        return both
    return replace(one, also=other.genres)


Hit = tuple[int, int, Style]


def shared(words: Sequence[str], sounds: list[Hit]) -> list[Hit]:
    """The sounds with the word that two of them share: "celtic folk and punk" is Celtic punk too, and
    "deep and tech house" is deep house and tech house."""
    out = list(sounds)
    for k, ((at, n, _), (then, m, _)) in enumerate(zip(sounds, sounds[1:], strict=False), 1):
        if n > 1 and words[at] in _PLACED and words[at + n:then] in (["and"], ["&"], ["or"]):
            style = styles().names.get(f"{words[at]} {' '.join(words[then:then + m])}")
            out[k] = (then, m, style) if style else out[k]
    for at, n, _ in sounds:
        start = at
        while hit := _sharing(words, out, start, words[at:at + n]):
            start = hit[0]
            out = sorted([hit, *(x for x in out if not start <= x[0] < start + hit[1])], key=lambda x: x[0])
    if len(out) > 2 and list(words[out[-1][0]:sum(out[-1][:2])]) == ["fusion"] and sum(out[-2][:2]) == out[-1][0]:
        out.pop()
    return out


def _sharing(words: Sequence[str], sounds: list[Hit], start: int, name: Sequence[str]) -> Hit | None:
    """The sound right before one, if it's only complete with the end of that one's name."""
    end = start
    while end and words[end - 1] in _LISTING:
        end -= 1
    for size, tail in ((2, 2), (2, 1), (1, 2), (1, 1)):
        head = words[max(end - size, 0):end]
        if end == start or len(head) < size or tail >= len(name) or not head[0].isalpha():
            continue
        own = any(at < end and at + n > end - size for at, n, _ in sounds)
        whole = [*head, *name[-tail:]]
        if (not own or size == 1 and head[0] in _KINDS) and (hit := styles().at(whole, 0)) and hit[0] == len(whole):
            return end - size, size, hit[1]
    return None


def _peers(one: Ask, other: Ask) -> bool:
    """Whether two sounds side by side are rather a list without commas: "salsa bachata party", "90s rock hip hop"."""
    (a, b), (x, y) = ((ask.genres[0], re.sub(r"^\d0s ", "", ask.style)) for ask in (one, other))
    kin = {a, *vocab.ancestors(a)} & {x, *vocab.ancestors(x)}
    return bool(kin or {a, b} & _BROAD and {x, y} & _BROAD)


def festive(asks: list[Ask]) -> list[Ask]:
    """The same sounds as Christmas songs: "christmas jazz", "rock christmas songs"."""
    return [Ask(["holiday"], ask.era, also=ask.genres) for ask in asks if "holiday" not in ask.genres] or asks


def originals(text: str) -> str:
    """The request without what it says about the songs that are covered: "jazz covers of pop songs"."""
    m = _VERSIONS.search(text)
    if not m or re.search(NAME, m["source"]):
        return text
    styled = bool(styles().find(text[:m.start()])[0])
    cover = re.match(r"cover|remix", m["what"], re.I)
    if not styled and not cover:
        return text
    source = split(m["source"])
    if styled:
        for at, n, style in styles().find(m["source"])[0]:
            if not _THEMES.intersection(style.labels):
                source[at:at + n] = [GAP] * n
    what = m["what"] if cover else "covers"
    return f"{text[:m.start()]}{what} of {_AGE.sub(blank, ' '.join(source))}{text[m.end():]}"
