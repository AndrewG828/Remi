"""Find artists and songs mentioned in a request, using the bundled atlas instead of the network."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Container
from dataclasses import dataclass, replace

import numpy as np

from .atlas import Atlas
from .wording import SKIP, STOP, phrases, styles

MARK = 0xE000  # private-use characters stand in for names, so title words can't be read as instructions
_LETTERS = str.maketrans({"ø": "o", "æ": "ae", "ß": "ss", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "œ": "oe", "ı": "i",
                          "$": "s", "’": "'", "‘": "'", "ʼ": "'"})
_WORD = re.compile(r"[^\W_]+|&")
_EXTRA = re.compile(r"\s*[\[(](?:feat(?:uring)?|ft|with|from|prod)\b[^\])]*[\])]|"
                    r"\s+-\s+(?:(?:19|20)\d\d\s+)?(?:remaster(?:ed)?|single version|radio edit).*$|"
                    r"\s*[\[(][^\])]*(?:remaster(?:ed)?|version|edit|mix)\b[^\])]*[\])]", re.I)
# Words that introduce a name, and words that may follow one at the start of a request.
_BEFORE = re.compile(r"(?:\b(?:like|by|from|of|and|or|with|without|to|plus|skip|except|avoid|out|no|not|some|more|my|x|vs|both|half|mix|"
                     r"featuring|feat|include|including|than|love|early|late|old|new|classic|minus|between|especially|as|play|if)|[,&+/(:;\"-])\s*$", re.I)
_AFTER = re.compile(r"^\s*(?:for|songs?|tracks?|music|type|vibes?|and|or|x|when|while|on|during|but|mix|playlist|radio|deep|hits|style|with|to|in|at|"
                    r"albums?|era|ballads?|bangers|meets?|only|without|if|after|before|as|that|who|from|covers?|because|greatest|best|biggest|top|"
                    r"classics|discography|essentials)\b|^\s*(?:[,&+/):;.!?-]|$)", re.I)
_MUSIC = (r"(?:songs?|tracks?|tunes?|music|playlists?|mix|hits|albums?|bangers|ballads|classics|anthems|vibes?|stuff|anything|everything|something|"
          r"nothing|ones?|cuts?)")
_CUE = re.compile(r"\b(?:(?<!would )(?<!'d )(?<!’d )like|similar to|vein of|style of|spirit of|vibes? (?:of|as)|(?:feel|sound|energy|mood|vibe) (?:as|of|to)|close to|as good as|"
                  r"reminds? me of|love|loved|songs? (?:to|as)|goes (?:well )?with|based on|inspired by|along the lines of|same (?:\w+ )?as|(?:into|obsessed with)|"
                  r"if i like|built around|start(?:ing)? (?:from|with)|play|hear(?:ing)?)\s+$", re.I)
_LIKE = re.compile(r"\b(?:(?<!would )(?<!'d )(?<!’d )like|than|similar to|close to|vein of|style of|spirit of|sounds? of|reminds? me of|inspired by|influenced by|fans? of|along the lines of|"
                   r"(?:vibes?|feel|energy|mood) (?:of|as)|same \w+ as|if (?:i|you) (?:like|love))\s+(?:(?:early|late|old|new|classic|the|some|more|90s|80s)\s+)*$", re.I)
_BY = re.compile(r"\s+by\s+$", re.I)
_MORE = re.compile(r"\b(?:more|others?|something|stuff|artists?|songs?|music) (?:like|similar to) (?:that|this|them|these|those)\b", re.I)
_MINE = re.compile(r"\b(?:the|a|an|my|our|your|his|her|their|this|find(?:ing)?|reach(?:ing)?)\s+$", re.I)  # "back to the future"
_PLACE = re.compile(r"\b(?:in|through|across|around|near|into|leaving|visiting|throughout|"
                    r"(?<!listen )(?<!listening )(?<!similar )(?<!close )(?<!next )to)\s+$", re.I)  # "a drive through Texas"
_REFUSED = re.compile(r"\b(?:no|without|except(?: for)?|minus|skip|avoid|not)\s+$", re.I)
_ENDS = re.compile(r"\s*(?:$|[,.;:!?\n]|(?:please|and|or|but|just|for|in)\b)", re.I)
_PROPER = re.compile(r"\s+(?!(?:The|And|For|Or|With|Songs?|Mix|I|But|When|In|On|At|To|From|Type|Vibes?)\b)[A-Z][a-z]")
_NEXT = re.compile(r"\s*(?:,\s*(?:(?:and|or)\b)?|[&+/]|\b(?:and|or|plus)\b)\s*", re.I)
_QUOTED = re.compile(r"[\"“]([^\"“”]{2,80})[\"”]")
_COMPARED = re.compile("(?:" + _CUE.pattern.replace("$", "") + r")((?:(?:(?:mr|mrs|ms|dr|st|jr|vs)\.|[^\s.;!?\"“”]+)\s*){1,9})", re.I)


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    name: str  # canonical artist name
    artist: int | None = None  # index into Atlas.artists, if it has songs there
    title: str = ""  # set when a specific song was meant
    song: int | None = None  # index into the atlas's songs
    like: bool = False  # "like X" asks for similar music, "X for a run" asks for X
    collection: str = ""  # set instead of an artist when a film, producer or instrument was meant


def fold(text: str) -> tuple[str, list[int]]:
    """Accent- and case-insensitive text with a map back to the original offsets."""
    out, where = [], []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKD", ch.casefold()):
            if not unicodedata.combining(c):
                for x in c.translate(_LETTERS):
                    out.append(x)
                    where.append(i)
    return "".join(out), where


def tokens(text: str) -> tuple[str, ...]:
    text = fold(_EXTRA.sub("", text) or text)[0].replace("'", "")
    text = re.sub(r"(?<=\w)!(?=\w)", "i", text)  # P!nk
    return tuple("and" if t == "&" else t for t in _WORD.findall(text))


class Names:
    """Lookup tables over an atlas. Build once and reuse.

    `ordinary` says whether words describe music, so "party rap by X" isn't taken for a song title.
    """

    def __init__(self, atlas: Atlas, ordinary: Callable[[str], bool] | None = None):
        self.atlas = atlas
        self.ordinary = ordinary
        self.names: dict[tuple[str, ...], tuple[int, bool]] = {}  # tokens -> (artist, also an everyday word)
        ranked = sorted(range(len(atlas.artists)), key=lambda j: -atlas.artists[j].fans)
        for j in ranked:
            a = atlas.artists[j]
            self._add(tokens(a.name), j, "w" in a.common)
        for j in ranked:
            a = atlas.artists[j]
            for alias in a.aka:
                self._add(tokens(alias), j, False)
            words = tokens(a.name)
            if words[:1] == ("the",) and {*words} != {"the"}:
                self._add(words[1:], j, "t" in a.common or "w" in a.common)
        self.longest = max(map(len, self.names), default=0)
        self.titles: dict[tuple[str, ...], int] = {}  # the best-known recording of each title, covers last
        known = atlas.pop + 0.12 * np.log10(atlas.fans + 1) - 0.5 * atlas.alternate
        for i in np.argsort(-known, kind="stable").tolist():
            self.titles.setdefault(tokens(atlas.titles[i]), i)

    def _add(self, key: tuple[str, ...], artist: int, common: bool) -> None:
        if key:
            self.names.setdefault(key, (artist, common))

    def find(self, name: str) -> int | None:
        """One artist by exact name, alias or name without "the"."""
        hit = self.names.get(tokens(name))
        return hit[0] if hit else None

    def song(self, title: str, artist: int | None = None) -> int | None:
        key = tokens(title)
        if artist is None:
            return self.titles.get(key)
        return next((int(i) for i in self.atlas.artist_songs(artist) if tokens(self.atlas.titles[i]) == key), None)

    def _setting(self, artist: int) -> bool:
        """Names like Disney or Poolside mean a kind of music unless the request says "by" or "like"."""
        return "s" in self.atlas.artists[artist].common

    # ---- scanning ----------------------------------------------------------
    def scan(self, prompt: str) -> list[Mention]:
        text, where = fold(prompt)
        words = []
        for m in re.finditer(r"[^\W_]+(?:'[^\W_]+)*|&|(?<=\w)!(?=\w)", text):
            words.append((m.start(), m.end(), "and" if m[0] == "&" else m[0]))
        flat = [re.sub(r"'s$", "", w).replace("'", "") for _, _, w in words]
        shout = prompt.isupper()
        plain = prompt == prompt.lower() or shout
        titled = sum(w[:1].isupper() for w in prompt.split()) > 0.8 * max(1, len(prompt.split())) and len(prompt.split()) > 3
        found: list[tuple[int, int, int, bool | None]] = []  # word span, artist, confident (None: only after "by" or "like")
        i = 0
        while i < len(words):
            for n in range(min(self.longest, len(words) - i), 0, -1):
                hit = self.names.get(tuple(flat[i:i + n])) or self.names.get(tuple("".join(flat[i:i + n]).split()))
                if hit is None and n > 1:
                    continue
                if hit is None:
                    break
                artist, common = hit
                lo, hi = where[words[i][0]], where[words[i + n - 1][1] - 1] + 1
                raw = prompt[lo:hi]
                nickname = n < len(tokens(self.atlas.artists[artist].name)) and not flat[i:i + n] == [*tokens(self.atlas.artists[artist].name)][1:]
                nickname = nickname and not re.search(r"['’]s$", raw)
                sure = not (common or _MINE.search(prompt[:lo]) and n == 1 or nickname and _PROPER.match(prompt[hi:]))
                if common and not plain and not titled:
                    capital = all(w[:1].isupper() or w[:1].isdigit() for w in re.findall(r"\w+", raw) if w not in ("and", "the", "of"))
                    # Any sentence starts with a capital, so the first word needs a follower that fits a name.
                    first = lo == 0 or prompt[:lo].rstrip().endswith((".", "!", "?"))
                    sure = capital and (not first or (n > 1 or raw.isupper()) or bool(_AFTER.match(prompt[hi:]))) and not (
                        _MINE.search(prompt[:lo]) or _PLACE.search(prompt[:lo]))
                if common and (re.search(r"(?:^|\s)(?!(?:The|And|Like|By|For|With|Or|Play|Some|More|Need|Give|Songs?|Music|Mix|If|I|Want|Something|Anything|Stuff|Tracks?)\b)[A-Z][\w'.-]*\s$", prompt[:lo])
                               or re.match(r"\s(?!(?:The|And|For|Or|With|Songs?|Mix|I)\b)[A-Z][a-z]", prompt[hi:])) and not titled:
                    sure = False
                listed = styles().at(flat, i)  # "santa songs" and "chicago house" are sounds
                if n == 1 and len(raw) <= 2 and raw.islower() or self._setting(artist):
                    sure = False
                if listed and listed[0] > n:
                    sure = None
                found.append((i, i + n, artist, sure))
                i += n - 1
                break
            i += 1
        return self._confirm(prompt, words, where, found)

    def _confirm(self, prompt: str, words: list, where: list[int], found: list) -> list[Mention]:
        def span(a: int, b: int) -> tuple[int, int]:
            return where[words[a][0]], where[words[b - 1][1] - 1] + 1

        sure = [f for f in found if f[3]]
        for f in found:
            if f[3]:
                continue
            lo, hi = span(f[0], f[1])
            before, after = prompt[:lo], prompt[hi:]
            strong = re.search(r"\b(?:by|like|featuring|feat\.?)\s+$", before, re.I) and _AFTER.match(after)
            joined = any((abs(g[0] - f[1]) <= 1 or abs(f[0] - g[1]) <= 1) and re.fullmatch(
                r"\s*(?:[,&+/x]|and|or|vs\.?|,\s*and)\s*", prompt[min(hi, span(g[0], g[1])[1]):max(lo, span(g[0], g[1])[0])], re.I)
                for g in sure)
            counted = (not self._setting(f[2]) and _BEFORE.search(before or ",")
                       and re.match(r"\s+(?:songs|tracks|type|vibes|albums|discography|deep cuts|greatest hits|best|classics|essentials)\b", after, re.I))
            name = prompt[lo:hi]
            refused = (_REFUSED.search(before) and _ENDS.match(after) and not self._setting(f[2]) and name not in styles() and name not in phrases())
            if strong or f[3] is not None and (joined or counted or refused):
                sure.append(f)
        mentions = []
        for a, b, artist, _ in sorted(sure):
            lo, hi = span(a, b)
            if re.match(r"'?s?\s+(?:birthday|party|wedding|house|graduation)\b", prompt[hi:], re.I) and re.search(r"\bfor\s+$", prompt[:lo], re.I):
                continue
            mentions.append(self._credit(prompt, lo, hi, artist, words, where, a))
        return share_likes(prompt, self._titles_alone(prompt, [
            m for k, m in enumerate(mentions)
            if not any(o.start <= m.start and m.end <= o.end for o in mentions[:k] + mentions[k + 1:] if (o.end - o.start) > (m.end - m.start))]))

    def _credit(self, prompt: str, lo: int, hi: int, artist: int, words: list, where: list[int], first: int) -> Mention:
        """Extend "TITLE by ARTIST" to cover the title."""
        name = self.atlas.artists[artist].name
        by = _BY.search(prompt[:lo])
        titles = {tokens(self.atlas.titles[i]): int(i) for i in reversed(self.atlas.artist_songs(artist))}
        if not by:
            like = bool(_LIKE.search(prompt[:lo]) or re.match(r"\s+type\b|-(?:type|esque|ish|style)\b", prompt[hi:], re.I))
            owned = re.match(r"\s+[\"“']?", prompt[hi:])  # "Fleetwood Mac's Dreams"
            if owned and (like or re.search(r"['’]s?$", prompt[lo:hi])):
                rest = list(re.finditer(r"\S+", prompt[hi + owned.end():]))[:8]
                for n in range(len(rest), 0, -1):
                    raw = prompt[hi + owned.end():hi + owned.end() + rest[n - 1].end()].rstrip(" .,!?\"'”’")
                    if (song := titles.get(tokens(raw))) is not None and raw[:1].isupper():
                        return Mention(lo, hi + owned.end() + rest[n - 1].end(), name, artist, self.atlas.titles[song], song)
            return Mention(lo, hi, name, artist, like=like)
        stop = first - 1  # the word "by"
        flat = [w.replace("'", "") for _, _, w in words[:stop]]
        for a in range(max(0, stop - 14), stop):
            if (song := titles.get(tuple(flat[a:stop]))) is not None:
                start = where[words[a][0]]
                while start and prompt[start - 1] in "\"'“‘(":
                    start -= 1
                return Mention(start, hi, name, artist, self.atlas.titles[song], song)
        left = prompt[:by.start()]
        if m := re.search(r"\b(?:inspired|influenced)$", left, re.I):
            return Mention(m.start(), hi, name, artist, like=True)
        quote = re.search(r"[\"“']([^\"“”]+)[\"”']$", left)
        if quote:
            start = quote.start()
        elif re.search(rf"\b(?:{_MUSIC}|some|more|most(?:ly)?|few|all|only|just|lots|plenty|not|isn't|aren't|wasn't|is|are|was|were|made|sung|"
                       r"recorded|performed|written|produced|released)$", left, re.I):
            start = None  # "love songs, nothing by X"
        else:  # a title nobody here knows starts after the last comma or comparison
            clause = max((m.end() for m in re.finditer(r"[,;:.!?\n]\s*", left)), default=0)
            cues = [clause + m.end() for m in re.finditer(_CUE.pattern.replace("$", ""), left[clause:], re.I)]
            start = max(cues, default=clause if len(left[clause:].split()) <= 8 else None)
        title = left[start:].strip(" \"'“”‘’") if start is not None else ""
        if not title:
            return Mention(lo, hi, name, artist)
        everyday = title[1:] == title[1:].lower() and (re.search(rf"\b{_MUSIC}\b", title, re.I) or self.ordinary and self.ordinary(title))
        if not quote and everyday:
            return Mention(lo, hi, name, artist, like=bool(_LIKE.search(prompt[:start])))  # "party rap by X"
        return Mention(start, hi, name, artist, title)

    def _titles_alone(self, prompt: str, mentions: list[Mention]) -> list[Mention]:
        """"Something like Bohemian Rhapsody": a well-known title after a comparison, or in quotes."""
        spans = [(*m.span(1), True) for m in _QUOTED.finditer(prompt)]
        spans += [(*m.span(1), False) for m in _COMPARED.finditer(prompt)]
        for at, stop, quoted in spans:
            while at < stop:
                at += len(prompt[at:stop]) - len(prompt[at:stop].lstrip())
                named = next((m for m in mentions if m.start <= at < m.end), None)
                if named and not named.title and self._better_as_song(prompt, named):
                    mentions, named = [m for m in mentions if m is not named], None
                title = None if named and named.title else self._title(prompt, at, stop, quoted, mentions)
                if title is not None:
                    mentions = [m for m in mentions if m.end <= title.start or title.end <= m.start] + [title]
                if (last := title or named) is None:
                    break
                more = _NEXT.match(prompt[last.end:stop])  # "songs like Creep and Karma Police"
                if more is None:
                    break
                at = last.end + more.end()
        return sorted(mentions, key=lambda m: m.start)

    def _better_as_song(self, prompt: str, named: Mention) -> bool:
        """"Songs like September" means the hit, not the much less known singer called September."""
        song = self.titles.get(tokens(prompt[named.start:named.end]))
        if song is None or named.artist is None or re.search(r"\b(?:artists?|bands?|singers?|rappers?|groups?)\s+\S+\s*$", prompt[:named.start], re.I):
            return False
        artist = self.atlas.artists[named.artist]
        ratio = (self.atlas.fans[song] + 1) / (artist.fans + 1)
        return bool(self.atlas.pop[song] >= .75 and (ratio > 100 or (ratio > 10 and "w" in artist.common and artist.fans < 120_000)))

    def _title(self, prompt: str, at: int, stop: int, quoted: bool, mentions: list[Mention]) -> Mention | None:
        """The longest song title starting here, if it reads like one."""
        if re.search(r"\bby\s+\S", prompt[stop - 1:stop + 40] if quoted else prompt[at:stop], re.I):
            return None  # credited to an artist the atlas doesn't have
        pieces = list(re.finditer(r"\S+", prompt[at:stop]))
        for n in range(len(pieces), 0, -1):
            raw = prompt[at:at + pieces[n - 1].end()].rstrip(" .,!?\"'")
            song = self.titles.get(tokens(raw))
            if song is None:
                continue
            size, end = len(raw.split()), at + len(raw)
            capital = sum(w[:1].isupper() or w[:1].isdigit() for w in raw.split()) >= max(1, size - 2)
            covered = [m for m in mentions if m.start < end and at < m.end]
            if covered and not (size >= 2 and capital and all(at <= m.start and m.end <= end for m in covered)
                                and len(tokens(raw)) > max(len(tokens(prompt[m.start:m.end])) for m in covered)):
                continue  # an artist's name, unless it's only part of the title ("Pink + White")
            after = prompt[end:]
            if size == 1 and not quoted and (_PROPER.match(after) or re.match(rf"\s+{_MUSIC}\b", after, re.I)):
                continue  # "like Girl Ray", "play Christmas music"
            famous = capital and self.atlas.pop[song] > (.6 if len(raw) > 3 else .75)
            if quoted or famous or (size >= 2 and (capital or size >= 3)):
                owner = int(self.atlas.owner[song])
                return Mention(at, end, self.atlas.artists[owner].name, owner, self.atlas.titles[song], song)
        return None


def share_likes(prompt: str, mentions: list[Mention]) -> list[Mention]:
    """"Like Metallica and Slayer" compares to both, and so does "like Creep and Radiohead"."""
    out = list(mentions)
    if _MORE.search(prompt):  # "I love Clairo, more like that please"
        out = [m if m.title or m.collection else replace(m, like=True) for m in out]
    for k in range(1, len(out)):
        one, other = out[k - 1], out[k]
        compared = one.like or one.title and _LIKE.search(prompt[:one.start])
        if compared and not other.title and not other.collection and re.fullmatch(
                r"\s*(?:,|and|or|&|\+|,\s*and)\s*(?:the\s+)?", prompt[one.end:other.start], re.I):
            out[k] = replace(other, like=True)
    return out


@dataclass(frozen=True)
class Guess:
    """Words that look like an artist the atlas doesn't have."""

    name: str
    like: bool
    start: int
    end: int


_CLAUSE = re.compile(r"\s*(?:[,;:.!?()\n\"“”]|\b(?:and|or|but|for|with|while|when|to|that|in|on|at|from|x|vs|because|so|then|plus|minus|not|no)\b)", re.I)
_CREDIT = re.compile(r"\b(?:by|(?<!would )(?<!'d )(?<!’d )like|similar to|vein of|style of|spirit of|fans? of|inspired by|reminds? me of)\s+"
                     r"(?!(?:a|an|my|i|you|it|this|that|when|we)\b)", re.I)
_ALSO = re.compile(r"\s*(?:,\s*(?:(?:and|or)\b)?|&|\b(?:and|or)\b)\s*(?!the\b)", re.I)
_CAPITALS = re.compile(r"(?<![\w'])[A-Z0-9][\w$'’.&!-]*(?:\s+(?:(?:of|the|and the|&)\s+)?[A-Z0-9][\w$'’.&!-]*)*")
_SENTENCE = re.compile(r"(?<=[a-z]{2})(?<!\b[Mm]r)(?<!\b[Dd]r)(?<!\b[Ss]t)(?<!\bft)(?<!\bvs)[.!]\s+")
_FIRST = STOP | SKIP - {"the"} | {"play", "add", "queue", "put", "include", "no", "not", "without", "skip", "avoid", "except", "mostly", "maybe"}


def guesses(prompt: str, mentions: list[Mention], everyday: Container[str], explained: Callable[[str], bool]) -> list[Guess]:
    """Possible names, most likely first: credited or compared to, quoted, then capitalized."""
    taken = [(m.start, m.end) for m in mentions]
    shout = prompt == prompt.upper() or prompt.istitle() and len(prompt.split()) > 4  # capitals say nothing here
    found: dict[str, Guess] = {}

    def add(lo: int, hi: int, evidence: bool) -> bool:
        while lo < hi and prompt[lo] in " .,!?\"'“”":
            lo += 1
        while lo < hi and prompt[hi - 1] in " .,!?\"'“”":
            hi -= 1
        text = prompt[lo:hi]
        words = tokens(text)
        if not words or len(words) > 5 or any(a < hi and lo < b for a, b in taken) or all(re.fullmatch(r"\d+s?", w) for w in words):
            return False
        named = evidence and not shout and all(w[:1].isupper() for w in re.findall(r"[^\W\d_]+", text))  # "by Garage Heroes"
        if explained(text) and not named or len(words) == 1 and (words[0] in SKIP or not evidence and words[0] in everyday):
            return False
        found.setdefault(" ".join(words), Guess(text, bool(_LIKE.search(prompt[:lo])), lo, hi))
        return True

    for m in _CREDIT.finditer(prompt):
        at = m.end()
        while True:
            stop = _CLAUSE.search(prompt, at)
            stop = stop.start() if stop else len(prompt)
            known = next((b for a, b in taken if a <= at < b), None)
            if known is None and not add(at, stop, True):
                break
            more = _ALSO.match(prompt, known or stop)  # "like Orville Peck, Colter Wall and Drake"
            if more is None or more.end() >= len(prompt):
                break
            at = more.end()
    for m in re.finditer(r"[\"“]([^\"“”]{2,60})[\"”]", prompt):
        add(*m.span(1), True)
    for m in _CAPITALS.finditer("" if shout else prompt):
        for lo, hi in _pieces(prompt, m.start(), m.end(), taken):
            # Any sentence starts with a capital, so its first word is no evidence.
            first = not prompt[:lo].strip() or prompt[:lo].rstrip()[-1] in ".!?"
            words = prompt[lo:hi].split()
            while first and len(words) > 1 and (tokens(words[0]) or ("",))[0] in _FIRST:
                lo += prompt[lo:hi].index(words[1], len(words[0]))
                words = words[1:]
            if first and len(words) > 1 and tokens(words[0])[0] in everyday and explained(words[0]):
                lo += prompt[lo:hi].index(words[1], len(words[0]))
            if not (first and len(words) == 1 and lo == m.start()):
                add(lo, hi, False)
    return list(found.values())


def _pieces(prompt: str, lo: int, hi: int, taken: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """A run of capitalized words, cut where a sentence ends and around names already known."""
    cuts = [(m.start(), m.end()) for m in _SENTENCE.finditer(prompt, lo, hi)]
    cuts += [(max(a, lo), min(b, hi)) for a, b in taken if a < hi and lo < b]
    out = []
    for a, b in [*sorted(cuts), (hi, hi)]:
        if lo < a:
            out.append((lo, a))
        lo = max(lo, b)
    joined = re.compile(r"\s*(?:(?:and|or|&)\s+)?(.*?)(?:\s+(?:and|or|&))?\s*", re.I | re.S)
    return [(a + m.start(1), a + m.end(1)) for a, b in out if (m := joined.fullmatch(prompt[a:b])) and m[1]]


def mask(prompt: str, mentions: list[Mention]) -> str:
    """Replace each mention with one private-use character."""
    out, at = [], 0
    for k, m in enumerate(mentions):
        out += [prompt[at:m.start], chr(MARK + k)]
        at = m.end
    return "".join([*out, prompt[at:]])
