"""Find artists and songs mentioned in a request, using the bundled atlas instead of the network."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Container
from dataclasses import dataclass, replace

import numpy as np

from .atlas import Atlas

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
                    r"albums?|era|ballads?|bangers|meets?|only|without|if|after|before|as|that|who|from|covers?|because)\b|^\s*(?:[,&+/):;.!?-]|$)", re.I)
_CUE = re.compile(r"\b(?:like|similar to|vein of|style of|spirit of|vibes? (?:of|as)|(?:feel|sound|energy|mood|vibe) (?:as|of|to)|close to|as good as|"
                  r"reminds? me of|love|loved|songs? (?:to|as)|goes (?:well )?with|based on|inspired by|along the lines of|same (?:\w+ )?as|(?:into|obsessed with)|"
                  r"if i like|built around|start(?:ing)? (?:from|with)|play|hear(?:ing)?)\s+$", re.I)
_LIKE = re.compile(r"\b(?:like|than|similar to|close to|vein of|style of|spirit of|sounds? of|reminds? me of|inspired by|influenced by|fans? of|along the lines of|"
                   r"(?:vibes?|feel|energy|mood) (?:of|as)|same \w+ as|if (?:i|you) (?:like|love))\s+(?:(?:early|late|old|new|classic|the|some|more|90s|80s)\s+)*$", re.I)
_BY = re.compile(r"\s+by\s+$", re.I)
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
        found: list[tuple[int, int, int, bool]] = []  # word span, artist, confident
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
                sure = not common
                if common and not plain and not titled:
                    capital = all(w[:1].isupper() or w[:1].isdigit() for w in re.findall(r"\w+", raw) if w not in ("and", "the", "of"))
                    # Any sentence starts with a capital, so the first word needs a follower that fits a name.
                    first = lo == 0 or prompt[:lo].rstrip().endswith((".", "!", "?"))
                    sure = capital and (not first or (n > 1 or raw.isupper()) or bool(_AFTER.match(prompt[hi:])))
                if common and (re.search(r"(?:^|\s)(?!(?:The|And|Like|By|For|With|Or|Play|Some|More|Need|Give|Songs?|Music|Mix|If|I|Want|Something|Anything|Stuff|Tracks?)\b)[A-Z][\w'.-]*\s$", prompt[:lo])
                               or re.match(r"\s(?!(?:The|And|For|Or|With|Songs?|Mix|I)\b)[A-Z][a-z]", prompt[hi:])) and not titled:
                    sure = False
                if n == 1 and len(raw) <= 2 and raw.islower() or self._setting(artist):
                    sure = False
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
                       and re.match(r"\s+(?:songs|tracks|type|vibes|albums|discography|deep cuts)\b", after, re.I))
            if strong or joined or counted:
                sure.append(f)
        mentions = []
        for a, b, artist, _ in sorted(sure):
            lo, hi = span(a, b)
            if re.match(r"'?s?\s+(?:birthday|party|wedding|house|graduation)\b", prompt[hi:], re.I) and re.search(r"\bfor\s+$", prompt[:lo], re.I):
                continue
            mentions.append(self._credit(prompt, lo, hi, artist, words, where, a))
        for k in range(1, len(mentions)):  # "like Metallica and Slayer"
            if mentions[k - 1].like and not mentions[k].title and re.fullmatch(
                    r"\s*(?:,|and|or|&|\+|,\s*and)\s*(?:the\s+)?", prompt[mentions[k - 1].end:mentions[k].start], re.I):
                mentions[k] = replace(mentions[k], like=True)
        return self._titles_alone(prompt, [m for k, m in enumerate(mentions)
                                           if not any(o.start <= m.start and m.end <= o.end for o in mentions[:k] + mentions[k + 1:]
                                                      if (o.end - o.start) > (m.end - m.start))])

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
        quote = re.search(r"[\"“']([^\"“”]+)[\"”']$", left)
        if quote:
            start = quote.start()
        elif re.search(r"\b(?:songs?|tracks?|music|stuff|anything|something|nothing|ones?|hits|albums?|bangers|ballads|classics|cuts?|"
                       r"some|more|most(?:ly)?|few|all|only|just|lots|plenty)$", left, re.I):
            start = None  # "love songs, nothing by X"
        else:  # a title nobody here knows starts after the last comma or comparison
            clause = max((m.end() for m in re.finditer(r"[,;:.!?\n]\s*", left)), default=0)
            cues = [clause + m.end() for m in re.finditer(_CUE.pattern.replace("$", ""), left[clause:], re.I)]
            start = max(cues, default=clause if len(left[clause:].split()) <= 8 else None)
        title = left[start:].strip(" \"'“”‘’") if start is not None else ""
        if not title or re.fullmatch(r"(?:any|some|more|the|a|an|other)?\s*(?:songs?|tracks?|music|stuff|anything|something|nothing|ones?|hits|albums?)", title, re.I):
            return Mention(lo, hi, name, artist)
        if not quote and self.ordinary and self.ordinary(title) and title[1:] == title[1:].lower():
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
            famous = capital and self.atlas.pop[song] > (.6 if len(raw) > 3 else .75)
            if quoted or famous or (size >= 2 and (capital or size >= 3)):
                owner = int(self.atlas.owner[song])
                return Mention(at, end, self.atlas.artists[owner].name, owner, self.atlas.titles[song], song)
        return None


@dataclass(frozen=True)
class Guess:
    """Words that look like an artist the atlas doesn't have."""

    name: str
    like: bool
    negative: bool


_CLAUSE = re.compile(r"\s*(?:[,;:.!?()\n\"“”]|\b(?:and|or|but|for|with|while|when|to|that|in|on|at|from|x|vs|because|so|then|plus|minus|not|no)\b)", re.I)
_CAPITALS = re.compile(r"(?<![\w'])[A-Z0-9][\w$'’.&-]*(?:\s+(?:(?:of|the|and|&)\s+)?[A-Z0-9][\w$'’.&-]*)*")
_WITHOUT = re.compile(r"\b(?:no|not|without|except|skip|avoid|minus|nothing (?:by|from|like))\s+(?:\w+\s+){0,2}$", re.I)


def guesses(prompt: str, mentions: list[Mention], everyday: Container[str], explained: Callable[[str], bool]) -> list[Guess]:
    """Possible names, most likely first: credited or compared to, quoted, then capitalized."""
    taken = [(m.start, m.end) for m in mentions]
    found: dict[str, Guess] = {}

    def add(lo: int, hi: int, evidence: bool) -> None:
        text = prompt[lo:hi].strip(" .,!?\"'“”")
        words = tokens(text)
        if not words or len(words) > 5 or any(a < hi and lo < b for a, b in taken) or explained(text):
            return
        if not evidence and len(words) == 1 and words[0] in everyday or words[0] in ("a", "an", "my", "the") and len(words) == 1:
            return
        before = prompt[:lo]
        found.setdefault(" ".join(words), Guess(text, bool(_LIKE.search(before)), bool(_WITHOUT.search(before))))

    for m in re.finditer(r"\b(?:by|like|similar to|vein of|style of|spirit of|fans? of|inspired by|reminds? me of)\s+(?!(?:a|an|my|i|you|it|this|that|when|we)\b)", prompt, re.I):
        stop = _CLAUSE.search(prompt, m.end())
        add(m.end(), stop.start() if stop else len(prompt), True)
    for m in re.finditer(r"[\"“]([^\"“”]{2,60})[\"”]", prompt):
        add(*m.span(1), True)
    if prompt != prompt.upper():
        for m in _CAPITALS.finditer(prompt):
            # Any sentence starts with a capital, so its first word is no evidence.
            first = not prompt[:m.start()].strip() or prompt[:m.start()].rstrip()[-1] in ".!?"
            lo = m.start() + (len(m[0].split()[0]) if first and len(m[0].split()) > 1 and tokens(m[0].split()[0])[0] in everyday else 0)
            if not (first and lo == m.start() and len(m[0].split()) == 1):
                add(lo, m.end(), False)
    return list(found.values())


def mask(prompt: str, mentions: list[Mention]) -> str:
    """Replace each mention with one private-use character."""
    out, at = [], 0
    for k, m in enumerate(mentions):
        out += [prompt[at:m.start], chr(MARK + k)]
        at = m.end
    return "".join([*out, prompt[at:]])
