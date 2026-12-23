"""Tell artists a request asks for from those it only mentions: a sister's favorite, what neighbours play."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from .names import _LIKE, _LISTED_WITH, Mention, share_likes
from .refusals import refuses
from .wording import holds

_PEOPLE = (r"(?:(?i:she|he|they|who|everyone|everybody|someone|somebody|people|mom|mum|dad|grandma|grandpa|"
           r"roommate|flatmate|neighbou?rs?|co-?workers?|"
           r"(?:my|our|his|her|their|the)\s+(?:[\w-]+\s+)?[\w-]+)|[A-Z][a-z]+)")
_OFTEN = r"(?:(?:really|always|still|just|also|absolutely|totally|only|mostly|constantly|keeps?|both|all)\s+)*"
_TASTE = re.compile(rf"(?:^|[\s,.;:]){_PEOPLE}\s+{_OFTEN}(?:loves?|likes?|adores?|listens?\s+to|(?:is|are)\s+{_OFTEN}"
                    r"(?:a\s+(?:huge\s+|big\s+|massive\s+)?fan\s+of|into|obsessed\s+with))\s+(?:the\s+)?$")
_MINE = re.compile(rf"\b(?:i|we)\s+{_OFTEN}(?:love|like|adore|prefer)\s+(?:the\s+)?$", re.I)
_NOT_ONLY = re.compile(r"\bnot\s+(?:just|only|always|all)\s+(?:the\s+)?$", re.I)
_COVER_BAND = re.compile(r"\s+(?:cover|tribute)\s+(?:band|act)s?\b", re.I)
_ALREADY = re.compile(r"\b(?:i|we)(?:['’]ve|\s+have)?\s+already\s+(?:have|know|own|heard|got)\b[^,.;!?\n]*$", re.I)
_OTHERS = re.compile(
    r"(?:(?:^|[,.;:!?\n])\s*|\b(?:find|give|show|want|need|discover|recommend|suggest|hear|try|looking\s+for|some|me|us)\s+)"
    r"(?:other|new|more|different|similar)\s+(?:[\w&'-]+\s+){0,2}?(?:bands|artists|singers|groups|rappers|musicians|acts)\b(?!\s+(?:by|like)\b)|"
    r"\bin\s+that\s+(?:direction|vein|style|spirit)\b|\balong\s+(?:those|the\s+same)\s+lines\b|"
    r"\bthat\s+kind\s+of\s+(?:[\w-]+\s+)?(?:voices?|sound|music|energy|vibe|harmonies|stuff)\b", re.I)
_OR_OTHERS = re.compile(r"\s*,?\s*or\s+(?:other|more)\s+(?:[\w&'-]+\s+){0,3}?(?:bands|artists|singers|groups|rappers|musicians|acts)\b", re.I)
_OTHER_WORDS = ("other", "new ", "more ", "different", "similar", "that ", "along")
_ASKED = re.compile(r"\b(?:play|only|songs\s+by|music\s+by|put\s+on)\s+(?:(?:some|me|only|the|just)\s+)*$", re.I)
_ONLY = re.compile(r"\s+(?:only|songs\s+only)\b", re.I)
_PLAYED = re.compile(
    rf"(?:^|[\s,.;:]){_PEOPLE}(?:\s+(?:at|in)\s+(?:the\s+|my\s+|our\s+)?\w+)?\s+{_OFTEN}(?:plays?|playing|puts?\s+on|putting\s+on|"
    r"blasts?|blasting|blares?|blaring)\s+(?:(?:the\s+(?:worst|same)|nothing\s+but)\s+)?$")
_ENOUGH = re.compile(
    r"\b(?:driv(?:es|ing)\s+(?:me|us)\s+\w+|(?:i['’]?m|i\s+am|we['’]?re)\s+(?:going\s+)?(?:crazy|nuts|mad|insane|sick\s+of\s+it)|"
    r"something\s+(?:else|different|peaceful|quiet|calm\w*|softer)|save\s+(?:me|us)|(?:want|need)\s+(?:some\s+)?(?:quiet|calm|soft|peace\w*|silence)|recover|escape|a\s+break|can['’]?t\s+stand|hate\s+it|drown\s+\w+\s+out)\b",
    re.I)

_WHO = r"(?:artists?|bands?|singers?|groups?|rappers?|musicians?|acts?|people|others?|folks?|ones|anyone|somebody|producers?|djs?|songwriters?)"
_LIKE_THEM = (rf"(?:(?:(?:a|the)\s+)?(?:few|some|couple\s+of|bunch\s+of|other)?\s*(?:similar|like-?minded|related|adjacent)\s+(?:[\w&'-]+\s+)?{_WHO}|"
              rf"(?:(?:some|a\s+few|other|more)\s+)*(?:[\w&'-]+\s+)?{_WHO}\s+(?:(?:who|that)\s+(?:sound|sing|play|rap)s?\s+)?(?:like|similar\s+to|in\s+the\s+vein\s+of)\s+(?:him|her|them|that|those|this)\b|"
              r"(?:(?:his|her|their|some|a\s+few)\s+)?(?:friends|peers|contemporaries|company|labelmates|collaborators))")
_VOICES = rf"(?:{_WHO}|voices?|vocalists?|names|stars|legends|duos?|mcs?|women|ladies|men|guys|girls|boys)"
_MORE_WHO = (rf"(?:(?:maybe|perhaps|some|a\s+few|the)\s+)*(?:other|more|similar|related|like-?minded)\s+(?:(?!(?:for|to|by|of|in|on|with|than|that|and|or|my|our|the)\b)[\w&'-]+\s+){{0,5}}?"
             rf"{_VOICES}\b(?:\s+like\s+(?:that|this|them|him|her)\b)?")
_WHO_SHARE = rf"(?:(?:some|other|more)\s+)*(?:[\w&'-]+\s+)?{_VOICES}\s+(?:with|in|from|of)\s+(?:that|the\s+same|a\s+similar)\b"
_THAT_SCENE = r"that\s+(?:same\s+)?(?:(?!(?:and|or)\b)[\w&'-]+\s+){0,4}?(?:lane|scene|sound|vein|world|orbit)\b"
_JOINED = r"\s*,?\s*(?P<how>and|&|plus|with|alongside)\s+(?:maybe\s+)?"
_AND_COMPANY = re.compile(rf"{_JOINED}(?:{_LIKE_THEM}(?:\s+(?:mixed|thrown|sprinkled)\s+in)?|{_MORE_WHO}|{_WHO_SHARE}|{_THAT_SCENE})", re.I)
_LATER_COMPANY = re.compile(
    rf"(?P<between>(?:['’]s)?(?:\s+(?!(?:and|or|but|no|not|without|except|for|with|like|than|plus)\b)[\w'’-]+){{1,4}}?)(?P<words>{_JOINED}{_MORE_WHO})", re.I)
_BY_OR_LIKE = re.compile(r"\bby\s*(?:or|and|/|&)\s*(?:like|similar\s+to)\s+(?:the\s+)?$", re.I)
_AROUND = re.compile(
    r"\b(?:(?:buil[td]|building|cent(?:er|re)d|based|rooted|anchored|themed|revolv(?:es?|ing))\s+(?:(?:[\w-]+\s+){0,3}?)(?:around|on|upon|off(?:\s+of)?|in)|"
    r"(?:playlist|mix|set|something|songs|music|stuff)\s+around|in\s+the\s+(?:world|universe|orbit|realm)\s+of)\s+"
    r"(?:(?:the|a|early|late|old|classic|sound|music|style|world|vibe|energy|of)\s+)*(?:(?:[\w'-]+\s+){1,3}?(?:side|sound|work)\s+of\s+(?:the\s+)?)?$", re.I)
_IN_THEIR_LANE = re.compile(
    r"\b(?:in\s+(?:the|that)\s+(?:same\s+)?(?:lane|vein|spirit|mold|neighborhood|tradition)\s+(?:of|as)|(?:pairs?|go(?:es)?|sits?|fits?|belongs?)\s+(?:with|next\s+to|beside|alongside))\s+"
    r"(?:(?:the|early|late|old|classic|prime)\s+)*$", re.I)
_SIDE_LIKE = re.compile(
    r"\b(?:like|similar\s+to|(?:sounds?|feels?)\s+(?:like|close\s+to))\s+(?:(?:the|that|those|some|an?)\s+)?(?:[\w'&-]+\s+){0,4}?(?:(?:side|days|era|phase|songs|records|work|stuff|material|cuts|ballads|hits)\s+(?:of|from|by)|"
    r"(?:old|early|late|classic|prime|peak|vintage|young|(?:old|new)[\s-]school|(?:19|20)?\d0'?s))\s+$", re.I)
_JUST_LIKE = re.compile(r"\b(?:like|similar\s+to)\s+(?:the\s+)?$", re.I)
_THAT_SOUND = re.compile(r"\b(?:that|this|the\s+same|same|a\s+similar|similar|some\s+of\s+that)\s+(?:kind\s+of\s+)?(?:(?!(?:for|with|by|from|in|on|and|or|but|of|to|is|was)\b)[\w'-]+\s+){0,3}?$", re.I)
_SOUND = re.compile(r"(?:['’]s?)?(?:[\s-]+(?!(?:and|or|but|for|with|by|song|songs|playlist|in|on)\b)[\w'&-]+){0,3}?[\s-]+(?:sounds?|vibes?|feel(?:ing)?|energy|mood|aesthetic|atmosphere)\b", re.I)
_THEIR_VIBE = re.compile(r"(?:['’]s?)?\s+(?:(?:[\w'-]+\s+){0,2}?(?:era|days|phase|type)\s+(?:feel|sound|vibes?|energy|mood)\b)", re.I)
_VIBES = re.compile(r"(?:['’]s?)?\s+(?:vibes?|energy)\b(?!\s+only)", re.I)
_LEFT_OUT = re.compile(r"(?:\b(?:no|not|without|except|avoid|skip|minus|less|nothing)|n['’]t)\b(?:\s+[\w'-]+){0,4}\s*$", re.I)
_EVEN, _MOSTLY = 0.5, 0.7


def _company(prompt: str, one: Mention, last: Mention, until: int) -> tuple[float, tuple[int, int]]:
    before = prompt[:one.start]
    if found := _BY_OR_LIKE.search(before):
        return _EVEN, found.span()
    if not _LIKE.search(before) and not _likened(prompt, one):
        if found := _AND_COMPANY.match(prompt, last.end, until):
            return _MOSTLY if found["how"].lower() == "with" else _EVEN, found.span()
        if found := _LATER_COMPANY.match(prompt, last.end, until):
            return _MOSTLY if found["how"].lower() == "with" else _EVEN, found.span("words")
    if found := _AROUND.search(before) or (None if one.like else _VIBES.match(prompt, last.end)):
        return _EVEN, found.span()
    return 0.0, (0, 0)


def _lists(prompt: str, mentions: Sequence[Mention]) -> list[list[Mention]]:
    out: list[list[Mention]] = []
    for m in mentions:
        plain = not m.title and not m.collection
        if plain and out and not out[-1][-1].title and not out[-1][-1].collection and _LISTED_WITH.fullmatch(prompt[out[-1][-1].end:m.start]):
            out[-1].append(m)
        else:
            out.append([m])
    return out


def _likened(prompt: str, m: Mention) -> bool:
    before = prompt[:m.start]
    return bool(_SIDE_LIKE.search(before) or _IN_THEIR_LANE.search(before) or m.part and _JUST_LIKE.search(before) or _THAT_SOUND.search(before) and _SOUND.match(prompt, m.end) or _THEIR_VIBE.match(prompt, m.end))


def directions(prompt: str, mentions: Sequence[Mention]) -> tuple[str, list[Mention]]:
    """The artists a request asks for or compares to, and the text without those that others play."""
    others = holds(prompt, _OTHER_WORDS) and _OTHERS.search(prompt) is not None
    kept, asked, theirs, mine = [], set(), False, False
    shares: dict[int, float] = {}
    lists = _lists(prompt, mentions)
    for k, named in enumerate(lists):
        one, last = named[0], named[-1]
        if one.title or one.collection or _LEFT_OUT.search(prompt[:one.start]):
            continue
        until = next((m[0].start for m in lists[k + 1:] if not m[0].collection), len(prompt))
        share, (start, end) = _company(prompt, one, last, until)
        if share:
            prompt = prompt[:start] + " " * (end - start) + prompt[end:]
            shares |= {m.start: share for m in named}
    for m in mentions:
        before = prompt[:m.start]
        if m.title or m.collection:
            kept.append(m)
            continue
        if _PLAYED.search(before) and _ENOUGH.search(prompt[m.end:m.end + 160]):
            prompt = before + " " * (m.end - m.start) + prompt[m.end:]
            continue
        if m.start in shares:
            kept.append(replace(m, like=False, company=shares[m.start]))
            asked.add(m.name)
            continue
        taste = _TASTE.search(before) is not None
        theirs, mine = theirs or taste, mine or not m.like and _MINE.search(before) is not None
        if _ASKED.search(before) or _ONLY.match(prompt, m.end):
            asked.add(m.name)
        like = (others or taste or _ALREADY.search(before) or _NOT_ONLY.search(before)
                or _COVER_BAND.match(prompt, m.end) or _OR_OTHERS.match(prompt, m.end) or _likened(prompt, m))
        kept.append(replace(m, like=True) if like else m)
        if not like and not m.like and not refuses(re.split(r"[,.;:!?\n]", before)[-1]):
            asked.add(m.name)
    if theirs and mine:
        asked |= {m.name for m in kept if _TASTE.search(prompt[:m.start])}
    kept = [replace(m, like=False) if m.like and m.name in asked and not m.title else m for m in kept]
    return prompt, share_likes(prompt, kept)
