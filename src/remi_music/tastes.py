"""Tell artists a request asks for from those it only mentions: a sister's favorite, what neighbours play."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from .names import Mention, share_likes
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
_AND_OTHERS = re.compile(r"\s*,?\s*(?:and|&|or)\s+(?:other|more)\s+(?:[\w&'-]+\s+){0,3}?(?:bands|artists|singers|groups|rappers|musicians|acts)\b", re.I)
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


def directions(prompt: str, mentions: Sequence[Mention]) -> tuple[str, list[Mention]]:
    """The artists a request asks for or compares to, and the text without those that others play."""
    others = holds(prompt, _OTHER_WORDS) and _OTHERS.search(prompt) is not None
    kept, asked, theirs, mine = [], set(), False, False
    for m in mentions:
        before = prompt[:m.start]
        if m.title or m.collection:
            kept.append(m)
            continue
        if _PLAYED.search(before) and _ENOUGH.search(prompt[m.end:m.end + 160]):
            prompt = before + " " * (m.end - m.start) + prompt[m.end:]
            continue
        taste = _TASTE.search(before) is not None
        theirs, mine = theirs or taste, mine or not m.like and _MINE.search(before) is not None
        if _ASKED.search(before) or _ONLY.match(prompt, m.end):
            asked.add(m.name)
        like = (others or taste or _ALREADY.search(before) or _NOT_ONLY.search(before)
                or _COVER_BAND.match(prompt, m.end) or _AND_OTHERS.match(prompt, m.end))
        kept.append(replace(m, like=True) if like else m)
        if not like and not m.like and not refuses(re.split(r"[,.;:!?\n]", before)[-1]):
            asked.add(m.name)
    if theirs and mine:
        asked |= {m.name for m in kept if _TASTE.search(prompt[:m.start])}
    kept = [replace(m, like=False) if m.like and m.name in asked and not m.title else m for m in kept]
    return prompt, share_likes(prompt, kept)
