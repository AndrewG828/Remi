"""Tell artists a request asks for from those it only mentions: a sister's favorite, what neighbours play."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from .names import Mention, share_likes
from .wording import holds

_PEOPLE = (r"(?:(?i:she|he|they|who|everyone|everybody|someone|somebody|people|mom|mum|dad|grandma|grandpa|"
           r"(?:my|our|his|her|their|the)\s+(?:[\w-]+\s+)?[\w-]+)|[A-Z][a-z]+)")
_OFTEN = r"(?:(?:really|always|still|just|also|absolutely|totally|only|mostly|constantly|keeps?|both|all)\s+)*"
# What somebody else likes is a direction: "my sister loves Taylor Swift and my brother loves Metallica".
_TASTE = re.compile(rf"(?:^|[\s,.;:]){_PEOPLE}\s+{_OFTEN}(?:loves?|likes?|adores?|listens?\s+to|(?:is|are)\s+{_OFTEN}"
                    r"(?:a\s+(?:huge\s+|big\s+|massive\s+)?fan\s+of|into|obsessed\s+with))\s+(?:the\s+)?$")
_NOT_ONLY = re.compile(r"\bnot\s+(?:just|only|always|all)\s+(?:the\s+)?$", re.I)
_COVER_BAND = re.compile(r"\s+(?:cover|tribute)\s+(?:band|act)s?\b", re.I)
# So is any artist next to "other bands", "I already have" or "that kind of harmonies".
_OTHERS = re.compile(
    r"(?<!\bnot the )(?<!\bno )\b(?:other|new|more|different|similar)\s+(?:[\w&'-]+\s+){0,2}?(?:bands?|artists?|singers?|groups?|rappers?|musicians?|acts?)\b"
    r"(?!\s+(?:by|like)\b)|\b(?:i|we)(?:['’]ve|\s+have)?\s+already\s+(?:have|know|own|heard|got)\b|"
    r"\bin\s+that\s+(?:direction|vein|style|spirit)\b|\balong\s+(?:those|the\s+same)\s+lines\b|"
    r"\bthat\s+kind\s+of\s+(?:[\w-]+\s+)?(?:voices?|sound|music|energy|vibe|harmonies|stuff)\b", re.I)
_OTHER_WORDS = ("other", "new ", "more ", "different", "similar", "already", "that ", "along")
# What others put on is what this listener wants a break from: "my neighbour plays Rammstein, I need something peaceful".
_PLAYED = re.compile(
    rf"(?:^|[\s,.;:]){_PEOPLE}(?:\s+(?:at|in)\s+(?:the\s+|my\s+|our\s+)?\w+)?\s+{_OFTEN}(?:plays?|playing|puts?\s+on|putting\s+on|"
    r"blasts?|blasting|blares?|blaring)\s+(?:(?:the\s+(?:worst|same)|nothing\s+but)\s+)?$")
_ENOUGH = re.compile(
    r"\b(?:driv(?:es|ing)\s+(?:me|us)\s+\w+|(?:i['’]?m|i\s+am|we['’]?re)\s+(?:going\s+)?(?:crazy|nuts|mad|insane|sick\s+of\s+it)|"
    r"something\s+(?:else|different|peaceful|quiet|calm\w*|softer)|recover|escape|a\s+break|can['’]?t\s+stand|hate\s+it|drown\s+\w+\s+out)\b",
    re.I)


def directions(prompt: str, mentions: Sequence[Mention]) -> tuple[str, list[Mention]]:
    """The artists a request asks for or compares to, and the text without those that others play."""
    others = holds(prompt, _OTHER_WORDS) and _OTHERS.search(prompt) is not None
    kept = []
    for m in mentions:
        before = prompt[:m.start]
        if m.title or m.collection:
            kept.append(m)
        elif _PLAYED.search(before) and _ENOUGH.search(prompt[m.end:m.end + 160]):
            prompt = before + " " * (m.end - m.start) + prompt[m.end:]
        else:
            like = others or _TASTE.search(before) or _NOT_ONLY.search(before) or _COVER_BAND.match(prompt, m.end)
            kept.append(replace(m, like=True) if like else m)
    return prompt, share_likes(prompt, kept)
