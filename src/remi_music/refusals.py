"""Tell what a request wants from what it refuses: "no rap, country or metal", "anything but Drake"."""

from __future__ import annotations

import re

from .names import MARK
from .wording import GAP, SKIP, STOP, phrases, split, styles, topic_names
from .years import MUSIC

NAME = f"[{chr(MARK)}-\uf8ff]"  # stands for an artist, a song or a collection found earlier
_REFUSAL = re.compile(r"""
    \b(?:(?:any|every)(?:thing|one|\ (?:genre|kind|artist))|all)\ (?:but|except)\b
  | \b(?:besides|(?:aside|apart|other|rather)\ (?:from|than)|instead\ of|except(?:\ for)?|exclud(?:e|ing))\b
  | \b(?:don't|dont|do\ not|doesn't|didn't|never|won't|wouldn't)\ (?:(?:really|even|ever|actually|want\ to|like\ to)\ )*
      (?:want|like|love|enjoy|need|include|play|add|use|put|give\ me|hear|do|care\ for|throw\ in)\b
  | \b(?:isn't|isnt|aren't|arent|wasn't|weren't|ain't|not|no|never|without|avoid|skip|less|minus|zero|nothing|leave\ out|
      stay\ away\ from|steer\ clear\ of|free\ of|(?:stop|quit)\ (?:playing|giving\ me)|ban)\b
  | (?P<feeling>\b(?:hate|hates|dislike|(?:can't|cannot|can\ not)\ stand|(?:sick|tired|bored)\ (?:of|with)|fed\ up\ with|
      allergic\ to|not\ a\ fan\ of)\b)
""", re.I | re.X)
_NOT_MINE = re.compile(r"([^,.;:!?\n]+?)\s+(?:is|are)(?:n't|nt|\s+not)\s+(?:really\s+|exactly\s+)?(?:my|our|his|her|their)\s+"
                       r"(?:thing|cup\s+of\s+tea|style|taste|vibe|jam|favou?rites?)\b", re.I)
# Words that look like a refusal and aren't one. They say nothing, unless they're a listed phrase ("can't sleep").
_FIXED = re.compile(
    r"\bnothing but\b|\bnot (?:just|only|sure|gonna|ready)\b|\b(?:no|not) one\b(?! singing)|\bno (?:idea|matter|worries|problem|reason|doubt|"
    r"limits?|rush|stopping)\b|\bnever(?:[\s-]ending| (?:mind|gonna|been|heard|gone|let|gets? old|stop|too late))\b|"
    r"\btrying (?:so hard )?not to(?: \w+){1,2}\b|\b(?:less|not) (?:boring|alone|lonely|awkward|painful)\b|"
    r"\bwithout (?:thinking|a care|waking|stopping|crying|falling)\b|\bcan(?:'?t|not) (?!stand\b)\w+\b", re.I)
_CLAUSE_END = re.compile(r"[,.;:!?\n]|\bbut\b|\bjust\b|\bonly\b|\binstead\b|\bplease\b|\band (?:lots|plenty|keep|make|mostly)\b|"
                         r"(?<!\bno )(?:\band )?\bmore\b(?! than)", re.I)
_SETTING = re.compile(r"\s+(?:for|while|when|during|because|since)\s", re.I)
_ITEM = r"[^\s,.;:!?\n]+(?:\s+(?!(?:and|or|nor|but|for|with|just|only|more|is|are)\b)[^\s,.;:!?\n]+){0,2}"
_ALSO = re.compile(rf"(?:,\s*{_ITEM})*,?\s*\b(?:or|nor)\s+(?:any\s+)?{_ITEM}(?=\s*(?:$|[,.;:!?\n]|\b(?:but|for|please|while|when)\b))", re.I)
_ALSO_NAMED = re.compile(rf"(?:\s*(?:,|&|\+|\b(?:and|or|nor)\b)+\s*(?:(?:and|or|nor)\s+)?{NAME})+(?!\s*(?:instead|only))", re.I)


def divide(text: str) -> tuple[str, list[str]]:
    """The request without what it refuses, and each stretch of text it refuses."""
    text = _FIXED.sub(_fixed, _NOT_MINE.sub(r"no \1", text))
    wanted, refused, start = [], [], 0
    for m in _REFUSAL.finditer(text):
        if m.start() < start or _subject(text, m.start()):
            continue  # "songs about not giving up"
        stop = _end(text, m.end())
        if m["feeling"] and not _musical(text[m.end():stop]):
            continue  # "I hate my job" isn't about the music
        before = text[start:m.start()]
        wanted.append(re.sub(r"\b(?:i|we|that|which|who)(?:\s+\w+)?\s*$", "", before, flags=re.I) if m["feeling"] else before)
        refused.append(text[m.end():stop])
        start = stop
    return f" {GAP} ".join([*wanted, text[start:]]), refused


def subject_end(text: str, at: int) -> int:
    """Where a listed subject that starts here ends, or here if none does."""
    at = re.compile(rf"\s*(?:(?:{'|'.join(SKIP)})\s+)*", re.I).match(text, at).end()
    end, hit = at, topic_names().at(split(text[at:]), 0)
    while hit and len(split(text[at:end])) < hit[0]:
        end = re.compile(r"[^\w&+$]*[\w&+$]+(?:['’]\w+)*").match(text, end).end()
    return end


def _subject(text: str, at: int) -> bool:
    """Whether the word here is part of what songs are about: "rock and roll will never die"."""
    about = list(re.finditer(r"\babout\s+", text[:at], re.I))
    return bool(about) and (subject_end(text, about[-1].end()) > at or len(text[about[-1].end():at].split()) < 2)


def _fixed(m: re.Match) -> str:
    words = split(m.string[m.start():m.start() + 80])
    hits = [table.at(words, 0) for table in (phrases(), topic_names())]
    return m[0] if any(hit and hit[0] > 1 for hit in hits) else f" {GAP} "


def _end(text: str, at: int) -> int:
    """Where a refusal ends: with its clause, or with the list it starts ("no rap, country or metal")."""
    stop = _CLAUSE_END.search(text, at)
    stop = stop.start() if stop else len(text)
    first = text[at:stop]
    for m in _SETTING.finditer(first):  # "no sad songs for my party" wants the party. "no songs for kids" doesn't.
        if any(w not in STOP and w not in SKIP for w in split(first[:m.start()])):
            return at + m.start()
    if re.search(rf"{NAME}\s*$", first):
        named = _ALSO_NAMED.match(text, stop)
        return named.end() if named and _joined(text, named) else stop
    listed = _ALSO.match(text, stop)
    whole = listed and re.search(rf"\b{MUSIC}\s*$", first, re.I) and not re.search(rf"\b{MUSIC}\s*$", listed[0], re.I)
    return listed.end() if listed and not whole else stop  # "no sad songs, upbeat or happy" ends at the comma


def _joined(text: str, m: re.Match) -> bool:
    """Whether names after "no X" belong to it: "X, Y or Z", or a list that ends the request."""
    return bool(re.search(r"\b(?:and|or|nor)\b|&", m[0], re.I) or not text[m.end():].strip(" .!?"))


def _musical(text: str) -> bool:
    return bool(re.search(rf"{NAME}|\b{MUSIC}\b", text, re.I) or styles().find(text)[0])
