from __future__ import annotations

import re
from collections.abc import Callable

from .refusals import NAME, refuses
from .wording import GAP, holds, phrases, split, styles
from .years import MUSIC

_FROM = {
    "africa": "african", "america": "american", "argentina": "argentine", "australia": "australian", "brazil": "brazilian",
    "britain": "british", "canada": "canadian", "china": "chinese", "colombia": "colombian", "cuba": "cuban", "england": "british",
    "france": "french", "germany": "german", "ghana": "ghanaian", "india": "indian", "ireland": "irish", "israel": "israeli",
    "italy": "italian", "jamaica": "jamaican", "japan": "japanese", "korea": "korean", "south korea": "korean", "mexico": "mexican",
    "nigeria": "nigerian", "norway": "norwegian", "portugal": "portuguese", "russia": "russian", "scotland": "scottish",
    "spain": "spanish", "sweden": "swedish", "taiwan": "taiwanese", "thailand": "thai", "turkey": "turkish",
    "the uk": "uk", "the south": "southern", "the west coast": "west coast", "the east coast": "east coast",
    "the bay area": "bay area", "the netherlands": "dutch", "the philippines": "filipino", "new york city": "new york",
}
_PLACED = re.compile(r"\b(?P<what>[a-z&][\w&'-]*(?:\s+[a-z&][\w&'-]*){0,2})\s+(?:(?:straight\s+|coming\s+)?(?:from|out\s+of))\s+"
                     r"(?P<place>(?:the\s+)?[^\W\d][\w'-]*(?:\s+[^\W\d][\w'-]*){0,2})", re.I)
_ACTS = r"(?:artists?|bands?|singers?|groups?|rappers?|acts?|producers?|djs?|songs?|tracks?|music|stuff|someone|people)"
_SOUNDS_LIKE = re.compile(rf"\b({_ACTS})\s+(?:(?:that|who|which)\s+)?(?:sounds?|feels?)\s+like\b(?=\s+(?:[\w'-]+\s+){{0,4}}?{NAME})", re.I)
_BEFORE = re.compile(r"\b(?:from\s+)?(?:back\s+)?(?:before\s+(?:the\s+|all\s+the\s+)?|pre-)(?P<what>[\w&'-]+(?:\s+[\w&'-]+){0,2}?)"
                     r"(?P<wave>\s+(?:wave|era|boom|craze|explosion|takeover|thing|trend|days))?"
                     r"(?P<rest>\s+(?:took\s+over|blew\s+up|hit|happened|came\s+along|got\s+big|started))?(?=[\s,.;:!?]|$)", re.I)
_LANGUAGE_WORK = re.compile(r"\b(?:study(?:ing)?|learn(?:ing)?|practi[cs](?:e|ing)|teach(?:ing)?|improv(?:e|ing))\s+(?:(?:my|some|a\s+(?:bit|little)\s+of|speaking)\s+)*"
                            r"(?P<one>spanish|french|german|italian|portuguese|japanese|korean|mandarin|chinese|arabic|hindi|russian|turkish|greek|swedish|dutch)\b", re.I)
_AWAKE = re.compile(r"\b(?:(?:without|and\s+not|not)\s+(?:falling|fall|drifting|nodding)\s+(?:asleep|off)|(?:won['’]?t|doesn['’]?t|not\s+going\s+to|without)\s+"
                    r"(?:put(?:ting)?|make|making|send(?:ing)?)\s+(?:me|us)\s+(?:to\s+sleep|(?:feel\s+)?(?:sleepy|drowsy))|(?:without|not)\s+(?:getting|feeling)\s+(?:sleepy|drowsy))\b", re.I)
_BEYOND_HITS = re.compile(r"\b(?:and\s+|but\s+)?(?:not|n['’]t)\s+(?:just|only|all)\s+(?:the\s+|their\s+|his\s+|her\s+)?"
                          r"(?:(?:big|biggest|obvious|radio|same|usual|famous|main|popular|greatest)\s+)*(?:hits?|singles?|ones\s+everyone\s+knows)\b", re.I)
_SLOWLY = re.compile(r"\b(?P<how>slowly|quickly|softly|quietly|loudly)(?=\s*(?:$|[,.;:!?\n]|\b(?:to|at|with|while|for|and|in|on)\b))", re.I)
_TOO_BOTH = re.compile(r"\b(?P<no>not|nothing|isn['’]?t|aren['’]?t|ain['’]?t|(?:does|do|did|wo)n['’]?t\s+(?:sound|feel|get|be))\s+(?P<how>too|overly|super|very|so|all\s+that)\s+"
                       r"(?P<a>[a-z-]+)\s*(?:,\s*)?(?:or|and|nor)\s+(?:(?:too|overly|super|very|so)\s+)?(?P<b>[a-z-]+)\b", re.I)
_SOUNDING = re.compile(r"\b(?P<what>[a-z]+)[\s-]+(?:sounding|leaning)\b(?!\s+by)", re.I)
_SAME_LANE = re.compile(rf"({NAME}[^.;!?\n]*?)\b(?:that|the)\s+same\s+[\w&'-]+(?:\s+[\w&'-]+)?\s+(lane|vein|world|scene|space|pocket)\b", re.I)
_DATED = re.compile(r"\b(?P<how>(?:not|isn['’]?t|aren['’]?t|nothing)\s+(?:too|overly|that|super|very|so)|nothing|no)\s+(?:retro|vintage|dated|old[\s-]?school|throwback)"
                    r"(?:[\s-]+(?:sounding|leaning|feeling))?(?=\s*(?:$|[,.;:!?\n]|\b(?:but|please|for|and|or)\b))", re.I)
_JAZZY = re.compile(r"\bjazzy\b", re.I)
_POLISHED = re.compile(r"\bpolished\b|\b(?:(?:sounds?|feels?)\s+)expensive\b|\bexpensive[\s-]+(?:sounding|feeling)\b", re.I)
_CINEMATIC = re.compile(r"\bcinematic\b", re.I)

_GEN = re.compile(r"\b(?:first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)[\s-]gen(?:eration)?(?P<who>[\s-]+(?:girl|boy)[\s-]*(?:groups?|bands?))?(?=[\s-]*(?:$|[,.!?])|[\s-]+(?:[\w-]+\s+){0,2}?"
                  r"(?:style|girl|boy|idols?|groups?|hits|songs?|tracks?|playlist|mix|sound|vibes?|classics|bangers|dance|pop|era)\b)", re.I)
_OTHER_GEN = re.compile(r"\bk[\s-]?(?:pop|rap|hip|r&b|rock|indie)|\bkorean?\b|\bj[\s-]?pop|\bgen(?:eration)?[\s-]+(?:\w+\s+)?(?:college|student|immigrant|american|[a-z]+ese|[a-z]+ian|kid|ipod)|"
                        r"\b(?:rock|metal|emo|punk|rap|hip[\s-]?hop|country|grunge|techno|house|disco|jazz|blues|folk|latin|reggaeton|indie|soul)\b", re.I)


def _generation(m: re.Match) -> str:
    if _OTHER_GEN.search(m.string):
        return m[0]
    return f"k-pop{m['who']}, {m[0][:-len(m['who'])]}" if m["who"] else f"{m[0]} k-pop"


def _known(text: str) -> bool:
    words = split(text)
    hit = styles().at(words, 0) if words else None
    return bool(hit) and hit[0] == len(words)


def _placed(m: re.Match) -> str:
    what, place = split(m["what"]), m["place"].split()
    for n in range(len(place), 0, -1):
        said = " ".join(place[:n]).lower()
        named = _FROM.get(said) or _FROM.get(said.removeprefix("the ")) or said.removeprefix("the ")
        for k in range(len(what)):
            style = " ".join(what[k:])
            if _known(f"{style} from {said}"):
                return m[0]
            if _known(style) and _known(f"{named} {style}"):
                return " ".join([*what[:k], named, style, *place[n:]])
    return m[0]


def _before(m: re.Match) -> str:
    ahead = re.split(r"[\s,.;:!?]", m.string[m.end():].strip(), maxsplit=1)[0]
    told = m["wave"] or m["rest"] or m[0].lower().startswith("pre-") or not ahead
    return f", no {m['what']}, " if told and _known(m["what"]) and not phrases().at(split(m["what"]), 0) else m[0]


def _too_both(m: re.Match) -> str:
    felt = all(phrases().at([w], 0) or styles().at([w], 0) for w in split(f"{m['a']} {m['b']}"))
    return f"{m['no']} {m['how']} {m['a']}, {m['no']} {m['how']} {m['b']}" if felt else m[0]


def _awake(m: re.Match) -> str:
    return "upbeat" if re.search(r"\b(?:stud|read|homework|learn|work|cod|writ|in spanish)", m.string, re.I) else "staying awake at night"


def _sounding(m: re.Match) -> str:
    return m["what"] if phrases().at([m["what"].lower()], 0) else m[0]


def _cinematic(m: re.Match) -> str:
    others = [style.labels[0] for *_, style in styles().find(f"{m.string[:m.start()]} , {m.string[m.end():]}")[0]]
    film = re.match(rf"\s+(?:{MUSIC}|scores?|soundtracks?)\b", m.string[m.end():], re.I)
    return "epic" if (others and "film score" not in others and "orchestral" not in others or re.search(NAME, m.string)) and not film else m[0]


_WAYS: tuple[tuple[tuple[str, ...], re.Pattern, str | Callable[[re.Match], str]], ...] = (
    (("from", "out of"), _PLACED, _placed),
    (("like",), _SOUNDS_LIKE, r"\1 like"),
    (("before", "pre-"), _BEFORE, _before),
    (("stud", "learn", "practi", "teach", "improv"), _LANGUAGE_WORK, lambda m: f"{m[0][:m.start('one') - m.start()]}, in {m['one']}"),
    (("sleep", "drowsy", "off"), _AWAKE, _awake),
    (("hit", "single", "ones everyone"), _BEYOND_HITS, " deep cuts "),
    (("ly",), _SLOWLY, lambda m: {"quickly": "fast", "slowly": "slow", "softly": "soft", "quietly": "quiet", "loudly": "loud"}[m["how"].lower()]),
    (("gen",), _GEN, _generation),
    ((" or ", " and ", " nor "), _TOO_BOTH, _too_both),
    (("same",), _SAME_LANE, r"\1that same \2"),
    (("retro", "vintage", "dated", "school", "throwback"), _DATED, r"\g<how> old"),
    (("sounding", "leaning"), _SOUNDING, _sounding),
    (("jazzy",), _JAZZY, lambda m: "jazzy smooth" if re.search(NAME, m.string) else m[0]),
    (("polished", "expensive"), _POLISHED, lambda m: "polished" if refuses(m.string[:m.start()]) else "sleek"),
    (("cinematic",), _CINEMATIC, _cinematic),
)


def reword(text: str) -> str:
    for parts, pattern, use in _WAYS:
        if holds(text, parts):
            text = pattern.sub(use, text)
    return text.replace(f" {GAP} {GAP} ", f" {GAP} ")
