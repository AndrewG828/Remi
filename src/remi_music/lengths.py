"""Read how long a mix and its songs should be, how it should build or wind down, and its tempo."""

from __future__ import annotations

import re

from .models import Facets
from .wording import blank, holds
from .years import MUSIC

_NUMBERS = {"half an": .5, "half": .5, "an": 1, "a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty five": 45, "sixty": 60, "ninety": 90,
            "a couple of": 2, "couple of": 2, "a couple": 2, "a few": 3}
_N = rf"(?:\d+(?:\.\d+)?|{'|'.join(sorted(_NUMBERS, key=len, reverse=True))})"
COUNTS = {"twenty five": 25, "thirty five": 35, "a handful of": 5, "a dozen": 12, "two dozen": 24, "three": 3, "four": 4, "five": 5, "six": 6,
          "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
          "fifty": 50, "a hundred": 100}
_NOT_COUNTED = (r"(?:minutes?|mins?|hours?|hrs?|bpm|years?|yrs?|am|pm|a\.m|p\.m|percent|degrees?|miles?|km|k|reps?|people|guests|days?|weeks?|months?|"
                r"or|to|and|from|for|by|with|gen|step|piece|star|string|chord|part|bar|bit|leaf|pack|feet|foot|lives|stages|deadly)")
_COUNT = re.compile(rf"(?<![\w'’.:#$-])(?<!\btop )(?<!\bsame )(?P<n>\d{{1,3}}|{'|'.join(COUNTS)})\b(?![%°.:])[\s-]+(?:(?!{_NOT_COUNTED}\b)[\w&'’-]+\s+){{0,3}}?"
                    r"(?:songs?|tracks?|tunes?|bangers|hits|anthems|classics|ballads)\b|\b(?:top|(?:playlist|mix|list) of) (?P<top>(?!40\b)\d{1,3})\b(?!\s+(?:minute|hour|year))", re.I)
_NOT_COUNTS = re.compile(
    rf"\b(?:\d{{1,3}}|{'|'.join(COUNTS)}|one|two|a)\s+(?:songs?|tracks?)\s+(?:(?:max|maximum|at most)\s+)?(?:per\s+\w+|each(?=\s+(?:from|by|of|for)\b)|"
    r"(?:by|from|of|for)\s+(?:each|every|the same|any (?:one|single)|one|a single))\b|"
    r"(?:\bnumber|\bno\.?|#)\s*(?:1|one)\b|\b(?:first|last|final|opening)\s+(?:\d{1,2}|few|couple)\s+(?:songs?|tracks?)\b|"
    r"\b(?:i'?m|i am|he'?s|she'?s|is|are|turn(?:s|ing|ed)?|aged?|was)\s+\d{1,2}\b|"
    r"\b(?:my|our|his|her|their|have|has|got|with)\s+\d{1,2}\b(?=\s+(?:kids?|children|sons?|daughters?|friends?|dogs?|cats?|years?|favou?rites?)\b)", re.I)
_EACH = re.compile(
    rf"(?P<no>\b(?:no|not|nothing|never|without|skip|avoid|isn't|aren't)\s+(?:(?:{MUSIC}|anything|any|that's|that|are|is)\s+)*)?"
    r"\b(?P<way>under|less than|shorter than|below|up to|at most|over|more than|longer than|above|at least|around|about|roughly)\s+"
    rf"(?P<n>{_N})[\s-]*(?P<unit>minutes?|mins?|hours?|hrs?)\b(?P<each>\s+(?:long\s+)?(?:each|songs?|tracks?)\b)?", re.I)
_LONG_SONGS = re.compile(rf"(?P<no>\b(?:no|not|without|never|avoid|skip|leave out|sick of|tired of|hate)\s+(?:any\s+|more\s+)?)?\b(?P<n>{_N})[\s-]*(?:minutes?|mins?)"
                         r"(?P<plus>\+|[\s-]+plus\b)?(?:[\s-]+long)?(?=\s+(?:(?P<kind>[\w&'-]+)\s+)?(?:songs|tracks|jams|epics|pieces|cuts)\b)", re.I)
_LENGTHY = re.compile(r"(?P<no>(?:\b(?:no|not|without|never|avoid|skip|leave out|sick of|tired of|hates?|too)|n['’]?t (?:want|like|play|need|add|include))\s+(?:any\s+|more\s+|overly\s+)?)?"
                      r"\b(?:really |very |extra |super )?(?:long|lengthy|extended)\s+(?:songs|tracks|jams|pieces)\b", re.I)
_SONGS = r"(?:songs|tracks|tunes|bangers|anthems|ballads|jams|ones)"
_LONGER = re.compile(rf"\blonger\s+{_SONGS}\b", re.I)
_BRIEF = re.compile(r"\b(?:really |very |extra |super |only |just )*(?:short|shorter)(?:(?:,|\s+and|\s+&)?\s+(?:sweet|simple|little|snappy|quick))*"
                    r"(?P<how>(?:(?:,|\s+and|\s+&)?\s+(?:punchy|fast|slow|catchy|happy|sad|upbeat|fun|loud|chill|love|pop|rock|punk|"
                    r"indie|rap|country|folk|jazz|metal|soul))*)"
                    rf"\s+(?={_SONGS}\b)", re.I)
_ACTS = r"(?:artists?|bands?|singers?|rappers?|acts?|groups?|musicians?)"
_PER_ARTIST = re.compile(
    rf"\b(?:(?:only|just|max(?:imum)?(?: of)?|at most|no more than|up to|limit(?: of| to| it to)?)\s+)*(?P<n>\d|one|two|three|four|five|a single|a)\s+(?:{MUSIC}\s+)?"
    rf"(?:max(?:imum)?\s+)?(?:per|by each|from each|for each|by every|from every|by any one|from any one)\s+{_ACTS}\b|"
    rf"\b(?:no|not|without|don'?t|never|avoid)\s+(?:any\s+)?(?:(?:repeat(?:ed|ing|s)?|duplicat\w+|double|doubling up on|the same|same)\s+(?:of\s+|the\s+|any\s+|same\s+)*{_ACTS}"
    rf"(?:\s+(?:twice|again|more than once))?|{_ACTS}\s+(?:twice|repeats?|repeated|repeating|more than once))\b|"
    rf"\b(?:all|every|each)\s+(?:{MUSIC}\s+)?(?:(?:is|are|should be|has to be|must be|by|from|to be|one)\s+)*(?:an?\s+)?different\s+{_ACTS}\b|"
    rf"\b(?:an?\s+)?different\s+{_ACTS}\s+(?:(?:for|on|with)\s+)?(?:each|every)(?:\s+(?:{MUSIC}|one|time))?\b|\b(?:as )?many different {_ACTS}(?: as possible)?\b|"
    rf"\b(?:more|greater|bigger|lots of|a lot of|plenty of)\s+(?:variety|diversity|variation|different {_ACTS})\b(?:\s+(?:of|in)\s+(?:the\s+)?{_ACTS})?|"
    rf"\bmix up the {_ACTS}\b|\b(?:wide |good )?variety of {_ACTS}\b", re.I)
_ACTIVITY = re.compile(r"clean|work|run|jog|walk|shower|driv|commut|yoga|stretch|meditat|nap|sleep|dinner|cook|study|warm|cool|ride|cardio|gym|"
                       r"morning|break|dance|party", re.I)
_FEW = "|".join(k for k in _NUMBERS if " " not in k and k not in ("a", "an", "half"))
_SAID = (
    (re.compile(rf"\b(\d+|{_FEW})(?:\s+and\s+a\s+half|\s+1/2|½)(?=[\s-]*(?:hours?|minutes?|mins?)\b)", re.I), lambda m: f"{_number(m[1]) + .5}"),
    (re.compile(r"\b(\d+|an?)\s+hours?\s+and\s+a\s+half\b", re.I), lambda m: f"{_number(m[1]) + .5} hours"),
    (re.compile(r"\b(\d{1,2})\s*h(?:our|r)?s?\s*([0-5]\d)\b(?:\s*(?:m|mins?|minutes?)\b)?|\b(\d{1,2}):([0-5]\d)\s*(?:hours?|hrs?)\b", re.I),
     lambda m: f"{60 * int(m[1] or m[3]) + int(m[2] or m[4])} minutes"),
    (re.compile(r"(?:^\s*|(?<=[,.;:!?]\s)|\b(?:an?|one|my|our|the|this|for)\s+)hour[\s-]long\b", re.I), lambda m: " 1 hour"),
    (re.compile(r"\b(\d+)\+[\s-]*min(?:ute)?s?\b", re.I), lambda m: f"at least {m[1]} minutes each"),
    (re.compile(r"\b(\d{2,3})\s*(?:seconds|secs?)\b", re.I), lambda m: f"{int(m[1]) / 60:.2f} minutes"),
    (re.compile(r"(?<![\d:])(\d{1,2}):([0-5]\d)(?!\s*(?:am|pm|a\.m|p\.m|[:\d]))", re.I), lambda m: f"{int(m[1]) + int(m[2]) / 60:.2f} minutes"),
    (re.compile(r"\b(?:(max(?:imum)?(?: of)?|min(?:imum)?(?: of)?)\s+)?(\d+(?:\.\d+)?)\s*(?:minutes?|mins?)\s+(or\s+(?:less|under|shorter|more|longer|over)|"
                r"and\s+(?:under|up|over)|max(?:imum)?|minimum|tops)\b(?:\s+(?:each|per\s+(?:song|track)))?", re.I),
     lambda m: f"{'at least' if re.search('longer|more|over|min|up', m[1] or m[3], re.I) else 'at most'} {m[2]} minutes each"),
    (re.compile(r"\b(?:(max(?:imum)?)|min(?:imum)?)\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*(?:minutes?|mins?)\b(?:\s+(?:each|per\s+(?:song|track)))?", re.I),
     lambda m: f"{'at most' if m[1] else 'at least'} {m[2]} minutes each"),
)
_BETWEEN = re.compile(rf"\b(?:between\s+)?(\d|{_FEW})\s*(?:-|–|to|and)\s*(\d|1[0-2]|{_FEW})[\s-]*(?:minutes?|mins?)\b(?:\s+long\b)?", re.I)
_TIME = re.compile(rf"(?<!\bin )(?<!\bevery )(?:(?<!\blast )|(?<=\bto last ))\b(?!(?:\d+|\w+)[\s-]*(?:hours?|hrs?|h|minutes?|mins?) (?:of sleep(?! (?:{MUSIC}|sounds?|noise)\b)|ago|late|early|away|till?|until|before|left|shift)\b)"
                   rf"(?:(?P<h>{_N})(?:[\s-]*(?:hours?|hrs?)|(?<=\d)\s?h)\b(?P<half>\s+and\s+a\s+half)?(?:\s*(?:and\s+|,\s*)?(?P<m>\d+)\s*(?:minutes?|mins?|m)\b)?|"
                   rf"(?P<only>{_N})[\s-]*(?:minutes?|mins?)\b)", re.I)
_DIGIT = re.compile(r"\d")
_LONGEST_SONG = 12

_LOW = r"(?:slow|soft|quiet|calm|mellow|chill|easy|low|gentle|sad|sleepy|relax|acoustic|ballads?|peaceful)\w*"
_HIGH = r"(?:hype|fast|loud|high(?!\s+school)|upbeat|energetic|strong|big|bangers?|party|intense|heavy|hard|pumped|wild)\w*"
_WITH = r"(?:(?:off|out|up|with|on|it|the|things|a|an|something|some|really|nice|and|more|songs?|music)\s+)*"
_STARTS = re.compile(rf"\b(?:start|begin|open|kick)(?:s|ing|ning)?\s+{_WITH}(?:(?P<low>{_LOW})|(?P<high>{_HIGH}))\b(?:\s+{MUSIC}\b)?", re.I)
_ENDS = re.compile(rf"\b(?:end|finish|clos)(?:e|es|s|ing)?\s+{_WITH}(?:(?P<low>{_LOW})|(?P<high>{_HIGH}))\b(?:\s+{MUSIC}\b)?", re.I)
_RISES = re.compile(r"\bbuild(?:s|ing)?\s+(?:up|to|into)\b|\band builds?\b|\bramp(?:s|ing)?\s+up\b|\bgets?\s+(?:faster|louder|bigger|harder|more (?:intense|hype|upbeat|energetic))\b|"
                    r"\bslow build\b|\bcrescendo\w*\b|\b(?:gradually|slowly|steadily|getting) (?:faster|louder|bigger|harder|more|build\w*|increas\w*|speed\w* up)\b|"
                    r"\b(?:increasing|rising) (?:energy|tempo|intensity)\b", re.I)
_FALLS = re.compile(r"(?:\b(?:then|and|slowly|gradually|before)|,)\s+(?:(?:slowly|gradually|we|it|to)\s+)*(?:wind|calm|slow|cool|mellow)\w*\s+(?:it\s+|things\s+)?(?:down|out)\b|"
                    r"\bshould\s+(?:slowly\s+)?(?:wind|calm|slow|cool)\s+down\b|"
                    r"\b(?:gets?|getting|gradually|slowly)\s+(?:slower|calmer|softer|quieter|sleepier|mellower)\b|"
                    r"\b(?:slows?|winds?|calms?|cools?|mellows?)[\s-]?down (?:at|by|towards?|near) the end\b|"
                    r"\b(?:last|final) (?:(?:few|couple|\d+) )?(?:songs?|tracks?) (?:should be |are |is )?(?:slow|calm|mellow|chill|soft|quiet)\w*", re.I)
_FLAT = re.compile(r"\b(?:don'?t|do not|doesn'?t|never)\s+(?:slow(?:ly)?\s+)?(?:start|begin|open|end|finish|close|build|slow|wind|calm|ramp)\w*"
                   r"(?:[\s-]+(?!and\b|but\b|then\b)[\w']+){0,5}|\b(?:no|without a|without any)\s+(?:slow\s+)?(?:build|wind|ramp|cool|calm|slow)[\s-]*(?:ups?|downs?)\b|"
                   r"\b(?:no|without a|without any)\s+slow\s+(?:start|build|ending|intro|outro)\w*|\bstart\s+(?:to|2)\s+finish\b", re.I)
_FROM_TO = re.compile(rf"\b(?:from\s+)?(?:(?P<low>{_LOW})|(?P<high>{_HIGH}))(?:\s+(?:energy|first|{MUSIC}))?\s*(?:to|(?:,\s*)?(?:and then|then|into))\s+"
                      rf"(?(low)(?:{_HIGH}|happy|dance)|{_LOW})\b(?! to\b)", re.I)
_AT_FIRST = re.compile(rf"\b(?:(?P<low>{_LOW})|(?P<high>{_HIGH}))(?:\s+{MUSIC})?\s+(?:at first|at the (?:start|beginning)|in the beginning|initially|"
                       rf"to (?:start|begin)(?:\s+(?:with|off))?),?\s+(?:(?:and|then|but|before|get(?:s|ting)?|it|goes|turning|becoming|more|something|"
                       rf"really|very|up|into|to|later|on|with)\s+)+(?(low)(?:{_HIGH}|energy|happy|dance\w*)|{_LOW})\b"
                       rf"(?:\s+(?:at|by|towards?|near)\s+the\s+end)?", re.I)
_WAY = (r"(?:(?P<low{0}>over|above|at least|more than|faster than|min(?:imum)?(?: of)?)|(?P<high{0}>under|below|less than|slower than|up to|at most|"
        r"max(?:imum)?(?: of)?)|around|about|roughly|exactly|between|from|at|of)")
_BPM = (r"(?P<n{0}>\d{{2,3}})(?P<plus{0}>\s*\+)?(?:\s*(?:-|–|to|and)\s*(?P<m{0}>\d{{2,3}}))?")
_OR_MORE = r"(?:\s+(?:or|and)\s+(?:(?P<up{0}>faster|above|up|over|higher|more)|(?P<down{0}>slower|below|down|under|lower|less))\b)?"
_BEATS = r"(?:bpm|spm|(?:beats?|steps?)\s+(?:per|a)\s+min(?:ute)?)\b"
_TEMPO = re.compile("|".join((
    rf"(?:\b{_WAY}\s+|~\s*)?(?<![\d:]){_BPM}[\s-]*{_BEATS}{_OR_MORE}".format(1),
    rf"\b(?:tempo|bpm|cadence|spm)\b\s*:?\s*(?:(?:of|is|at)\s+)?(?:{_WAY}\s+|~\s*)?{_BPM}\b(?!\s*(?:s\b|songs?|tracks?)){_OR_MORE}".format(2))), re.I)


_HALF_TIME = re.compile(r"\b(?:(?P<fast>drum (?:and|n|&) bass|dnb|jungle|dubstep|footwork)|trap|drill|hip[\s-]?hop|rap|reggaeton)\b", re.I)
_SHAPED = re.compile(rf"\b(?P<songs>{MUSIC}|pieces|ballads|anthems|post[\s-]rock|ones?|something)\s+(?:that|which|where it)\s+(?:\w+\s+){{0,2}}?"
                     r"(?:(?:starts?|begins?)\s+(?:out\s+|off\s+)?(?:slow|soft|quiet|calm|small|gentle)\w*[\s,]+(?:and|then|but)[\w\s]*?\b"
                     r"(?:build|explod|get|grow|end|erupt|become|turn)\w*|(?:slowly |gradually )?builds?\b(?=\s*(?:$|[^\w\s]|(?:up|to|into|in|and|over|then|for|but|with|or|until|slowly|gradually)\b)))(?:\s+(?:up|to|into|in|a|an|the|huge|big|epic|massive|loud|louder|"
                     r"intense|crescendo|climax|explosion|chorus|end|bigger|loudly))*", re.I)
_LISTED_SHAPE = re.compile(r"(?<=[\ue000-\uebff])\s+(?:and\s+)?builds?(?:\s+(?:up|to|into|a|an|the|huge|big|epic|crescendo|climax))*\b|"
                           r"(?<=[\ue000-\uebff])(?:\s+(?:up|to|into|a|an|the|huge|big|epic)){1,4}\s+(?:crescendo|climax)\b", re.I)
_WHOLE_MIX = re.compile(r"\b(?:playlist|mix|set|order|sequence|queue)\b", re.I)


_SIZE = re.compile(r"(?<!hour[\s-])(?<!hours[\s-])(?<!minute[\s-])(?<!minutes[\s-])(?<!min[\s-])\b(?:(?P<short>short|small|mini)(?!\s+(?:trip|drive|walk|run|ride|flight|commute|break|hair|kings?|stor(?:y|ies)|films?|town|talk)\b)"
                   r"(?:\s+(?!songs?\b|tracks?\b)[\w&'’-]+){0,2}?|(?:really |very |super )?long|huge|giant|massive)\s+(?:playlist|mix|setlist)\b", re.I)


def songs_asked(text: str) -> int | None:
    """How many songs "20 songs", "50 party songs", "a dozen tracks" or "a short playlist" asks for."""
    if _COUNT.search(text) and (m := _COUNT.search(_NOT_COUNTS.sub(" ", text))):
        said = (m["n"] or m["top"]).lower()
        return max(5, min(COUNTS.get(said) or int(said), 100))
    if m := _SIZE.search(text):
        return 12 if m["short"] else 50
    return None


def measure(f: Facets, text: str) -> str:
    """Note song length, playing time, shape and tempo. Returns the text without them."""
    if holds(text, ("long", "length", "extended")) and (m := _LENGTHY.search(text)):
        f.seconds, text = (0, 330) if m["no"] else (360, 3600), _LENGTHY.sub(" , " if m["no"] else "songs", text)
    if holds(text, ("artist", "band", "singer", "rapper", "acts", "group", "musician", "variety", "diversity", "variation")):
        if m := _PER_ARTIST.search(text):
            f.per_artist = int(_number(m["n"])) if m["n"] and m["n"].lower() != "a single" else 1
            text = _PER_ARTIST.sub(blank, text)
    if holds(text, ("short", "longer")) and (m := _BRIEF.search(text) or _LONGER.search(text)):
        f.seconds = (0, 180) if m.re is _BRIEF else (300, 3600)
        text = f"{text[:m.start()]}{m['how'] if m.re is _BRIEF else 'songs'} {text[m.end():]}"
    if not _DIGIT.search(text) and not holds(text, ("min", "hour", "hr")):
        return _arc(f, text)
    for pattern, use in _SAID:
        text = pattern.sub(use, text)
    for pattern, note in ((_TEMPO, _tempo), (_BETWEEN, _between), (_EACH, _each), (_LONG_SONGS, _long_songs), (_TIME, _time)):
        if (m := pattern.search(text)) and note(f, m):
            text = text[:m.start()] + blank(m) + text[m.end():]
    return _arc(f, text)


def _number(said: str) -> float:
    return _NUMBERS.get(said.lower()) or float(said)


def _between(f: Facets, m: re.Match) -> bool:
    f.seconds = int(60 * _number(m[1])), int(60 * _number(m[2])) + 29
    return True


def _each(f: Facets, m: re.Match) -> bool:
    n = _number(m["n"]) * (60 if m["unit"][0].lower() == "h" else 1)
    if n > _LONGEST_SONG:
        return _play(f, n)
    limit = int(60 * n)
    if m["way"].lower() in ("around", "about", "roughly"):
        f.seconds = (max(0, limit - 60), limit + 60)
    else:
        over = m["way"].lower() in ("over", "more than", "longer than", "above", "at least")
        f.seconds = (limit, 3600) if over != bool(m["no"]) else (0, limit)
    return True


def _long_songs(f: Facets, m: re.Match) -> bool:
    n = _number(m["n"])
    if m["no"]:
        f.seconds = (0, int(60 * n) - 30)
    elif n >= 10 and m["kind"] and _ACTIVITY.search(m["kind"]):
        return _play(f, n)
    elif n <= 20:
        f.seconds = (int(60 * n) - 75, 3600 if m["plus"] else int(60 * n) + 90)
    return n <= 20


def _time(f: Facets, m: re.Match) -> bool:
    if m["only"]:
        return _play(f, _number(m["only"]))
    return _play(f, 60 * (_number(m["h"]) + (.5 if m["half"] else 0)) + int(m["m"] or 0))


def _play(f: Facets, minutes: float) -> bool:
    if not 10 <= minutes <= 960:
        return False
    f.minutes = int(min(minutes, 600))
    return True


def _arc(f: Facets, text: str) -> str:
    """"Start slow and build" or "start hyped, end mellow": how the energy moves over the mix."""
    text = _FLAT.sub(blank, text)
    if not _WHOLE_MIX.search(text):
        text = _LISTED_SHAPE.sub(" ", text)
        if m := _SHAPED.search(text):
            return f"{text[:m.start()]}{m['songs']} slow build {text[m.end():]}"
    if m := _AT_FIRST.search(text) or _FROM_TO.search(text):
        f.arc = "build" if m["low"] else "fade"
        return text[:m.start()] + blank(m) + text[m.end():]
    start, end = _STARTS.search(text), _ENDS.search(text)
    rises, falls = bool(_RISES.search(text) or end and end["high"]), bool(_FALLS.search(text) or end and end["low"])
    if start and start["low"] or rises and not (start or falls):
        f.arc = "build"
    elif start or falls:
        f.arc = "fade"
    if f.arc:
        for pattern in (_STARTS, _ENDS, _RISES, _FALLS):
            text = pattern.sub(blank, text)
        text = re.sub(r"\buntil\b[^,.;:!?\n]*", blank, text, flags=re.I)
    return text


def _tempo(f: Facets, m: re.Match) -> bool:
    """Beats per minute. Fast songs are usually loud ones and slow songs quiet ones."""
    said = {name[:-1]: value for name, value in m.groupdict().items() if value}
    bpm, end = int(said["n"]), int(said.get("m", 0))
    if not 40 <= bpm <= 240:
        return False
    if "high" in said or "down" in said:
        f.tempo = (0, bpm)
        f.energy = (1, 4.5) if bpm <= 100 else (1, 7)
    elif {"low", "up", "plus"} & {*said}:
        f.tempo = (bpm, 400)
        f.energy = (6.5, 9) if bpm >= 110 else (4, 9)
    elif bpm < 100 and (beat := _HALF_TIME.search(m.string)):
        f.energy = (6, 9) if beat["fast"] else (4, 7.5)
    else:
        f.energy = (1, 4.5) if bpm < 85 else (3, 6) if bpm < 105 else (5.5, 8) if bpm < 130 else (7, 9)
    f.tempo = f.tempo or ((bpm, end) if bpm < end <= 240 else (bpm - 5, bpm + 5))
    return True
