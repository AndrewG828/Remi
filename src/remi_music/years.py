"""Read when the songs should be from: "90s", "nothing older than 2015", "the last five years"."""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date

from . import vocab
from .wording import GAP, STOP, blank, holds, phrases, split, styles

Span = tuple[int, int]
MUSIC = (r"(?:music|songs?|tracks?|beats?|tunes?|bangers?|playlists?|mix(?:es)?|sets?|bands?|classics|hits|anthems?|"
         r"ballads?|jams?)")
_YEAR = r"(?:1[6-9]\d\d|20\d\d)"
_WORDS = {"fifties": 1950, "sixties": 1960, "seventies": 1970, "eighties": 1980, "nineties": 1990, "noughties": 2000,
          "aughts": 2000, "two thousands": 2000, "twenty tens": 2010}
_DECADE = rf"(?:'?(?:(?:1[6-9]|20)?\d0)'?s|{'|'.join(_WORDS)})"
_WHEN = rf"(?:the\s+)?(?:(?P<year>{_YEAR})(?![\d'’]*s\b)|(?P<decade>{_DECADE}))\b"
_NOW = r"(?:now|today|present|the present|this (?:day|year)|date)"
_NO = (r"(?P<no>\b(?:no|not|nothing|none|never|without|avoid|skip|anything (?:but|except)|isn't|aren't|don't (?:want|play|include|use)|"
       r"(?:did|does|do|have|has)(?:n't| not) (?:come|came|been) (?:out|released|made))\s+"
       rf"(?:(?:any|anything|{MUSIC}|stuff|that's|that|are|is|were|was|made|released|from)\s+)*)?")
_COMPARED = re.compile(
    rf"{_NO}\b(?P<way>(?:older|earlier|newer|later|more recent) than|before|prior to|pre|after|past|since|post|"
    rf"up to|until|till?)[\s-]*{_WHEN}", re.I)
_ONWARD = re.compile(
    rf"{_NO}(?:\b(?:from|since)\s+)?{_WHEN}\s*(?:(?:-|–|to|till?|until|through|up to)\s*{_NOW}\b|"
    r"(?:and|or)\s+(?:later|newer|up|after|beyond|onwards?)\b|onwards?\b|on\b(?!\s+(?:the|a|my|repeat|vinyl|spotify)\b)|\+(?!\s*(?:the\s+)?'?\d))", re.I)
_SPAN = re.compile(rf"{_NO}(?:\b(?:from|between)\s+)?\b({_YEAR})\s*(?:-|–|to|and|through|until|till?)\s*({_YEAR})\b", re.I)
_NUMBER = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "ten": 10, "fifteen": 15,
           "twenty": 20, "few": 4, "couple": 2, "couple of": 2}
_LAST = re.compile(rf"{_NO}(?:\b(?:from|in|within|of)\s+)?(?:the\s+)?\b(?:last|past)\s+(?:(?P<n>\d+|{'|'.join(_NUMBER)})\s+"
                   r"(?P<unit>years|decades)|(?P<one>decade|year))\b", re.I)
_OLDER = re.compile(rf"{_NO}(?P<way>older than|newer than|younger than|more than|less than|over|under|at least|at most|up to|(?:from )?(?:about |around )?)\s*"
                    rf"\b(?P<n>\d+|{'|'.join(_NUMBER)})\s+years?(?:\s+old\b|\s+(?P<ago>ago)\b|(?=\s*(?:$|[,.;:!?\n])))", re.I)
_BORN = re.compile(rf"\bborn in (?:the year )?({_YEAR})\b", re.I)
_MONTHS = re.compile(rf"\b(?:from|out|released|dropped)\s+(?:from\s+)?(?:in |within )?(?:this\s+(?:past\s+)?(?:week|month)|(?:the\s+)?(?:last|past)\s+"
                     rf"(?:(?P<n>\d+|{'|'.join(_NUMBER)})\s+)?(?:weeks?|months?))\b", re.I)
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|march|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
_LIFE = re.compile(rf"(?<=\bmy ){_YEAR}(?=\s+(?!{MUSIC}\b)[a-z])|\b(?:moved|married|together|sober|dating|divorced|engaged|retired|lived?|living|work(?:ed|ing)|"
                   r"started|opened|bought|built|died|passed away|proposed|adopted|visited|went|saw|joined|left|quit)\b"
                   rf"(?:\s+(?!in\s+{_YEAR}|since\b|{MUSIC}\b)[\w'&{chr(0xe000)}-{chr(0xf8ff)}-]+){{0,5}}?\s+(?:(?:back )?in|since|around)\s+(?:{_MONTH}\s+)?{_YEAR}\b|"
                   rf"(?<!from )(?<!of )\b(?:{_MONTH}\s+(?:\d{{1,2}}(?:st|nd|rd|th)?,?\s+)?|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH},?\s+){_YEAR}\b(?! {MUSIC}\b)|"
                   r"\b(?:son|daughter|kid|child|niece|nephew|baby|twins|dog|cat|he|she|they)(?:\s+\w+)?\s+(?:was|were|is)\s+born\s+(?:back )?in\s+"
                   rf"(?:{_MONTH}\s+)?{_YEAR}\b", re.I)
_FOR_YEARS = re.compile(rf"\b(?:for|over|in) (?:the )?(?:last|past) (?:\d+|{'|'.join(_NUMBER)}|\w+) (?:years|decades)(?=,? (?:i|we|he|she|they|my|our)\b)|"
                        rf"(?P<kept>\b(?:been|have|has)\b[^,.;!?\n]*|['’]ve\b[^,.;!?\n]*) for (?:the )?(?:last|past) (?:\d+|{'|'.join(_NUMBER)}) (?:years|decades)\b", re.I)
_WORSE = r"(?:(?:got|went|turned|became)\s+(?:really\s+)?(?:bad|worse|downhill|terrible|awful|boring)|died|dies|(?:is|was)\s+dead|stopped|ended|peaked)"
_REJECTS = re.compile(rf"\b(?:nothing|nobody|refus\w*|hates?|hated|dislikes?|won['’]?t|{MUSIC}\s+(?:\w+\s+)?{_WORSE}|"
                      r"(?:can|did|does|do)(?:n['’]?t| ?not) (?:stand|like|care|want|listen|trust)|"
                      r"no (?:(?:good|decent|real|proper|great) \w+|(?:songs?|music|bands?|records?|tunes?) (?:was|were|worth)))\b"
                      r"(?:(?!\b(?:and|but|so|just|because|like|wants?|play|give|loves?|needs?)\b)[^,.;!?\n])*$", re.I)
_LAST_GOOD = re.compile(rf"\b(?P<what>{MUSIC}\s+(?:\w+\s+)?){_WORSE}\s+(?:in|around)\s+(?={_YEAR}\b)", re.I)
_NOISE = re.compile(r"[^,.;!?\n]*?\b(?:is|was|are|were|sounds?) (?:(?:just|all|like|only|total|pure) )*(?:not (?:\w+ )?music|noise|rubbish|garbage|trash|crap|"
                    r"bad|terrible|awful|junk|boring|worthless|horrible|nonsense)\b", re.I)
_THIS = re.compile(r"\b(?:(?:from|in|of|within) )?this (?P<unit>decade|century|millennium)\b", re.I)
_TWENTIES = r"(?<![\w'])(?:the\s+)?(?:'?20'?s|twenties)\b"
_JAZZ_AGE = re.compile(rf"\b(?:roaring|gatsby|flappers?|speakeas\w+|charleston|ragtime)\b|{_TWENTIES}(?: (?:jazz|swing|blues|big band)\b|"
                       rf"\s*(?:and|&|to|through|-|,)\s*(?:the\s+)?(?:19)?[345]0'?s\b)", re.I)
_PROHIBITION = re.compile(r"\bprohibition(?:[\s-]era)?\b", re.I)
_AGE = re.compile(r"\b(?:in|from|of|during|through|since)\s+(?:my|his|her|their|your|our)\s+(?:early |mid |late )?"
                  r"(?:\d0'?s|twenties|thirties|forties|fifties|sixties|seventies|eighties|nineties)\b", re.I)

_PART = r"(?:(?P<part>early|mid|late)[\s-]+)?"
_LIKE = (r"(?P<like>\bsound(?:s|ed|ing)?\s+(?:(?:exactly|just|a (?:bit|lot|little))\s+)?(?:like|as if|as though|straight|right|(?:out of|from)\b)"
         r"(?:\s+(?:it|they|he|she|something|music|songs?|it['’]?s|they['’]?re|was|were|is|are|came|come|made|recorded|written|straight|right|"
         r"out|of|from|in|like))*\s+)?")
DECADES = re.compile(rf"(?<![\w']){_LIKE}(?:from\s+)?{_PART}(?:the\s+)?(?:(?P<late>early|mid|late)[\s-]+)?(?P<decade>{_DECADE})\b"
                      r"(?P<style>[\s-]+(?:inspired|sounding|style|influenced|sound|vibes?|feel|flavou?r|groove|energy|production|"
                      r"(?:drum |synth )?(?:synths?|drums?|machines?|guitars?|beats?|bass(?:lines?)?|harmonies|melodies|keyboards|strings|horns|percussion))\b)?", re.I)
_SAMPLED = re.compile(rf"(?P<by>\bsampl(?:es?|ing)\s+(?:(?:from|of)\s+)?)(?:(?:the|an?)\s+)?(?:old|{_DECADE})\b|"
                      rf"\b(?:old|{_DECADE})(?=(?:\s+[\w&-]+)?\s+samples?\b)", re.I)
_RECENT = re.compile(r"(?<!sound )(?<!sounds )(?<!feel )(?<!feels )(?<!my )(?<!our )(?<!his )(?<!her )(?<!their )\b(?:new(?! (?:wave|romantics?|beat|age|york|orleans|jack|years?|to me))|"
                     r"newer|recent|current|todays?|modern|contemporary)\s+", re.I)
_BUT_NEW = re.compile(r"\bbut (?:(?:all|actually|more|make it|keep it) )*(?:new|newer|recent|current|modern|contemporary)\b(?! \w)|"
                      r"\b(?:from|by|released|recorded|made|(?:came|come) out) (?:right )?(?:now|today|nowadays|recently|lately|these days|this (?:year|decade))\b(?! on\b)", re.I)
_WORKS = frozenset("""song songs music track tracks tune tunes artist artists band bands singer singers rapper rappers act acts group groups
release releases hit hits banger bangers album albums ballad ballads stuff ones""".split())
_FLAVORS = {1950: ("rock and roll", "swing"), 1960: ("classic soul", "psychedelic rock"), 1970: ("disco", "funk", "soft rock"),
            1980: ("synthpop", "new wave"), 1990: ("alternative rock", "90s rnb"), 2000: ("pop punk", "contemporary rnb")}
TWO_DECADES = re.compile(rf"(?<![\w']){_DECADE}(?:\s*(?:,|&|\+|/|-|–|\band\b|\bto\b|\bor\b|\bthrough\b)\s*|\s+)+(?:the\s+)?(?:(?:early|mid|late)\s+)?{_DECADE}\b", re.I)
_GENERATION = re.compile(r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)[\s-]gen(?:eration)?\b", re.I)
_GENERATIONS = ((1996, 2004), (2004, 2012), (2012, 2018), (2018, 2023), (2023, 2099))
_ORDINALS = "first 1st second 2nd third 3rd fourth 4th fifth 5th".split()
_ONE = re.compile(rf"\b(?:(?:released |came out )?(?:from|of|in|circa|around)\s+)?({_YEAR})\b(?!['’]?s\b)", re.I)
_SHORT = re.compile(r"(?<![\w'’])['’](\d\d)\b(?!['’]?s\b|['’])")
_YOUNG = {"k-pop", "edm", "trap", "drill", "dubstep", "lo-fi", "amapiano", "afrobeats", "hyperpop", "reggaeton"}
_NOT_LIKE = "(?<!sound )(?<!sounds )(?<!sounding )(?<!feel )(?<!feels )"
_NEW = re.compile(r"\b(?:brand new|newest|new releases?|newly released|latest|just (?:came out|released)|(?:from|of|out|released|dropped|songs|hits|bangers|music|tracks|albums|pop|rap|rock|country) this year|this year'?s|"
                  r"recent(?:ly released)?|current hits?)\b", re.I)
_NEW_STYLE = re.compile(rf"{_NOT_LIKE}(?<!\bmy )(?<!\bour )(?<!\bhis )(?<!\bher )(?<!\btheir )\bnew\b(?! (?:wave|romantics?|beat|age|york|orleans|jack|metal|years?|"
                        r"school|to me|music|jobs?|house|home|flat|apartment|place|city|town|car|baby|dog|puppy|cat|kitten|boyfriend|girlfriend|love|relationship|friends?|life|start)\b)", re.I)
_LASTING = {"jazz", "blues", "folk", "country", "classical", "reggae", "latin", "soul", "funk", "gospel", "metal", "celtic", "flamenco"}
_MODERN_SOUND = re.compile(r"\b(?:modern|contemporary)\b", re.I)
_MODERN = re.compile(rf"{_NOT_LIKE}\b(?:modern|contemporary|present day|today'?s(?=\s+(?:[\w&-]+\s+){{0,2}}?(?:{MUSIC}|artists?|singers?|rappers?|stars|pop|rap|hip|rock|country|r&b|rnb|k-?pop|indie|dance|top|biggest|best|sound)\b)|(?<!\ba )(?<!\bmy )(?<!\bhis )(?<!\bher )(?<!\bour )(?<!\btheir )(?<!\bthe )new school|newer)\b(?! (?:sound|feel|production|twist|edge|vibe))"
                     r"(?! (?:country|jazz|classical|christian|worship|composers?))", re.I)
_OLD = re.compile(rf"(?<!\bmy )(?<!\bhis )(?<!\bher )(?<!\bour )(?<!\btheir )\bold[\s-]?school\b(?! (?:friends?|teachers?|mates?|building|gym|photos?|days))|(?<!\ban )\bold[\s-]fashioned\b|(?<!year )(?<!years )(?<!year-)(?<!yr )(?<!month )(?<!getting )(?<!growing )(?<!same )(?<!new and )(?<!new or )\bold(?:er)?\b(?! (?:and|or) new)"
                  rf"(?=\s+(?:(?!men|man|people|friends?|town|flames?|money|soul|days|photos?|house|age|memories)[\w&\x00-]+\s+){{0,2}}?{MUSIC}\b)", re.I)
_OLDIES = re.compile(r"\b(?:oldies|golden oldies)\b", re.I)
_Y2K = re.compile(r"\b(?:y2k|turn of the (?:millennium|century))\b", re.I)
_DIGIT = re.compile(r"\d")
_DATES = ("ies", "aught", "thousand", " tens", "year", "decade", "month", "week", "gen", "sampl", "prohib", "century", "millennium")
_THROWBACK = re.compile(r"\bthrowbacks?\b", re.I)


def ever() -> Span:
    return 1900, date.today().year + 1


def _dated(text: str) -> bool:
    """Whether a text has any of the words or digits it takes to name years."""
    return _DIGIT.search(text) is not None or holds(text, _DATES)


def _decade(said: str) -> int:
    """The first year of "80s", "'80s", "1980s" or "eighties"."""
    if start := _WORDS.get(said.lower()):
        return start
    n = int(re.sub(r"\D", "", said))
    return n if n > 100 else 2000 + n if n <= 20 else 1900 + n


def _when(m: re.Match) -> Span:
    if m["year"]:
        return int(m["year"]), int(m["year"])
    return _decade(m["decade"]), _decade(m["decade"]) + 9


def limits(text: str) -> tuple[int, int, list[Span], str]:
    """The first and last year allowed, years refused between them, and the text without the words that say so."""
    first, last = ever()
    unwanted: list[Span] = []
    now = date.today().year

    def between(m: re.Match) -> str:
        nonlocal first, last
        years = min(int(m[2]), int(m[3])), max(int(m[2]), int(m[3]))
        if m["no"]:
            unwanted.append(years)
        else:
            first, last = years
        return blank(m)

    def compared(m: re.Match) -> str:
        nonlocal first, last
        start, end = _when(m)
        way = m["way"].lower()
        if not m["no"] and _rejected(m):
            later = way in ("after", "past", "since", "post") or way.startswith(("newer", "later", "more"))
            first, last = (first, min(last, end)) if later else (max(first, start), last)
            return blank(m)
        if way in ("up to", "until", "till", "til"):
            after, bound = bool(m["no"]), end + 1 if m["no"] else end
        elif way == "since":
            after, bound = not m["no"], start - 1 if m["no"] else start
        elif way.startswith(("older", "earlier", "before", "pr")):
            after, bound = bool(m["no"]), start if m["no"] else start - 1
        else:
            after, bound = not m["no"], end if m["no"] else end + 1
        first, last = (max(first, bound), last) if after else (first, min(last, bound))
        return blank(m)

    def current(m: re.Match) -> str:
        nonlocal first
        first = max(first, now - now % {"decade": 10, "century": 100}.get(m["unit"].lower(), 1000))
        return blank(m)

    def onward(m: re.Match) -> str:
        nonlocal first, last
        start = _when(m)[0]
        first, last = (first, min(last, start - 1)) if m["no"] else (max(first, start), last)
        return blank(m)

    def recent(m: re.Match) -> str:
        nonlocal first, last
        n = 1 if m["one"] else _NUMBER.get(m["n"].lower()) or int(m["n"])
        start = now - n * (10 if (m["unit"] or m["one"]).lower().startswith("decade") else 1)
        first, last = (first, min(last, start - 1)) if m["no"] else (max(first, start), last)
        return blank(m)

    def aged(m: re.Match) -> str:
        nonlocal first, last
        n, way = _NUMBER.get(m["n"].lower()) or int(m["n"]), m["way"].lower().strip()
        if m["ago"]:
            first, last = max(first, now - n - 1), min(last, now - n + 1)
        elif way in ("", "from", "about", "around", "from about", "from around"):
            return m[0]
        elif bool(m["no"]) != (way in ("less than", "under", "newer than", "younger than", "at most", "up to")):
            first = max(first, now - n)
        else:
            last = min(last, now - n)
        return blank(m)

    def months(m: re.Match) -> str:
        nonlocal first
        n = m["n"] and (_NUMBER.get(m["n"].lower()) or int(m["n"]))
        first = max(first, now - 1 if n and n > 6 else now)
        return blank(m)

    def born(m: re.Match) -> str:
        nonlocal first, last
        year = int(m[1])
        if re.search(r"\bbefore i was born\b", text, re.I):
            last = year - 1
        elif re.search(r"\b(?:teen\w*|high school|young(?:er)?|youth|college|prom)\b", text, re.I):
            first, last = year + 12, year + 22
        else:
            first, last = year + 6, min(year + 18, now)
        return blank(m)

    if not _dated(text):
        return first, last, unwanted, text
    text = re.sub(r"(\d0'?s)\s*[+/–-]\s*(?=(?:the\s+|early\s+|mid\s+|late\s+)?'?\d)", r"\1 and ", text)
    if _JAZZ_AGE.search(text):
        text = re.sub(rf"(?:\broaring\s+)?{_TWENTIES}", "1920s", text, flags=re.I)
    text = _LAST_GOOD.sub(r"\g<what>until ", text)
    text = _SAMPLED.sub(lambda m: m["by"] or " ", text)
    text = _LIFE.sub(_of_life, _FOR_YEARS.sub(lambda m: m["kept"] or blank(m), _PROHIBITION.sub("1920s", text)))
    text = _SHORT.sub(lambda m: f"{19 if int(m[1]) > now % 100 else 20}{m[1]}", text)
    for pattern, use in ((_AGE, blank), (_BORN, born), (_OLDER, aged), (_MONTHS, months), (_ONWARD, onward), (_SPAN, between), (_COMPARED, compared), (_LAST, recent), (_THIS, current)):
        text = pattern.sub(use, text)
    return first, last, unwanted, text


def _of_life(m: re.Match) -> str:
    """Take out a year that dates an event, but not in "songs we heard when we went to Spain in 2010"."""
    said = re.search(rf"\b{MUSIC}\b[^,.;!?\n]*$", m.string[:m.start()], re.I)
    return m[0] if said and not re.search(r"\b\d\d?(?:st|nd|rd|th)?\b", m[0]) else blank(m)


def _rejected(m: re.Match) -> bool:
    """Whether the sentence turns down the years it names: "anything after 2000 is noise"."""
    return bool(_REJECTS.search(m.string[:m.start()]) or _NOISE.match(m.string, m.end()))


def named(text: str) -> tuple[list[Span], list[Span], str]:
    """Years the text names, decades it only names as a sound ("an 80s feel"), and the text without them."""
    spans: list[Span] = []
    sounds: list[Span] = []

    def generation(m: re.Match) -> str:
        spans.append(_GENERATIONS[_ORDINALS.index(m[1].lower()) // 2])
        return blank(m)

    def decade(m: re.Match) -> str:
        start = _decade(m["decade"])
        if start < 1900:
            return blank(m)
        if start < 1930:
            spans.append((1920, 1945))
            return blank(m)
        first, last = {"early": (0, 4), "mid": (3, 7), "late": (6, 9)}.get((m["part"] or m["late"] or "").lower(), (0, 9))
        played = re.match(r"\s+[\ue000-\uebff]", m.string[m.end():]) and re.search(r"\bwith (?:some )?$", m.string[:m.start()])
        (sounds if m["style"] or m["like"] or played else spans).append((start + first, start + last))
        return blank(m)

    def year(m: re.Match) -> str:
        if int(m[1]) > date.today().year:
            return blank(m)
        spans.append((int(m[1]), int(m[1])) if not 1900 <= int(m[1]) < 1930 else (1920, 1945))
        return blank(m)

    if not _dated(text):
        return spans, sounds, text
    for pattern, use in ((_GENERATION, generation), (DECADES, decade), (_ONE, year)):
        text = pattern.sub(use, text)
    return spans, sounds, text


def despite(text: str, genres: Iterable[str]) -> Span | None:
    """Years for songs that only sound like a decade: "new songs with an 80s feel", "80s inspired k-pop"."""
    sounds = named(text)[1]
    if sounds and _recent(text):
        return date.today().year - 7, date.today().year + 1
    roots = set(genres) | {a for g in genres for a in vocab.ancestors(g)}
    return ever() if sounds and sounds[0][1] < 1990 and _YOUNG & roots else None


def flavor(text: str) -> tuple[str, ...]:
    """The styles that make up the sound of the decade a text names."""
    sounds = named(text)[1]
    return _FLAVORS.get(sounds[0][0] // 10 * 10, ()) if sounds else ()


def _recent(text: str) -> bool:
    """Whether it's the songs that are new, and not the listener's car: "modern pop", "80s vibes but new"."""
    if _BUT_NEW.search(text):
        return True
    for m in _RECENT.finditer(text):
        after = split(text[m.end():m.end() + 60])[:3]
        for k, word in enumerate(after):
            listed = phrases().at(after, k)
            if word in _WORKS or styles().at(after, k) and not (listed and listed[0] > 1):
                return True
            if word in STOP or word == GAP or not word.isalnum():
                break
    return False


def period(text: str, genres: Iterable[str], feel: bool = False) -> tuple[Span | None, str]:
    """The years a stretch of text names or implies, and the text without the words that say so.

    "An 80s feel" only counts when asked to: "modern songs with an 80s feel" are modern.
    """
    now = date.today().year
    spans, sounds, text = named(text)
    if spans:
        return (min(a for a, _ in spans), max(b for _, b in spans)), _OLD.sub(blank, text)
    roots = set(genres) | {a for g in genres for a in vocab.ancestors(g)}
    if roots and _NEW_STYLE.search(text):
        return (now - 7, now + 1), _NEW_STYLE.sub(blank, text)
    modern = now - (16 if roots & _LASTING and not roots & _YOUNG else 11)
    old = None if "country" in roots else 2010 if roots & {"latin", "k-pop"} else 2003 if "rnb" in roots else 1999
    for pattern, span in ((_NEW, (now - 2, now + 1)), (_MODERN, (modern, now + 1)), (_OLDIES, (1900, 1972)),
                          (_OLD, old and (1900, old)), (_Y2K, (1997, 2005)), (_THROWBACK, (1995, 2013))):
        if span and pattern.search(text):
            return span, pattern.sub(blank, text)
    if feel and _MODERN_SOUND.search(text):
        sounds = [(modern, now + 1)]
    return (sounds[0] if sounds and feel else None), text
