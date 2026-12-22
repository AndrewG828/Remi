"""Read what a request asks for beyond names: sound, scene, era, language and what to leave out.

A request is first split into what it wants and what it refuses (`refusals.py`), and then the same things are
looked for in both. This is local text matching over the lists in `wording.py`. It makes no lookups.
"""

from __future__ import annotations

import re
from collections.abc import Sequence, Set

from . import vocab
from .degrees import degrees, superlatives
from .intent import normalize_request
from .lengths import measure
from .models import Ask, Facets
from .names import MARK, Mention, mask
from .refusals import NAME, divide
from .wording import GAP, STOP, Style, blank, phrases, split, styles, topic_names, topics
from .years import MUSIC, Span, ever, limits, named, period

# ---- words that only look like genres ------------------------------------------
_NOT_GENRE = re.compile(rf"""
    \b(?:my|our|your|their|his|her|the|a|an|new|old|beach|lake|tree|whole|empty|full|coffee|haunted|open|parents|moms?|
        dads?|grandmas?|friends?)\ house\b(?!\ {MUSIC})
  | \bhouse\ ?(?:part(?:y|ies)|warming|cleaning|work|chores?|plants?|guests?|hunting|keeping|sitting|painting)\b
  | \b(?:around|clean(?:ing)?|paint(?:ing)?|leaving|building)\ (?:the\ |my\ |our\ )?house\b
  | \brock(?:ing)?\ (?:climb\w*|chair|garden|bottom|wall)\b | \brocking\ (?:my|the|our|a)\b
  | \b(?:my|the|our|a)\ garage\b | \bgarage\ (?:sale|gym|door)\b
  | \b(?:the|another|foreign|cross|across\ the|this)\ country\b(?!\ {MUSIC})
  | \bcountry\ (?:side|roads?(?!\ trip)|house(?!\ music)|club|walk|lane)\b
  | \b(?:the|this|my|your|our|a|whole|all\ over\ the)\ world\b(?!\ {MUSIC})
  | \bmusical\ (?:journey|taste|trip|experience|adventure|genius|chairs|mood|style|instruments?|interlude|background)\b
  | \b(?:summer|beach|bank|spring|sunny|ski|on|package|city)\ holidays?\b | \bholidays?\ (?:in|to|abroad|romance|read)\b
  | \bmetal\ (?:detect\w*|work\w*|shop)\b | \bpop\ (?:quiz|up|ups|culture|over|out)\b
  | \bsoul\ (?:search\w*|mates?|food|cycle)\b | \b(?:my|your|his|her)\ soul\b
  | \b(?:feeling|got|have|having|with|monday|winter|sunday|baby)\ (?:the\ )?blues\b(?!\ {MUSIC})
  | \b(?:in|out\ of)\ a\ (?:funk|trance)\b | \b(?:fire|running|football|basketball|soccer)\ drills?\b
  | \b(?:chips\ and|making|homemade|fresh)\ salsa\b | \blatin\ (?:class|exam|homework)\b
  | \bporch\ swing\b | \bswing\ (?:by|set)\b | \bsoap\ operas?\b | \bindie\ (?:games?|films?|movies?|bookstore)\b
  | \b(?:good|great|big)\ surf\b | \bsurf(?:ing)?\ (?:trip|lesson|session|board|spot)\b
  | \b(?:english|korean|japanese|french|spanish|german|italian|chinese|indian|mexican)\ (?:class|exam|food|restaurant|homework|bbq|barbecue|dinner)\b
  | \b(?:drama|movie|film|kdrama)\ (?:night|marathon)\b | \bdance\ (?:floor|class|practice|studio|battle|party|recital)\b
""", re.I | re.X)
_INSTRUMENT = (r"(?:piano|strings?|violins?|cello|trumpets?|brass|horns?|sax(?:ophone)?|guitars?|guitar solos?|choirs?|harmonies|synths?|"
               r"bass(?:lines?)?|drums?|beats?|samples?|riffs?|flute|organ|banjo|fiddle|accordion|breakdowns?|vocals?)")
_WITH_SOUND = re.compile(rf"\b(?:with|and|lots of|plenty of|big|heavy on)\s+(?:(?!with\b|and\b)[\w&-]+\s+){{0,3}}?{_INSTRUMENT}\b(?:\s+(?:and|or)\s+(?:\w+\s+)?{_INSTRUMENT}\b)?|"
                         rf"\b(?:soul|jazz|funk|disco|gospel|r&b|classical|latin)\s+samples?\b", re.I)
_VERB = re.compile(r"\b(?:i|we|you|they|she|he|who|that)\s+(?:(?:really|just|still|also|always)\s+)*"
                   r"(?:love|loved|loves|like|liked|enjoy|want|need|miss(?= (?:the )?(?:sound|days)))\b|"
                   r"\bif (?:i|you) (?:love|like|liked)\b|\bin the mood\b|\bin love with (?=this|that)", re.I)

# ---- language --------------------------------------------------------------------
LANGUAGES = {
    "english": "en", "spanish": "es", "french": "fr", "german": "de", "italian": "it", "portuguese": "pt", "korean": "ko",
    "japanese": "ja", "chinese": "zh", "mandarin": "zh", "cantonese": "zh", "hindi": "hi", "punjabi": "pa", "tamil": "ta",
    "telugu": "te", "arabic": "ar", "turkish": "tr", "russian": "ru", "greek": "el", "swedish": "sv", "dutch": "nl",
    "polish": "pl", "hebrew": "he", "yoruba": "yo", "swahili": "sw", "zulu": "zu", "thai": "th", "vietnamese": "vi",
    "tagalog": "tl", "filipino": "tl", "indonesian": "id", "persian": "fa", "farsi": "fa", "ukrainian": "uk",
    "romanian": "ro", "irish gaelic": "ga", "welsh": "cy", "norwegian": "no", "danish": "da", "finnish": "fi",
    "español": "es", "espanol": "es", "castellano": "es", "canciones": "es", "français": "fr", "francais": "fr", "française": "fr",
    "chansons": "fr", "deutsch": "de", "deutsche": "de", "italiano": "it", "italiana": "it", "canzoni": "it", "português": "pt",
    "portugues": "pt", "músicas": "pt", "türkçe": "tr", "şarkılar": "tr",
}
_LANG = "|".join(sorted(LANGUAGES, key=len, reverse=True))
_LANGS = rf"(?:{_LANG})(?:\s*(?:,|/|&|\+|\b(?:and|or|plus)\b)+\s*(?:{_LANG}))*"
_NOT_SPOKEN = r"(?!\s+(?:class|exam|harlem|food|guitars?|restaurant|homework|test|dinner|breakfast|bbq|barbecue|wine|coffee)\b)"
_IN_LANGUAGE = re.compile(
    rf"\bin\s+{_LANGS}\b{_NOT_SPOKEN}|\b(?:only|all|fully|entirely|just|(?:mix|blend|mixture|combo)\s+of)\s+{_LANGS}\b{_NOT_SPOKEN}|"
    rf"\b{_LANGS}[\s-](?:language|speaking|sung|lyrics|vocals|songs?|music|tracks?|only|singers?|artists?)\b|"
    r"\b(?:canciones|chansons|canzoni|músicas|şarkılar|español|espanol|français|francais|italiano|deutsche?|português|portugues|türkçe)\b", re.I)
_ANY_LANGUAGE = re.compile(rf"\b(?:{_LANG})\b", re.I)
_NOT_LANGUAGE = re.compile(rf"\bnon[\s-]?({_LANG})\b", re.I)
_WORDLESS = frozenset(("electronic", "classical", "jazz", "soundtrack"))  # "German techno" isn't about the language
# Styles sung in one language.
_STYLE_LANGUAGE = {"french pop": "fr", "french rap": "fr", "german rap": "de", "german pop": "de", "italian pop": "it",
                   "bollywood": "hi", "punjabi": "pa", "turkish pop": "tr", "arabic pop": "ar", "greek pop": "el"}
# When nothing else is understood, a request's own alphabet says which songs it means.
_ALPHABETS = (("\u3040-\u30ff", "ja"), ("\uac00-\ud7af", "ko"), ("\u4e00-\u9fff", "zh"), ("\u0900-\u097f", "hi"), ("\u0600-\u06ff", "ar"),
              ("\u0400-\u04ff", "ru"), ("\u0370-\u03ff", "el"), ("\u0590-\u05ff", "he"), ("\u0e00-\u0e7f", "th"))

# ---- voices, kinds of recording, fame and clean lyrics ------------------------------
_INSTRUMENTAL = re.compile(r"\binstrumentals?\b(?: (?:only|music|versions?))?|\bwordless\b|\b(?:lyric|vocal|word)s?[\s-](?:less|free)\b", re.I)
_SUNG = re.compile(r"\b(?:vocals?|lyrics?|words|singing|singers?|voices?|one singing)\b", re.I)
_ACOUSTIC = re.compile(r"\b(?:acoustic|unplugged|stripped[\s-]?(?:down|back)|campfire guitar)\b", re.I)
_SINGERS = r"(?:singers?|vocals?|vocalists?|artists?|rappers?|voices?|groups?|bands?|songwriters?|mcs?|djs?)"
_FEMALE = re.compile(rf"\b(?:female|women|woman|girl|lady|ladies|female[\s-]fronted|women[\s-]led|female[\s-]led)[\s-]+(?:{_SINGERS}|led|fronted|only|country)\b|"
                     r"\b(?:by|only|just|all|mostly|more) (?:women|girls|ladies|female)\b|\b(?:pop|rock|rap|country) girl(?:s|ies)\b|"
                     r"\b(?:women|girls) (?:who|that|in|of)\b|\bqueens of\b|\bfemcees?\b|\briot gr+l\b|"
                     rf"\b(?:all[\s-])?(?:female|women|girl)[\s-]+(?:\w[\w&-]*\s+){{1,2}}?{_SINGERS}\b", re.I)
_MALE = re.compile(rf"\b(?:male|men|boy|guy)[\s-]+(?:{_SINGERS}|only)\b|\bboybands?\b|\b(?:by|only|just|all) (?:men|guys|males?)\b|"
                   rf"\b(?:all[\s-])?male[\s-]+(?:\w[\w&-]*\s+){{1,2}}?{_SINGERS}\b", re.I)
_TAKES = {"duet": re.compile(r"\b(?:duets?|collabs?|collaborations?)\b", re.I),
          "cover": re.compile(r"\b(?:covers?(?= (?:of|songs?|versions?|playlist|mix|only)\b)|(?<!album )(?<!record )(?<!under )(?<!the )covers|cover (?:songs?|versions?))\b", re.I),
          "live": re.compile(r"\blive (?:versions?|recordings?|albums?|performances?|takes?|cuts?|concert recordings?)\b|\brecorded live\b", re.I),
          "remix": re.compile(r"\bremix(?:es|ed)?\b", re.I)}
_SWEARING = re.compile(r"\b(?:swear(?:ing|s)?|swear words?|curs(?:es?|ing)|cuss\w*|profan\w+|explicit\w*|bad words|f[\s-]bombs|vulgar\w*|inappropriate|"
                       r"dirty(?! (?:south|dutch|dancing)))\b", re.I)
_CLEAN = re.compile(
    rf"\bnon[\s-]?explicit\b|\b(?:keep|make) (?:it|them|things) clean\b|(?<!spring )\bclean (?:lyrics|versions?|edits?|only|{MUSIC})\b|\bpg\b|"
    r"\b(?:kid|family|child|school|office|church|work)[\s-](?:friendly|safe|appropriate)\b|"
    r"\b(?:appropriate|safe|ok|okay) for (?:kids|children|school|work|church|the office|class)\b|"
    r"\b(?:for|with|and) (?:my |the |our |a |some )?(?:\w+ )?(?:kids?|children|toddlers?|kindergart\w*|classroom|class party|students|grandkids|grandparents|"
    r"grandma|grandpa|niece|nephew|daughter|son|baby|little (?:brother|sister|ones|cousins)|abuela|sunday school)(?:'?s'?)?\b", re.I)
_CLEANING = frozenset("the my our your up out to girl guitar guitars vocals house room kitchen apartment and".split())
_HITS = re.compile(r"\b(?:biggest|greatest|top|popular|famous|well[\s-]known|mainstream|iconic|number one|#1|radio)\s+(?:\w+\s+){0,2}(?:hits?|songs?|tracks?|bangers?|anthems?)\b|"
                   r"\bhits\b|\bcrowd[\s-]?pleas\w+\b|\beveryone (?:knows|will know|can sing)\b|\bboth know\b|\bsongs? (?:we|people) all know\b|\bclassics\b|"
                   r"\bmore (?:popular|famous|mainstream|recogni[sz]able|well[\s-]known)\b|\bbigger (?:songs|names)\b|\bbetter[\s-]known\b", re.I)
_VIRAL = re.compile(r"\b(?:tik[\s-]?tok|(?:going |went |gone )?viral|trending|reels)\b(?! (?:shoegaze|pop punk|rap))", re.I)
_DEEP = re.compile(r"\bdeep(?:er)? cuts?\b|\bmore (?:obscure|underground|niche)\b|\bunderground\b|\bhidden gems?\b|\bobscure\b|\bles(?:s|ser)[\s-]?known\b|"
                   r"\bb[\s-]sides?\b|\bunderrated\b|\boverlooked\b", re.I)
_FAMOUS = re.compile(r"\b(?:mainstream|obvious|popular|overplayed|famous|hits|radio|top 40|big names)\b", re.I)
_BALLADS = re.compile(r"\b(?:power |slow |sad |love |soft )?(?:ballads?|slow (?:songs?|ones|dances?|stuff|jams?))\b", re.I)
_QUIET = {"drums": "energetic", "percussion": "energetic", "screaming": "aggressive", "guitar solos": "intense", "drops": "energetic"}

# ---- subjects and joined sounds -----------------------------------------------------
_ABOUT = re.compile(r"(?<!\bhow )(?<!\bwhat )(?<!\bthink )(?<!\bthinking )(?<!\bout and )(?<!\bup and )\babout\s+(?!to\b|\d)"
                    r"([^,.;:!?\n]+?)(?=[,.;:!?\n]|\s+(?:but|for|while|when|with|that|to (?:play|listen|help))\b|$)", re.I)
_AND = re.compile(r"\s*(?:,\s*(?:and\s+|or\s+)?|\s+(?:and|or|plus)\s+|&|/)\s*", re.I)
_LISTED = re.compile(rf"{_AND.pattern}([\w' -]+?)(?=[,.;:!?\n&/]|\s+(?:and|or|plus|but|for|while|when|with|that)\b|$)", re.I)
_SONGS = frozenset("song songs anthem anthems track tracks tune tunes ballad ballads bangers playlist mix theme themed".split())
_FUSE = re.compile(r"\b(?:meets?|(?:mixed|fused|blended|crossed|combined|infused) with|fusion|crossover|cross between|blend of|mash[\s-]?up)\b", re.I)
_JOIN = frozenset("and with plus meet meets next alongside then half vs , & + /".split())
_KEEP_MOOD = frozenset("""sad emotional romantic chill dark party festival epic relaxing calm peaceful uplifting sexy moody sensual funny
late night love slow happy summer wedding dance heavy road trip soft dreamy quiet mellow angry""".split())
_TRIP = re.compile(r"\b((?:summer|beach|spring|sunny|city|package|on)\s+)holidays?\b|\bholidays?(?=\s+(?:in|to|abroad|romance|read)\b)", re.I)
Found = list[tuple[int, int, Style]]  # position, number of words, meaning


def read(prompt: str, mentions: Sequence[Mention] = ()) -> tuple[Facets, set[int]]:
    """Describe a request, and say which of the names already found in it should be left out."""
    f = Facets()
    text = re.sub(r"\bnight in (?=[A-Z])", "night, in ", normalize_request(mask(prompt, mentions)))  # not a night at home
    text = _TRIP.sub(lambda m: f"{m[1] or ''}vacation", text)  # nor Christmas
    lo, hi, text = limits(_VERB.sub(" ", text))
    wanted, refused = divide(measure(f, text))
    skipped = {ord(c) - MARK for stretch in refused for c in stretch if 0 <= ord(c) - MARK < len(mentions)}
    for k, m in enumerate(mentions):
        if m.collection:
            (f.avoid_sets if k in skipped else f.like_sets if m.like else f.sets).append(m.collection)
    text, viral = _kinds(f, wanted)
    text = degrees(f, superlatives(text), any(m.like or m.title for m in mentions))
    subject = _subject(f, text)
    words, sounds = split(text), _sounds(text, subject)
    words = _asks(f, words, sounds, lo, hi)
    f.era = f.era or viral
    _languages(f, words, sounds)
    if _BALLADS.search(text) and not {"k-pop ballads", "latin ballad", "slow jams"} & set(f.genres):
        f.cues["ballad"] = 1.0
    _scenes(f, words, {i for at, n, _ in sounds for i in range(at, at + n)}, subject)
    for stretch in refused:
        _refuse(f, stretch)
    _settle(f)
    if not f and not mentions:
        f.languages = [code for letters, code in _ALPHABETS if re.search(f"[{letters}]", prompt)][:1]
    return f, skipped


def _kinds(f: Facets, text: str) -> tuple[str, Span | None]:
    """Voices, kinds of recording, fame and clean lyrics. Returns the text without them, and a trend's years."""
    if _INSTRUMENTAL.search(text):
        f.vocals, text = "i", _INSTRUMENTAL.sub(blank, text)
    elif _FEMALE.search(text):
        f.vocals = "f"
    elif _MALE.search(text):
        f.vocals = "m"
    f.acoustic = bool(_ACOUSTIC.search(text))
    for take, pattern in _TAKES.items():
        if pattern.search(text):
            f.take, text = take, pattern.sub(blank, text)
            break
    if _CLEAN.search(text) or _clean_sound(text):
        f.clean, text = True, re.sub(r"\b(?:non[\s-]?explicit|keep it clean|clean)\b", blank, text, flags=re.I)
    if _DEEP.search(text):
        f.popularity, text = -1, _DEEP.sub(blank, text)
    elif _HITS.search(text) or _VIRAL.search(text):
        f.popularity = 1
        if _VIRAL.search(text):  # songs of any age go viral, but most are recent
            return _VIRAL.sub(blank, text), (2016, ever()[1])
    return text, None


def _clean_sound(text: str) -> bool:
    """"Clean trap" and "clean workout music" are about the words. "Clean the kitchen" isn't."""
    words = split(text)
    for i, word in enumerate(words[:-1]):
        if word == "clean" and words[i + 1] not in _CLEANING and words[i - 1:i] != ["to"]:
            if re.match(NAME, words[i + 1]) or styles().at(words, i + 1) or re.search(rf"\b{MUSIC}\b", " ".join(words[i + 1:i + 4])):
                return True
    return False


# ---- sounds -----------------------------------------------------------------------
def _sounds(text: str, subject: Set[int] = frozenset()) -> Found:
    """Every sound named. "House party" and "blue skies" are listed situations, not house and blues."""
    words = [GAP if i in subject else w for i, w in enumerate(split(_NOT_GENRE.sub(blank, text)))]
    said = " ".join(words)
    listed = {i for at, n, _ in phrases().find(said)[0] if n > 1 for i in range(at, at + n)}
    return [hit for hit in styles().find(said)[0] if hit[1] > 1 or hit[0] not in listed]


def _distinct(found: Found) -> Found:
    """"Downtempo electronic" is one sound, described twice."""
    out: Found = []
    for at, n, style in found:
        near = [other for b, m, other in found if other != style and (b + m == at or at + n == b)]
        broader = {x for other in near for o in other.labels for x in vocab.ancestors(o)}
        if not broader.issuperset(style.labels) and style not in [other for *_, other in out]:
            out.append((at, n, style))
    return out


def _asks(f: Facets, words: list[str], sounds: Found, lo: int, hi: int) -> list[str]:
    """Split the request into the sounds it names, each with its years. Returns the words without years."""
    text = " ".join(words)
    described = set()  # "with piano" describes a sound, unless nothing else does
    for m in _WITH_SOUND.finditer(text):
        start = len(split(text[:m.start()]))
        described |= set(range(start, start + len(split(m[0]))))
    inside = {i for at, n, _ in sounds for i in range(at, at + n)}
    chosen = _distinct([hit for hit in sounds if hit[0] not in described]) or _distinct(sounds)
    ends = [i for i, w in enumerate(words) if w in _JOIN and i not in inside] + [len(words)]
    for feel in (False, True):
        parts, rest, at = [], [], 0
        for end in ends:
            here = [(k, style) for k, _, style in chosen if at <= k < end]
            era, left = period(" ".join(words[at:end]), [g for _, style in here for g in style.labels], feel)
            left = split(left)
            gaps = [at + k for k, (a, b) in enumerate(zip(left, words[at:end], strict=True)) if a != b]
            parts.append((here, era, any(re.match(NAME, w) for w in left), gaps))
            rest += left
            at = end
        if eras := [era for _, era, *_ in parts if era]:
            break
    apart = len(set(eras)) > 1 or (len(eras) == 1 and not _shared(parts))
    # "90s and 2000s r&b" is one range. "70s disco and modern house" is two.
    apart = apart and all(here or name for here, era, name, _ in parts if era) and any(here for here, era, *_ in parts if era)
    for here, era, *_ in parts:
        for _, style in here:
            ask = Ask(list(style.labels), _within(era, lo, hi) if apart and era else None, style.school)
            if (ask.genres, ask.style) not in [(a.genres, a.style) for a in f.asks]:
                f.asks.append(ask)
    if len(f.asks) == 2 and not apart and _FUSE.search(text):
        one, other = (ask.genres[0] for ask in f.asks)
        if both := vocab.fusion(one, other):  # "jazz meets hip hop" is a sound of its own
            f.asks = [Ask(list(both))]
    if eras and not apart:
        lo, hi = _within((min(a for a, _ in eras), max(b for _, b in eras)), lo, hi)
    if (lo, hi) != ever():
        f.era = lo, hi
    return rest


def _shared(parts: list) -> bool:
    """Whether one decade covers a whole list: "90s hip hop and r&b", or "hip hop and r&b from the 90s"."""
    named = [k for k, (here, _, name, _) in enumerate(parts) if here or name]
    k = next(k for k, (_, era, *_) in enumerate(parts) if era)
    here, _, name, gaps = parts[k]
    if len(named) < 2 or not here:
        return True
    return k == named[0] and gaps[0] < here[0][0] or k == named[-1] and gaps[0] > here[-1][0]


def _within(era: Span, lo: int, hi: int) -> Span:
    """The years that meet the limits too. Limits win over years they rule out."""
    first, last = max(era[0], lo), min(era[1], hi)
    return (first, last) if first <= last else era if (lo, hi) == ever() else (lo, hi)


def _languages(f: Facets, words: list[str], sounds: Found) -> None:
    text = " ".join(words)
    said = [x.lower() for m in _IN_LANGUAGE.finditer(text) for x in _ANY_LANGUAGE.findall(m[0])]
    inside = {i for at, n, _ in sounds for i in range(at, at + n)}
    for at, _, style in sounds:  # "Spanish punk"
        if at and at - 1 not in inside and words[at - 1] in LANGUAGES:
            if not _WORDLESS & {a for g in style.labels for a in (g, *vocab.ancestors(g))}:
                said.append(words[at - 1])
    f.languages = list(dict.fromkeys(LANGUAGES[x] for x in said))
    f.avoid_languages = [LANGUAGES[x.lower()] for x in _NOT_LANGUAGE.findall(text)]
    f.languages = [x for x in f.languages if x not in f.avoid_languages]
    if not f.languages and not f.avoid_languages and len(f.asks) == 1:
        f.languages = [_STYLE_LANGUAGE[g] for g in f.asks[0].genres[:1] if g in _STYLE_LANGUAGE]


# ---- moods, settings and subjects ---------------------------------------------------
def _scenes(f: Facets, words: list[str], sounds: Set[int], subject: Set[int]) -> None:
    """Moods and situations. Descriptions ("sad", "upbeat") decide the energy before settings do."""
    genres = {a for ask in f.asks for g in ask.genres for a in (g, *vocab.ancestors(g))}
    text = [GAP if i in sounds and w not in _KEEP_MOOD else w for i, w in enumerate(words)]
    found, rest = phrases().find(" ".join(text))
    direct, setting = [], []
    implied: dict[str, float] = {}
    for at, n, phrase in found:
        cues = phrase.cues
        if "metal" in genres and cues[0] in ("mellow", "calm"):
            continue  # slow metal is heavy, not gentle
        for weight, cue in zip((1.0, 0.6, 0.4), cues, strict=False):
            f.cues[cue] = max(f.cues.get(cue, 0), weight if n > 1 else 0.9 * weight)
        company = [w for w in text[max(0, at - 2):at] if w not in ("my", "the", "some", "our", "a")][-1:] == ["with"]
        for weight, topic in zip((0.9, 0.75, 0.6), () if company else phrase.topics, strict=False):
            implied[topic] = max(implied.get(topic, 0), weight)
        (direct if cues[0] in vocab.DESCRIPTIVE else setting).append(phrase.energy or vocab.CUES[cues[0]].energy)
    if not f.topics and not f.about:
        _topic_songs(f, rest, ["song" if i in sounds else w for i, w in enumerate(words)])
    if not f.topics and not f.about:
        for cue, weight in f.cues.items():
            for topic, x in vocab.CUE_TOPICS.get(cue, {}).items():
                implied[topic] = max(implied.get(topic, 0), 0.7 * x * weight)
        f.topics = {t: round(w, 2) for t, w in implied.items()}
    if not f.arc and not f.energy:
        f.energy = _meet([s for s in direct if s] or [s for s in setting if s])
    unread = [w for i, w in enumerate(rest) if i not in subject and w.isalpha() and w.isascii() and len(w) > 2]
    f.words = [w for w in unread if w not in STOP and w not in LANGUAGES][:8]


def _meet(spans: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Overlap of energy ranges, or their middle ground when they disagree ("heavy and dreamy")."""
    if not spans:
        return None
    lo, hi = max(a for a, _ in spans), min(b for _, b in spans)
    if lo > hi:
        lo, hi = sum(a for a, _ in spans) / len(spans), sum(b for _, b in spans) / len(spans)
    slack = max(0.0, 2 - (hi - lo)) / 2
    return max(1.0, round(lo - slack, 1)), min(9.0, round(hi + slack, 1))


def _subject(f: Facets, text: str) -> Set[int]:
    """Read "songs about ...". Returns the positions of the words that say it."""
    m = _ABOUT.search(text)
    if not m:
        return frozenset()
    end = m.end(1)
    if hit := topic_names().at(split(text[m.start(1):]), 0):  # a listed subject may go on: "falling for a friend"
        while end < len(text) and len(split(text[m.start(1):end])) < hit[0]:
            end += 1
    # "Love, loss and hope" is a list of subjects. "Summer, upbeat and fun" isn't.
    while (n := _LISTED.match(text, end)) and n[1] in topic_names():
        end = n.end()
    said = text[m.start(1):end]
    f.topics, f.about = _subjects(said)
    f.apart = _AND.search(said) is not None
    start = len(split(text[:m.start()]))
    return frozenset(range(start, start + len(split(text[m.start():end]))))


def _subjects(text: str) -> tuple[dict[str, float], list[str]]:
    """What "about ..." names: known topics, and the words to look for in what each song is about.

    War belongs to the broad protest topic, but songs about war itself come first.
    """
    found, words = topic_names().find(text)
    asked, known = split(text), {}
    for at, n, topic in found:
        broad = topics()[topic].broad and " ".join(asked[at:at + n]) not in (topic, f"the {topic}")
        known[topic] = max(known.get(topic, 0), 0.8 if broad else 1.0)
        if broad:
            words[at:at + n] = asked[at:at + n]
    return known, [w for w in words if w.isalnum() and w not in STOP][:4]


def _topic_songs(f: Facets, left: list[str], words: list[str]) -> None:
    """"War songs", "queer pop" and "songs with a money theme" ask for a subject as "songs about war" does."""
    for at, n, topic in topic_names().find(" ".join(left))[0]:
        if topic == "music" or STOP.issuperset(left[at:at + n]) or not _SONGS.intersection(words[at + n:at + n + 1]):
            continue
        f.topics, f.about = _subjects(" ".join(left[at:at + n]))
        left[at:at + n] = [GAP] * n
        return


# ---- refusals ----------------------------------------------------------------------
def _refuse(f: Facets, text: str) -> None:
    """Note what a stretch of text leaves out. A voice or a kind of recording leaves its opposite."""
    if m := re.search(r"\babout\s+(.+)", text, re.I):
        found, rest = topic_names().find(m[1])
        f.avoid_topics += [topic for *_, topic in found]
        f.avoid_about += [w for w in rest if w.isalnum() and w not in STOP][:4]
        return
    for pattern, voice in ((_FEMALE, "m"), (_MALE, "f"), (_INSTRUMENTAL, "v"), (_SUNG, "i")):
        if pattern.search(text) or voice in "mf" and re.fullmatch(rf"\W*(?:{'wom[ae]n|girls|females?' if voice == 'm' else 'm[ae]n|guys|males?'})\W*", text, re.I):
            f.vocals, text = voice, pattern.sub(blank, text)
            break
    for take, pattern in (*_TAKES.items(), ("live", re.compile(r"\blive\b", re.I)), ("acoustic", _ACOUSTIC)):
        if pattern.search(text):
            f.avoid_takes.append(take)
            text = pattern.sub(blank, text)
    text = re.sub(rf"\bclean(?=\s+(?:versions?|edits?|lyrics|{MUSIC}))", blank, text, flags=re.I)
    if _SWEARING.search(text):
        f.clean, text = True, _SWEARING.sub(blank, text)
    if _DEEP.search(text) or _FAMOUS.search(text):
        f.popularity = 1 if _DEEP.search(text) else -1
        text = _FAMOUS.sub(blank, _DEEP.sub(blank, text))
    if _BALLADS.search(text):
        f.avoid_cues.append("ballad")
        text = _BALLADS.sub(blank, text)
    spans, sounds, text = named(text)
    f.avoid_eras += spans or sounds
    words = split(text)
    for at, n, style in _sounds(text):
        if not spans and not sounds:  # "no 80s pop" is about the decade
            _refuse_style(f, " ".join(words[at:at + n]), style)
        words[at:at + n] = [GAP] * n if not LANGUAGES.keys() & set(words[at:at + n]) or n > 1 else words[at:at + n]
    f.avoid_languages += [LANGUAGES[w] for w in words if w in LANGUAGES]
    rest = " ".join(words)
    f.avoid_topics += [topic for at, n, topic in topic_names().find(rest)[0] if _SONGS.intersection(words[at + n:at + n + 1])]
    f.avoid_cues += [cue for name, cue in _QUIET.items() if re.search(rf"\b{name}\b", rest)]
    f.avoid_cues += [phrase.cues[0] for *_, phrase in phrases().find(rest)[0]]


def _refuse_style(f: Facets, name: str, style: Style) -> None:
    """Leave out the sound named, not the related ones that help to find it: "no disco" keeps the funk."""
    first, *others = style.labels
    if style.school and not {name, style.school} & set(vocab.GENRES):
        f.avoid_styles.append(style.school)
        return
    f.avoid_genres.append(first)
    if name not in vocab.GENRES:  # "no dance music" covers several genres of one family
        family = vocab.ancestors(first)
        f.avoid_genres += [x for x in others if family & vocab.ancestors(x) and x not in family and first not in vocab.ancestors(x)]


def _settle(f: Facets) -> None:
    """Drop what is refused from what is asked for: "pop but no dance pop", "Korean music but no K-pop"."""
    for name in ("avoid_genres", "avoid_cues", "avoid_topics", "avoid_about", "avoid_languages", "avoid_eras", "avoid_takes", "avoid_styles"):
        setattr(f, name, list(dict.fromkeys(getattr(f, name))))
    for ask in list(f.asks):
        kept = [g for g in ask.genres if g not in f.avoid_genres]
        if kept:
            ask.genres = kept
        elif f.languages:
            f.asks.remove(ask)
        else:  # "rap, but not the usual rap"
            f.avoid_genres = [g for g in f.avoid_genres if g not in ask.genres]
    f.genres = list(dict.fromkeys(g for ask in f.asks for g in ask.genres))
    f.cues = {k: w for k, w in f.cues.items() if k not in f.avoid_cues}
    f.topics = {k: w for k, w in f.topics.items() if k not in f.avoid_topics}
    f.languages = [x for x in f.languages if x not in f.avoid_languages]
