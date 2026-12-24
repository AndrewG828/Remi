"""Read what a request asks for beyond names: sound, scene, era, language and what to leave out.

A request is first split into what it wants and what it refuses (`refusals.py`), and then the same things are
looked for in both. This is local text matching over the lists in `wording.py`. It makes no lookups.
"""

from __future__ import annotations

import re
from collections.abc import Sequence, Set

from . import asides, vocab
from .blends import INSTRUMENT, PLAYED, blend, festive, originals, shared, tinged
from .degrees import degrees, superlatives
from .intent import normalize_request
from .lengths import COUNTS, measure
from .models import Ask, Facets
from .names import MARK, TITLE, Mention, mask
from .refusals import NAME, divide, refuses, subject_end
from .rewording import reword
from .scenes import scenes
from .spelling import full
from .translate import filler, language, translate
from .wording import (
    GAP,
    SKIP,
    STOP,
    Style,
    apart,
    blank,
    gapped,
    holds,
    moments,
    phrases,
    roots,
    schools,
    slashes,
    split,
    styles,
    subject_names,
    topic_names,
    topics,
)
from .years import DECADES, MUSIC, TWO_DECADES, Span, despite, ever, flavor, limits, named, period

_NOT_GENRE = re.compile(rf"""
    \b(?:my|our|your|their|his|her|the|a|an|this|that|new|old|first|dream|beach|lake|tree|doll|bounce|bouncy|opera|whole|empty|full|coffee|haunted|open|parents|moms?|
        dads?|grandmas?|friends?|\w+['’]s|at\ \w+s)\ house\b(?!\ (?:{MUSIC}|nights?|djs?|raves?|vibes?|feel|sound|groove)\b)
  | \bhouse\ ?(?:part(?:y|ies)|warming|cleaning|work|chores?|plants?|guests?|hunting|keeping|sitting|painting)\b
  | \b(?:around|clean(?:ing)?|paint(?:ing)?|leaving|building)\ (?:the\ |my\ |our\ )?house\b
  | \brock(?:ing)?\ (?:climb\w*|chair|garden|bottom|wall)\b | \brock(?:ing)?\ (?:my|the|our|a|this|that|your)\b
  | (?<=\bwith\ )minimal\b | \bminimal(?=\ (?!(?:wave|techno|tech|house|sets?|music|mix(?:es)?|tracks?|tunes?|beats?|grooves?|rollers?|dubstep|dnb|electronic|
        and|or|for|to|at|in|from|that|with)\b)[a-z])
  | \b(?:my|the|our|a|your|his|her|their|this|\w+['’]s)\ garage\b(?!\ (?:{MUSIC}|rock|punk|revival)\b) | \bgarage\ (?:sale|gym|door)\b
  | \b(?:the|another|foreign|cross|across\ the|this|(?:to|in|from|visiting)\ (?:a\ )?new)\ country\b(?!\ (?:{MUSIC}|rock|pop|rap|sound|twang)\b)
  | \bcountry\ (?:side|roads?(?!\ trip)|house(?!\ music)|club|walk|lane)\b
  | \b(?:the|this|my|your|our|a|whole|all\ over\ the)\ world\b(?!\ {MUSIC})
  | \bmusical\ (?:journey|taste|trip|experience|adventure|genius|chairs|mood|style|instruments?|interlude|background)\b
  | \b(?:summer|beach|bank|spring|sunny|ski|on|package|city)\ holidays?\b | \bholidays?\ (?:in|to|abroad|romance|read)\b
  | \bmetal\ (?:detect\w*|work\w*|shop)\b | \bpop\ (?:quiz|up|ups|culture|over|out)\b
  | \bpop\ (?:by(?!\ [\ue000-\uf8ff])|corn)\b | \bsoda\ pop\b | \bjazz\ (?:up|hands)\b | \bthirst\ traps?\b | \b(?:friend|named|boyfriend|brother|son)\ christian\b
  | \bsoul\ (?:search\w*|mates?|food|cycle|crushing)\b | \b(?:my|your|his|her)\ soul\b
  | \b(?:feeling|got|have|having|with|monday|winter|sunday|baby|school|work|vacation)\ (?:the\ )?blues\b(?!\ (?:{MUSIC}|{INSTRUMENT}))
  | \b(?:in|out\ of)\ (?:a|this|my)\ (?:funk|trance)\b | \b(?:fire|running|football|basketball|soccer)\ drills?\b
  | \b(?:chips\ and|making|homemade|fresh)\ salsa\b | \blatin\ (?:class|exam|homework)\b
  | \bporch\ swing\b | \bswing\ (?:by|set)\b | \bsoap\ operas?\b | \bindie\ (?:games?|films?|movies?|bookstore)\b
  | \b(?:the|a|my|our|his|her|power|cordless|electric|new|old)\ drill\b(?!\ (?:rap|beats?|sounds?|scene|from|{MUSIC})\b)
  | \b(?:on|off|onto|from)\ (?:the|a|my|our|his|her)\ swings?\b(?!\ {MUSIC}) | \bswings?\ (?:sets?|chairs?|seats?)\b | \b(?:golf|mood|tire|baby)\ swings?\b
  | \b(?:our|my|your|hotel|airport|hospital|office|departure|tv)\ lounge\b(?!\ (?:jazz|singers?|{MUSIC})\b)
  | \b(?:mouse|rat|speed|tourist|sand)\ ?traps?\b | \btrap\ ?doors?\b
  | \bopera\ (?:tickets?|glasses)\b | \bbounc(?:e|y)\ castles?\b
  | \bmetal\ (?:fences?|gates?|roof|doors?|poles?|box|sheets?|shelf|shelves|frames?|pipes?|bowls?|chairs?|table|bed|bucket|stairs|ladder)\b
  | \b(?:lunch|smoke|school|toilet|short|long|lots\ of|many|few|no|more|regular)\ breaks\b | \btak(?:e|es|ing)\ (?:\w+\ ){{0,3}}breaks\b
  | \balternatives?\ (?:to|for)\b | \bindustrial\ (?:area|estate|park|zone|kitchen|site|unit|city|town|building|engineer\w*|design\w*)\b
  | \bhard\ ?core\ (?:gamers?|fans?|runners?|readers?|players?|training|workouts?|knitters?|hikers?)\b
  | \b(?:good|great|big)\ surf\b | \bsurf(?:ing)?\ (?:trip|lesson|session|board|spot)\b
  | \b(?:english|korean|japanese|french|spanish|german|italian|chinese|indian|mexican)\ (?:class|exam|food|restaurant|homework|bbq|barbecue|dinner)\b
  | \b(?:drama|movie|film|kdrama)\ (?:night|marathon)\b | \bdance\ (?:floor|class|practice|studio|battle|party|recital)\b
""", re.I | re.X)
_MISTAKEN = tuple("""house rock minimal garage country world musical holiday metal pop jazz trap christian soul blues funk trance drill salsa swing opera indie surf
lounge break alternative industrial hard bounc
class exam food
restaurant homework bbq barbecue dinner night marathon dance""".split())
_WITH_SOUND = re.compile(rf"\b(?:with|and|lots of|plenty of|big|heavy on)\s+(?:(?!with\b|and\b)[\w&-]+\s+){{0,3}}?{INSTRUMENT}\b(?:\s+(?:and|or)\s+(?:\w+\s+)?{INSTRUMENT}\b)?|"
                         rf"\b(?:soul|jazz|funk|disco|gospel|r&b|classical|latin)\s+samples?\b", re.I)
_VERB = re.compile(r"\bi hate (?:how much|that) i (?:love|like)\b|\b(?:that|which|it) screams?(?=\s+\w)|\b(?:i|we|you|they|she|he|who|that)\s+(?:(?:really|just|still|also|always|would|might|absolutely|honestly|all|both)\s+)*"
                   r"(?:love|loved|loves|like|liked|enjoy|want|need|miss(?= (?:the )?(?:sound|days)))\b|"
                   r"\bif (?:i|you) (?:love|like|liked)\b|\b(?:crazy|obsessed|mad) (?:about|with)\b|\bin the mood\b|\bin love with (?=this|that)", re.I)
_LIKES = re.compile(r"\b((?!(?:lost|past|first|true|summer|two|he|she)\b)[^\W\d_]+)\s+(?:(?:really|absolutely|also)\s+)?(?:loves|would\s+(?:really\s+)?(?:love|like))\b(?!\s+(?:me|you|him|her|us)\b)|"
                    r"\b(kids|children|toddlers|students|friends|parents|guests|everyone|people|twins|sons|daughters)\s+(?:all\s+|really\s+)?love\b(?!\s+(?:me|you|him|her|us|songs?)\b)", re.I)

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
_NOT_SPOKEN = (rf"(?!\s+(?:harlem|food|guitars?|restaurant|dinner|wine)\b(?! {MUSIC}))(?!\s+(?:my|your|class|exam|test|homework|lit|literature|essay|life|coffee|tea|press|"
               r"breakfast|toast|yogurt|takeout|bbq|barbecue|oven|kiss|massage|bath|sauna|manicure|nails|shepherd|bulldogs?)\b)")
_IN_LANGUAGE = re.compile(
    rf"\bin\s+{_LANGS}\b{_NOT_SPOKEN}|\b(?:only|all|half|fully|entirely|just|(?:mix|blend|mixture|combo)\s+of)\s+{_LANGS}\b{_NOT_SPOKEN}|"
    rf"\b{_LANGS}[\s-](?:language|speaking|sung|lyrics|vocals|songs?|music|tracks?|only|singers?|artists?)\b|"
    r"\b(?:canciones|chansons|canzoni|músicas|şarkılar|español|espanol|français|francais|italiano|deutsche?|português|portugues|türkçe)\b", re.I)
_LANGUAGE_SONGS = re.compile(rf"\b{_LANGS}\b{_NOT_SPOKEN}(?:[\s-]+(?!(?:and|or|but|for|with|style|the|to|in|from)\b)[\w&'-]+){{0,2}}?[\s-]+"
                             r"(?:songs?|music|tracks?|playlists?|mix|hits|bangers|ballads|classics|anthems)\b", re.I)
_ANY_LANGUAGE = re.compile(rf"\b(?:{_LANG})\b", re.I)
_SOME = r"(?:a\s+few|some|a\s+couple\s+of|two\s+or\s+three|a\s+little)"
_SOME_LANGUAGE = re.compile(rf"\bnot\s+(?:only|just|all)\s+(?:in\s+)?(?:{_LANG})\b|\b(?:isn'?t|aren'?t)\s+(?:only|just|all)\s+(?:in\s+)?(?:{_LANG})\b|"
                            rf"\b(?:sprinkle|mix|mixing|throw|sneak|slip|add|put|work)\b(?:\s+in)?\s+{_SOME}\s+(?:\w+\s+)?(?:{_LANG})\b[^.;!?]*?\b(?:into|in|among)\s+(?:a|the|my|our)\b", re.I)
_WORDLESS_OR = r"(?:instrumentals?|(?:without|no)\s+(?:any\s+)?(?:words|lyrics|vocals|singing))"
_EITHER = re.compile(rf"\b{_WORDLESS_OR}\s*,?\s+or\s+(?:(?:something|songs?|music|anything|sung)\s+)?(?:in\s+)?(?P<one>{_LANG})\b|"
                     rf"\b(?:in\s+)?(?P<two>{_LANG})\s*,?\s+or\s+{_WORDLESS_OR}\b", re.I)
_NOT_ONLY = re.compile(r"\bnot\s+(?:just|only)\s+(?P<what>[^,.;:!?\n]{2,30}?)(?P<songs>\s+(?:songs?|music|stuff))?"
                       r"(?=\s*(?:$|[,.;:!?\n]|\b(?:but|please|and|for)\b))", re.I)
_NOT_LANGUAGE = re.compile(rf"\bnon[\s-]?({_LANG})\b", re.I)
_WORDLESS = frozenset(("electronic", "classical", "jazz", "soundtrack"))
_STYLE_LANGUAGE = {"french pop": "fr", "french rap": "fr", "german rap": "de", "german pop": "de", "italian pop": "it",
                   "bollywood": "hi", "punjabi": "pa", "turkish pop": "tr", "arabic pop": "ar", "greek pop": "el"}
_SUNG_STYLES = {*_STYLE_LANGUAGE, "j-pop", "k-pop", "mandopop", "cantopop"}
_ALPHABETS = (("\u3040-\u30ff", "ja"), ("\uac00-\ud7af", "ko"), ("\u4e00-\u9fff", "zh"), ("\u0900-\u097f", "hi"), ("\u0600-\u06ff", "ar"),
              ("\u0400-\u04ff", "ru"), ("\u0370-\u03ff", "el"), ("\u0590-\u05ff", "he"), ("\u0e00-\u0e7f", "th"))

_NO_PART = (r"(?!\s+(?:intros?|outros?|breaks?|breakdowns?|sections?|parts?|passages?|interludes?|solos?|bridges?|bits?|openings?|endings?|"
            r"build[\s-]?ups?)\b)")
_INSTRUMENTAL = re.compile(rf"\b(?:minimal|barely any|hardly any|very few|sparse) (?:lyrics|vocals?|words|singing)\b|\binstrumentals?\b{_NO_PART}(?: (?:only|music|versions?))?|\bwordless\b|\b(?:lyric|vocal|word)s?[\s-](?:less|free)\b", re.I)
_SUNG = re.compile(r"\b(?:vocals?|lyrics?|words|singing|(?<!new )(?<!old )(?<!lead )(?<!original )singers?|voices?|one singing)\b", re.I)
_ACOUSTIC = re.compile(r"\b(?:ac+oustic|unplugged|stripped[\s-]?(?:down|back)|campfire guitar)\b", re.I)
_SCENES = ("rock", "pop", "punk", "rap", "hip[\\s-]?hop", "country", "metal", "jazz", "soul", "r&b", "folk", "indie", "music", "blues", "motown", "electronic")
_SINGERS = r"(?:singers?|singing|vocals?|vocalists?|artists?|rappers?|voices?|groups?|bands?|songwriters?|mcs?|djs?)"
_FEMALE = re.compile(rf"\b(?:female|women|woman|girl|lady|ladies|female[\s-]fronted|women[\s-]led|female[\s-]led)[\s-]+(?:{_SINGERS}|led|fronted|only|country)\b|"
                     r"\b(?:by|only|just|all|mostly|more) (?:women|girls|ladies|female)\b|\b(?:pop|rock|rap|country) girl(?:s|ies)\b|"
                     r"\b(?:women|girls|ladies) (?:(?:who|that) (?:can |really |know how to )*(?:sing|rap|rock|play|scream|shred|front|write|make)\b|"
                     rf"(?:in|of) (?:the )?(?:{'|'.join(_SCENES)}|(?:19|20)?\d0s)\b)|\b(?:wom[ae]n|girl|lady)['’]?s (?:voices?|singing|vocals?)\b|"
                     r"\bgirls? only\b|\b(?:wom[ae]n|girls?) (?:sings?|singing|with (?:a |her )?guitar)\b|"
                     r"\b(?:sung|performed) by (?:a |some )?(?:wom[ae]n|girls?|ladies|females?)\b|\bqueens of\b|\bfemcees?\b|\briot gr+l\b|"
                     rf"\b(?:all[\s-])?(?:female|women|girl)[\s-]+(?:\w[\w&-]*\s+){{1,2}}?{_SINGERS}\b", re.I)
_MALE = re.compile(rf"\b(?:male|men|boy|guy)[\s-]+(?:{_SINGERS}|only)\b|\bboybands?\b|\b(?:by|only|just|all) (?:men|guys|males?)\b|\bmen'?s choir\b|"
                   r"\b(?:m[ae]n|guys?|dudes?|boys?) (?:sings?|singing|only|with (?:a |his )?guitar)\b|\b(?:sung|performed) by (?:a |some )?(?:m[ae]n|guys?|males?|boys?)\b|"
                   rf"\b(?:all[\s-])?male[\s-]+(?:\w[\w&-]*\s+){{1,2}}?{_SINGERS}\b", re.I)
_HE, _SHE = r"(?:an? )?(?:male|m[ae]n|guys?|boys?)", r"(?:an? )?(?:female|wom[ae]n|girls?|ladies|lady)"
_AND_OR = r" ?(?:(?:and|&|/|\+) ?|-)?"
_TOGETHER = (rf"\b(?:(?:{_HE}{_AND_OR}{_SHE}|{_SHE}(?: and | ?[&/+] ?){_HE}) (?:vocal\w*|voices?|sing\w*|duo)|"
             rf"(?:sung|singing) by (?:{_HE} and {_SHE}|{_SHE} and {_HE}))\b")
_GUEST = re.compile(rf"\b(?:with|and) (?:some )?(?:{_HE}|{_SHE}) (?:back(?:ing|ground|up) (?:vocal\w*|voices?|singers?)|choirs?|"
                    r"(?:vocal\w*|voices?|sing\w*) (?:on|in|for|doing|singing) the (?:hooks?|chorus(?:es)?|back(?:ground)?))\b", re.I)
_BOTH = rf"(?:{_HE}{_AND_OR}{_SHE}|{_SHE}{_AND_OR}{_HE})"
_DUETS = (rf"\b(?:{_BOTH}\s+)?duets?\b(?:\s+(?:with|between|by|of|sung by)\s+(?:both\s+)?{_BOTH}\b)?|"
          r"\b(?:where|with|by|for)\s+two\s+(?:people|singers?|voices|vocalists)\b(?:\s+sing\w*)?(?:\s+(?:together|to each other))?")
_TAKES = {"duet": re.compile(rf"{_DUETS}|{_TOGETHER}", re.I),
          "collab": re.compile(r"\b(?:collabs?|collaborations?)\b", re.I),
          "cover": re.compile(r"\b(?:covers?(?= (?:of|songs?|versions?|playlist|mix|only)\b)|(?<!album )(?<!record )(?<!under )(?<!the )(?<!that )(?<!which )covers|cover (?:songs?|versions?))\b", re.I),
          "live": re.compile(r"(?<!long )(?<!to )(?<!i )(?<!we )\blive(?= (?:only|jazz|rock|blues|bluegrass|metal|punk|country|soul|funk|"
                             r"(?:\w+ )?(?:versions?|recordings?|albums?|performances?|takes?|cuts?|songs?|tracks?|music|sets?|shows?|concerts?))\b)|"
                             r"\b(?:recorded|played|only|all) live\b", re.I),
          "remix": re.compile(r"\bremix(?:es|ed)?\b", re.I)}
_ORIGINALS = {"live": re.compile(r"\bstudio (?:versions?|recordings?|albums?)\b", re.I), "duet": re.compile(r"\bsolo (?:songs|tracks|music)\b", re.I),
              "cover": re.compile(r"\boriginal (?:versions?|recordings?)\b|\b(?:the|only) originals\b", re.I)}
_GUESTS = re.compile(r"\bfeatures?\b", re.I)
_ALTERED = re.compile(r"\b(?:sped[\s-]?up|slowed(?:[\s-]?down)?(?:\s*(?:and|&|\+)\s*reverb)?|nightcore|karaoke|8d|reverb|remasters?|remastered|re-?recordings?)\b", re.I)
_SWEARING = re.compile(r"\b(?:swear(?:ing|s)?|swear words?|curs(?:es?|ing)|cuss\w*|profan\w+|explicit\w*|(?:bad|n)[\s-]words?|(?:bad|foul|strong|adult) language|f[\s-]bombs|vulgar\w*|inappropriate|"
                       r"rude|crude|offensive|naughty|nasty|filthy|obscen\w+|x[\s-]rated|"
                       r"dirty(?! (?:south|dutch|dancing)))\b", re.I)
_CLEAN = re.compile(
    r"\bnon[\s-]?explicit\b|\bs[\s-]?f[\s-]?w\b|\bcensored\b|\bradio edits?\b|\b(?:pg|(?:g|pg)[\s-]rated)\b|\bsuitable for (?:all ages|kids|children|work)\b|"
    r"\b(?:kid|family|child|school|office|church|work)[\s-](?:friendly|safe|appropriate)\b|"
    r"\b(?:appropriate|safe|ok|okay) for (?:kids|children|school|work|church|the office|class)\b", re.I)
_CLEANING = re.compile(r"\b(?:to|i|we|you|me|us|they|spring|deep|let'?s|gonna|gotta|help(?:s|ing)?|while)\s+clean\b|"
                       r"\bclean\s+(?:the|my|our|your|his|her|their|this|up|out|house|rooms?|kitchen|apartment|bathroom|car|girl|guitars?|vocals|slate|break|"
                       r"sheets|tones?|and)\b", re.I)
_HOT = re.compile(r"\b(?:hottest|hot 100|hot(?= (?:new|right now)\b))", re.I)
_HITS = re.compile(r"\bon the radio\b|"
                   r"\b(?:number|no\.?|#) ?(?:1|one)s?\b|\bchart[\s-]?topp\w+\b|\bbillboard\b|\bhot 100\b|\bhottest\b|\bhot (?:new|right now)\b|"
                   r"\b(?:popular|big) right now\b|\bmost[\s-](?:streamed|played|popular)\b|\bbest[\s-]known\b|\b(?:biggest|greatest|top|popular|famous|well[\s-]known|mainstream|iconic|number one|#1|radio)\s+(?:\w+\s+){0,2}(?:hits?|songs?|tracks?|bangers?|anthems?)\b|"
                   r"\bhits\b|\bcrowd[\s-]?pleas\w+\b|\bevery(?:one|body) (?:knows|will know|can sing)\b|\bboth know\b|\bsongs? (?:we|people) all know\b|\bclassics\b|"
                   r"\bmore (?:popular|famous|mainstream|recogni[sz]able|well[\s-]known)\b|\bbigger (?:songs|names)\b|\bbetter[\s-]known\b", re.I)
_VIRAL = re.compile(r"\b(?:tik[\s-]?tok|(?:going |went |gone )?viral|trending|reels)\b(?! (?:shoegaze|pop punk|rap))", re.I)
_DEEP = re.compile(r"\bdeep(?:er)? cuts?\b|\bmore (?:obscure|underground|niche)\b|\bunderground\b|\bhidden gems?\b|\bobscure\b|\bles(?:s|ser)[\s-]?known\b|"
                   r"\bb[\s-]sides?\b|\bunderrated\b|\boverlooked\b|\blittle[\s-]known\b|\bunknown (?:artists?|bands?|songs?|music)\b|\b(?:non|anti)[\s-]?mainstream\b|"
                   r"\b(?:small|smaller|up[\s-]and[\s-]coming|unsigned) (?:artists?|bands?|acts)\b|\b(?:few|less than|under|fewer than) (?:a |\d+ ?)?(?:\w+ )?(?:plays|streams|listeners)\b", re.I)
_FAMOUS = re.compile(r"\b(?:mainstream|obvious|popular|overplayed|famous|hits|radio|top 40|big names|(?:well[\s-])?known|commercial)\b", re.I)
_BALLADS = re.compile(r"\b(?:power |slow |sad |love |soft )?(?:ballads?|slow (?:songs?|ones|dances?|stuff|jams?))\b", re.I)
_TOO = re.compile(r"\W*(?:(?:that's|that is|that are|overly|getting|being)\s+)*(?:too|so|that|overly|super|very|really|quite|as)\b", re.I)
_AGE = re.compile(rf"\W*(?:(?:too|very|that|super|really|any|the|stuff|{MUSIC})\W+)*(old|vintage|modern|recent|new(?!\W+(?:music|to me)\b))"
                  rf"(?:\W+(?:stuff|ones?|please|{MUSIC}))*\W*", re.I)
_FILLER = frozenset("really human loud big main lead real actual having contain distracting please".split())
_LOUD = re.compile(r"\b(?:loud|heavy|hard|big|busy|aggressive|crazy|pounding|intense|fast)\b", re.I)
_DRUMS = re.compile(r"\b(?:drums?|drumming|percussion)\b(?!\W*(?:(?:and|&|n)\W+bass|solos?|fills?|machines?|intros?|breaks?)\b)|"
                    r"^\W*(?:any\W+|the\W+|a\W+)?beats?\W*$", re.I)
_QUIET = {"drums": "energetic", "percussion": "energetic", "screaming": "aggressive", "guitar solos": "intense", "drops": "energetic"}

_ABOUT = re.compile(r"(?<!\bhow )(?<!\bwhat )(?<!\bmuch )(?<!\blittle )(?<!\bbook )(?<!\bbooks )(?<!\bpaper )(?<!\bpodcast )(?<!\bdocumentary )(?<!\btalked )(?<!\btold )(?<!\blearned )(?<!\bworried )(?<!\bnervous )(?<!\bexcited )(?<!\bthink )(?<!\bthinking )(?<!\bout and )(?<!\bup and )(?<!\bcrazy )(?<!\bcare )(?<!\bworry )(?<!\bpicky )(?<!\bit's )\babout\s+(?!to\b|"
                    rf"(?:\d+|{'|'.join(COUNTS)}|half|an?|\w+teen)\s+(?:(?:and|a|half|dozen|couple|few|of)\s+)*(?:[\w&'-]+\s+)?(?:songs?|tracks?|tunes?|minutes?|mins?|hours?|years? ago|bpm)\b)"
                    r"([^,.;:!?\n]+?)(?=[,.;:!?\n]|\s+(?:but|for|while|when|with|that|to (?:play|listen|help))\b|$)", re.I)
_AND = re.compile(r"\s*(?:,\s*(?:and\s+|or\s+)?|\s+(?:and|or|plus)\s+|&|/)\s*", re.I)
_LISTED = re.compile(rf"{_AND.pattern}([\w' -]+?)(?=[,.;:!?\n&/]|\s+(?:and|or|plus|but|for|while|when|with|that)\b|$)", re.I)
_SONGS = frozenset("song songs anthem anthems track tracks tune tunes ballad ballads bangers playlist mix theme themed".split())
_THEN_HITS = re.compile(r"[\s,.;]*\b(?:(?:and|or)\s+)?(?:then|later|after(?:wards|\s+that)?|finally|(?:finish|end)(?:ing)?\s+with)\s+(?:(?:play|some|with|a\s+few|a\s+bit\s+of|the)\s+)*"
                        r"(?P<years>(?:'?(?:19|20)?\d0'?s|current|recent|modern|today'?s)(?:\s+(?:and|&)\s+(?:19|20)?\d0s)?)\s+(?:hits|bangers|chart\s+hits)\b", re.I)
_JOIN = frozenset("and with plus meet meets next alongside then half vs , & + /".split())
_MEASURES = frozenset("""second seconds minute minutes min mins hour hours max maximum min minimum per each
ones version versions recording recordings performance performances""".split())
_KEEP_MOOD = frozenset("""sad emotional romantic chill dark party festival epic relaxing calm peaceful uplifting sexy moody sensual funny
late night love slow happy summer wedding dance heavy road trip soft dreamy quiet mellow angry upbeat sunny""".split())
_TRIP = re.compile(r"\b((?:summer|beach|spring|sunny|city|package|on)\s+)holidays?\b|\bholidays?(?=\s+(?:in|to|abroad|romance|read)\b)", re.I)
_PICTURES = {c: words for pictures, words in {
    "😭😢🥲☹😞😔": "sad", "💔": "heartbreak", "❤🥰😍💕💖💘💗😘": "love", "🎉🥳🍾🪩": "party", "🎂": "birthday", "🌧☔": "rainy", "☕": "coffee",
    "🏖🌊🌴": "beach", "☀🌞": "summer", "🎃👻": "halloween", "🎄🎅": "christmas", "💪🏋": "workout", "🏃": "running", "😴💤": "sleep", "💃🕺": "dancing",
    "🚗": "driving", "🌙🌃": "night", "🍷🕯": "romantic", "😂🤣": "funny", "😡🤬": "angry", "🧘": "yoga", "📚": "studying", "❄⛄": "winter",
    "🎮": "gaming", "✈": "travel", "🍂": "autumn", "👰": "wedding", "🧹": "cleaning"}.items() for c in pictures}
_LIBRARY = re.compile(r"\bmy (?:music |spotify )?library\b", re.I)
_NOBODY = re.compile(r"\b(?:nobody|no ?one|few people|hardly anyone) (?:has |have |'?s )?(?:ever )?(?:knows?|heard)\b(?: (?:of|about)\b)?|"
                     r"\bno[\s-]name(?= (?:artists?|bands?|singers?|rappers?)\b)", re.I)
_UNLESS_MORE = "for the weekend"
Found = list[tuple[int, int, Style]]


def read(prompt: str, mentions: Sequence[Mention] = ()) -> tuple[Facets, set[int], set[int]]:
    """Describe a request, and say which of the names already found in it to leave out and which are only allowed."""
    f = Facets()
    if not mentions and not re.search(r"\w", prompt):
        prompt = " ".join(_PICTURES.get(c, c) for c in prompt)
    text = normalize_request(mask(prompt, mentions))
    foreign = language(text)
    text = reword(asides.leave_out(full(translate(text, foreign))))
    past = {k for k, m in enumerate(mentions) if chr((TITLE if m.title else MARK) + k) not in text}
    text = re.sub(r"\bnight in (?=[A-Z])", "night, in ", text)
    text = _TRIP.sub(lambda m: f"{m[1] or ''}vacation", text)
    text = originals(text)
    text = _then_hits(text)
    if either := holds(text, (" or",)) and _EITHER.search(text):
        text = _EITHER.sub(blank, text)
    text = _LIBRARY.sub("my collection", _NOBODY.sub("obscure", text))
    lo, hi, f.avoid_eras, text = limits(_VERB.sub(_said, _LIKES.sub(lambda m: f"{m[1] or m[2]} ", text)))
    wanted, refused, allowed = divide(measure(f, text))
    skipped, spared = ({k for stretch in part for c in stretch if (k := ord(c) - (MARK if ord(c) < TITLE else TITLE)) in range(len(mentions))}
                       for part in (refused, allowed))
    spared |= past
    for k, m in enumerate(mentions):
        if m.collection and k not in spared:
            (f.avoid_sets if k in skipped else f.like_sets if m.like else f.sets).append(m.collection)
            if k not in skipped and _HITS.search(prompt[m.start:m.end]):
                f.popularity = 1
    text, viral = _kinds(f, wanted)
    text = degrees(f, superlatives(text), any(m.like or m.title for m in mentions))
    subject = _subject(f, text)
    words, sounds = split(text), _sounds(text, subject)
    f.beside = float(_beside(text, mentions))
    words = _asks(f, words, sounds, lo, hi, listed="/" in text)
    if not f.asks and any(m.collection == "gospel choir" and not _HAVING.search(prompt[:m.start]) for m in mentions):
        f.asks = [Ask(["gospel"])]
    f.era = f.era or viral
    _languages(f, words, sounds)
    if either:
        f.languages = [LANGUAGES[(either["one"] or either["two"]).lower()], "xx"]
    elif len(f.languages) < 2 and _SOME_LANGUAGE.search(prompt):
        f.languages = []
    _not_only(f, prompt)
    if _BALLADS.search(text) and not {"k-pop ballads", "latin ballad", "slow jams"} & set(f.genres):
        f.cues["ballad"] = 1.0
    _scenes(f, words, {i for at, n, _ in sounds for i in range(at, at + n)}, subject)
    for stretch in refused:
        _refuse(f, stretch, wanted)
    if f.vocals == "i":
        f.languages, f.asks = [], [ask for ask in f.asks if ask.genres[0] not in _SUNG_STYLES]
    _settle(f)
    f.words = [w for w in f.words if w not in _GLUE and not filler(w, foreign)]
    if not f and not mentions:
        f.languages = [code for letters, code in _ALPHABETS if re.search(f"[{letters}]", prompt)][:1]
    return f, skipped, spared


_CLUB_REMIX = re.compile(r"\b(?:club|dance|edm|house|festival|dj|electronic)\s+(remix(?:es)?)\b", re.I)
_GLUE = frozenset("""side sides especially particularly mainly mostly him his her hers their era vein lane streak looking teaching practicing few rest
than ten off fit city once set build lean groups fan artists real big creative timeless lyrics sound stays based built rooted acts hanging using use""".split())
_HAVING = re.compile(r"\b(?:with|featuring|has|have|having)\s+(?:(?:an?|the|some|big|huge|full)\s+)*$", re.I)
_LOVED = re.compile(r"(?!that|which|who|it).*(?:love|like|enjoy)[ds]?$", re.I)


def _said(m: re.Match) -> str:
    """What to put for "I love" and "we want", which say nothing unless they start a listed phrase ("I love you")."""
    words, own = split(m[0] + m.string[m.end():m.end() + 60]), len(split(m[0]))
    if any(i + hit[0] > own for i in range(own) if (hit := phrases().at(words, i))):
        return m[0]
    if m[0][-4:].lower() in ("need", "want") or _LOVED.match(m[0]) and refuses(m.string[:m.start()]):
        return ", "
    return " "


def _then_hits(text: str) -> str:
    """"Jazz for the dinner, then 90s hits" means pop from the 90s, not jazz from the 90s."""
    m = _THEN_HITS.search(text) if holds(text, ("hits", "bangers", "chart")) else None
    if not m or not styles().find(text[:m.start()])[0]:
        return text
    return f"{text[:m.start()]}, then {m['years']} pop hits{text[m.end():]}"


def _not_only(f: Facets, prompt: str) -> None:
    """"Not just Christmas songs": what a mix isn't all about can't be the one sound of it."""
    for m in _NOT_ONLY.finditer(prompt) if f.asks else ():
        hit = styles().at(split(m["what"] + (m["songs"] or "")), 0)
        again = len(re.findall(rf"\b{re.escape(m['what'])}\b", prompt, re.I)) > 1
        if hit and (m["songs"] or not again) and all(a.genres == list(hit[1].labels) for a in f.asks):
            f.asks = []


def _kinds(f: Facets, text: str) -> tuple[str, Span | None]:
    """Voices, kinds of recording, fame and clean lyrics. Returns the text without them, and a trend's years."""
    for take in ("duet", "collab"):
        if not f.take and _TAKES[take].search(text):
            f.take, text = take, _TAKES[take].sub(lambda m: "songs".ljust(len(m[0]))[:len(m[0])], text)
    text = _GUEST.sub(blank, text)
    if _INSTRUMENTAL.search(text):
        f.vocals, text = "i", _INSTRUMENTAL.sub(blank, text)
    elif _FEMALE.search(text):
        f.vocals = "f"
    elif _MALE.search(text):
        f.vocals = "m"
    f.acoustic = bool(_ACOUSTIC.search(text))
    for take, pattern in _TAKES.items():
        if not f.take and holds(text, (take,)) and pattern.search(text):
            f.take, text = take, pattern.sub(blank, text)
    for take, pattern in _ORIGINALS.items() if holds(text, ("studio", "solo", "original")) else ():
        if not f.take and pattern.search(text):
            f.avoid_takes.append(take)
            text = pattern.sub(blank, text)
    if _CLEAN.search(text) or asides.children(text) or re.search(r"\bclean\b", _CLEANING.sub(" ", text), re.I):
        f.clean, text = True, re.sub(r"\b(?:non[\s-]?explicit|keep it clean|clean)\b", blank, text, flags=re.I)
    if _DEEP.search(text):
        f.popularity, text = -1, _DEEP.sub(blank, text)
    elif _HITS.search(text) or _VIRAL.search(text):
        f.popularity, text = 1, _HOT.sub(blank, text)
        if _VIRAL.search(text):
            return _VIRAL.sub(blank, text), (2016, ever()[1])
    return text, None



def _sounds(text: str, subject: Set[int] = frozenset()) -> Found:
    """Every sound named. "House party" and "blue skies" are listed situations, not house and blues."""
    words, cuts, text = split(text), slashes(text), apart(text)
    if TWO_DECADES.search(text):
        text = DECADES.sub(blank, text)
    if holds(text, _MISTAKEN):
        text = _NOT_GENRE.sub(blank, text)
    words = [GAP if i in subject else w for i, w in enumerate(gapped(words, text))]
    said = " ".join(words)
    listed = [(at, n) for at, n, _ in phrases().find(said)[0] if n > 1]
    danced = {i for at, n in listed for i in range(at + 1, at + n) if words[i].startswith("danc")}
    listed = {i for at, n in listed for i in range(at, at + n)}
    found = [hit for hit in _either(words, cuts, styles().find(said)[0])
             if hit[0] not in danced and (hit[1] > 1 or hit[0] not in listed)]
    sung = [hit for hit in found if not any(w.startswith("lullab") for w in words[hit[0]:sum(hit[:2])])]
    return shared(words, sung or found)


def _either(words: list[str], cuts: list[int], found: Found) -> Found:
    """"Jazz/house" is jazz and house, not jazz house. "Pop/rock" may as well be pop rock."""
    out = []
    for at, n, style in found:
        cut = next((c for c in cuts if at < c < at + n), 0) if style.school not in ("", *vocab.GENRES) else 0
        sides = [[(k + i, m, s) for i, m, s in styles().find(" ".join(words[k:end]))[0]]
                 for k, end in ((at, cut), (cut, at + n))] if cut else [[]]
        out += [hit for side in sides for hit in side] if all(sides) else [(at, n, style)]
    return out


def _distinct(found: Found) -> Found:
    """"Downtempo electronic" is one sound, described twice."""
    out: Found = []
    for at, n, style in found:
        near = [other for b, m, other in found if other != style and (b + m == at or at + n == b)]
        broader = {x for other in near for o in other.labels for x in vocab.ancestors(o)}
        if not broader.issuperset(style.labels) and style not in [other for *_, other in out]:
            out.append((at, n, style))
    return out


def _asks(f: Facets, words: list[str], sounds: Found, lo: int, hi: int, listed: bool = False) -> list[str]:
    """Split the request into the sounds it names, each with its years. Returns the words without years."""
    text = " ".join(words)
    described = set()
    for m in _WITH_SOUND.finditer(text):
        start = len(split(text[:m.start()]))
        described |= set(range(start, start + len(split(m[0]))))
    inside = {i for at, n, _ in sounds for i in range(at, at + n)}
    chosen = _distinct([hit for hit in sounds if hit[0] not in described]) or _distinct(sounds)
    ends = [i for i, w in enumerate(words) if w in _JOIN and i not in inside] + [len(words)]
    recent = despite(text, [g for *_, style in chosen for g in style.labels])
    for feel in (False,) if recent else (False, True):
        parts, rest, at = [], [], 0
        for end in ends:
            here = [(k, style) for k, _, style in chosen if at <= k < end]
            era, left = period(" ".join(words[at:end]), [g for _, style in here for g in style.labels], feel)
            left = gapped(words[at:end], left)
            gaps = [at + k for k, (a, b) in enumerate(zip(left, words[at:end], strict=True)) if a != b]
            parts.append((here, era, any(re.match(NAME, w) for w in left), gaps or [at]))
            rest += left
            at = end
        if eras := [era for _, era, *_ in parts if era]:
            break
    apart = len(set(eras)) > 1 or (len(eras) == 1 and not _shared(parts))
    apart = apart and all(here or name for here, era, name, _ in parts if era) and any(here for here, era, *_ in parts if era)
    for here, era, *_ in parts:
        for _, style in here:
            ask = Ask(list(style.labels), _within(era, lo, hi) if apart and era else None, style.school)
            if not any(a.genres == ask.genres and (a.style == ask.style or not a.style or not ask.style) for a in f.asks):
                f.asks.append(ask)
    if len(f.asks) == 2:
        f.asks = blend(f.asks, words, [(at, n) for at, n, _ in chosen], listed, apart)
    beside = [[g for g in style.labels if g not in PLAYED] for at, _, style in sounds if at in described]
    beside = [labels for labels in beside if labels]
    if len(f.asks) == len(beside) == 1 and not set(beside[0]) & set(f.asks[0].genres):
        f.asks = [tinged(f.asks[0], Ask(beside[0]), words)]
    if eras and not apart:
        lo, hi = _within((min(a for a, _ in eras), max(b for _, b in eras)), lo, hi)
    elif recent and not eras and not any(ask.style and schools()[ask.style].years for ask in f.asks):
        lo, hi = _within(recent, lo, hi)
    if recent and recent != ever() and (sound := flavor(text)):
        if not f.asks:
            f.asks.append(Ask(list(sound)))
        elif f.asks[0].genres[0] == "pop" and not f.asks[0].also:
            f.asks[0].also = [sound[0]]
    if (lo, hi) != ever():
        f.era = lo, hi
    return rest


_JOINED = r"(?:(?:and|&|\+|plus|x|meets|alongside|as well as|but also)(?: also)?(?: with)?|(?P<with>with))"
_FEW = r"(?:(?:some|a few|a bit of|a little|lots of|songs (?:by|from)|(?P<other>other|more|similar)) )*"
_TUNES = rf"(?:{MUSIC}|soundtracks?|stuff|jams|covers?)"
_UNTOLD = frozenset("a an the my your his her their our its best top favorite favourite greatest biggest good great nice all any new newer latest own old "
                   "older early late popular famous".split())
_TINGED = re.compile(r"\b(?:an?|vibes?|feel(?:ing)?|edge|influences?|twist|touch|elements|undertones|flavou?r|production|energy|style)\b")


def _beside(text: str, mentions: Sequence[Mention]) -> bool:
    """Whether a sound is asked for next to an artist, not from them: "some Drake and 90s r&b", "jazz and Frank Sinatra"."""
    artists = "".join(chr(MARK + k) for k, m in enumerate(mentions) if m.artist is not None and not (m.title or m.like or m.collection))
    works = "".join(chr((TITLE if m.title else MARK) + k) for k, m in enumerate(mentions) if m.collection)
    if not artists:
        return False
    text, rest = " ".join(text.lower().split()), rf"(?P<rest>[^,.;:!?()→{NAME[1]}-\uebff]{{1,60}}"
    after = re.finditer(rf"[{artists}](?: {_TUNES})?,? {_JOINED} {_FEW}{rest})(?![{artists}])", text)
    before = re.finditer(rf"{rest}?),? {_JOINED} {_FEW}[{artists}]", text)
    return any(_describes(m["rest"], works, bool(m["with"]), bool(m["other"])) for found in (after, before) for m in found)


def _describes(text: str, works: str, played: bool, other: bool) -> bool:
    """Whether words say what songs to play, like "sad piano ballads", and not just "his best songs"."""
    text = re.split(r"\b(?:for|to|while|when|that|which|who|because|at|by|like)\b", text)[0].strip()
    if not text or played and _TINGED.search(text):
        return False
    if any(c in works for c in text) or DECADES.search(text) or _sounds(text):
        return True
    said = re.match(rf"(?P<how>.*?)\b{_TUNES}\b", text)
    return said is not None and not played and (other or not _UNTOLD.issuperset(split(said["how"])))


_OLDER = re.compile(r"\b(?:classic|old school|traditional|vintage|(?:19)?[2-9]0s)\b")


def _shared(parts: list) -> bool:
    """Whether one decade covers a whole list: "90s hip hop and r&b", or "hip hop and r&b from the 90s"."""
    named = [k for k, (here, _, name, _) in enumerate(parts) if here or name]
    k = next(k for k, (_, era, *_) in enumerate(parts) if era)
    here, era, name, gaps = parts[k]
    if len(named) < 2 or not here:
        return True
    others = [style for i, (sounds, *_) in enumerate(parts) if i != k for _, style in sounds]
    if era[0] >= 2000 and any(_OLDER.search(f"{style.school} {style.labels[0]}") for style in others):
        return False
    return k == named[0] and gaps[0] <= here[0][0] or k == named[-1] and gaps[0] > here[-1][0]


def _within(era: Span, lo: int, hi: int) -> Span:
    """The years that meet the limits too. Limits win over years they rule out."""
    first, last = max(era[0], lo), min(era[1], hi)
    return (first, last) if first <= last else era if (lo, hi) == ever() else (lo, hi)


def _languages(f: Facets, words: list[str], sounds: Found) -> None:
    text = " ".join(words)
    said = [x.lower() for m in _IN_LANGUAGE.finditer(text) for x in _ANY_LANGUAGE.findall(m[0])]
    inside = {i for at, n, _ in sounds for i in range(at, at + n)}
    wordless = {at for at, _, style in sounds if _WORDLESS & {a for g in style.labels for a in (g, *vocab.ancestors(g))}}
    for m in _LANGUAGE_SONGS.finditer(text):
        at = len(split(text[:m.start()]))
        if at not in inside and wordless.isdisjoint(range(at, at + len(split(m[0])))):
            said += [x.lower() for x in _ANY_LANGUAGE.findall(m[0])]
    said += [words[at - 1] for at, *_ in sounds if at and at not in wordless and at - 1 not in inside and words[at - 1] in LANGUAGES]
    f.languages = list(dict.fromkeys(LANGUAGES[x] for x in said))
    f.avoid_languages = [LANGUAGES[x.lower()] for x in _NOT_LANGUAGE.findall(text)]
    f.languages = [x for x in f.languages if x not in f.avoid_languages]
    if not f.languages and not f.avoid_languages and len(f.asks) == 1:
        ask = f.asks[0]
        f.languages = [_STYLE_LANGUAGE[g] for g in ask.genres[:1] if g in _STYLE_LANGUAGE]
        if ask.also == ["latin"] and "latin" not in {a for g in ask.genres for a in (g, *vocab.ancestors(g))}:
            f.languages = ["en"]


def _scenes(f: Facets, words: list[str], sounds: Set[int], subject: Set[int]) -> None:
    """Moods and situations. Descriptions ("sad", "upbeat") decide the energy before settings do."""
    genres = {a for ask in f.asks for g in ask.genres for a in (g, *vocab.ancestors(g))}
    text = [GAP if i in sounds and w not in _KEEP_MOOD else w for i, w in enumerate(words)]
    found, rest = phrases().find(" ".join(text))
    if subject:
        first = min(subject)
        named = [(first + at, first + at + n) for at, n, _ in subject_names().find(" ".join(words[first:max(subject) + 1]))[0]]
        found = [hit for hit in found if not any(a <= hit[0] and hit[0] + hit[1] <= b and hit[1] < b - a for a, b in named)]
    if len(found) > 1 or genres:
        found = [hit for hit in found if hit[2] is not phrases().names[_UNLESS_MORE]]
    direct, setting, told = [], [], []
    implied: dict[str, float] = {}
    for s in scenes(text, found, genres, subject):
        at, cues, phrase = s.at, s.phrase.cues, s.phrase
        for weight, cue in zip((1.0, 0.6, 0.4), cues, strict=False):
            if cue not in s.dropped:
                f.cues[cue] = max(f.cues.get(cue, 0), s.mood * weight * (1.0 if s.n > 1 else 0.9))
        company = [w for w in text[max(0, at - 2):at] if w not in ("my", "the", "some", "our", "a")][-1:] == ["with"]
        for weight, topic in zip((0.9, 0.75, 0.6), () if company else phrase.topics, strict=False):
            implied[topic] = max(implied.get(topic, 0), s.mood * weight * (0.5 if cues[0] in s.dropped else 1.0))
        for weight, moment in zip((1.0, 0.8), phrase.moments if s.moment else (), strict=False):
            f.moments[moment] = max(f.moments.get(moment, 0), s.moment * weight)
        if s.told:
            told.append(phrase.energy or vocab.CUES[cues[0]].energy)
        elif s.sets_energy and s.mood == 1:
            (direct if cues[0] in vocab.DESCRIPTIVE else setting).append(phrase.energy or vocab.CUES[cues[0]].energy)
    if not f.topics and not f.about:
        _topic_songs(f, rest, ["song" if i in sounds else w for i, w in enumerate(words)])
    if not f.topics and not f.about:
        for cue, weight in f.cues.items():
            for topic, x in vocab.CUE_TOPICS.get(cue, {}).items():
                implied[topic] = max(implied.get(topic, 0), 0.7 * x * weight)
        f.topics = {t: round(w, 2) for t, w in implied.items()}
    if not f.arc and not f.energy:
        f.energy = next(filter(None, (_meet([s for s in spans if s]) for spans in (direct, setting, told))), None)
    unread = [w for i, w in enumerate(rest) if i not in subject and w.isalpha() and w.isascii() and len(w) > 2]
    f.words = [w for w in unread if w not in STOP and w not in LANGUAGES and w not in _MEASURES][:8]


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
    m = _ABOUT.search(text) if holds(text, ("about",)) else None
    if not m:
        return frozenset()
    end = max(m.end(1), subject_end(text, m.start(1)))
    while (n := _LISTED.match(text, end)) and n[1] in subject_names():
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
    found, words = subject_names().find(text)
    asked, known = split(text), {}
    for at, n, topic in found:
        said, own = asked[at:at + n], split(topic.removeprefix("the "))
        itself = len(said) == len(own) and all(roots(a) & roots(b) for a, b in zip(said, own, strict=True))
        side = topics()[topic].broad and not itself and not STOP.issuperset(said)
        if side:
            words[at:at + n] = said
        known[topic] = max(known.get(topic, 0), 0.8 if side else 1.0)
    return known, [w for w in words if w.isalnum() and w not in STOP][:4]


def _topic_songs(f: Facets, left: list[str], words: list[str]) -> None:
    """"War songs", "queer pop" and "songs with a money theme" ask for a subject as "songs about war" does."""
    for at, n, topic in topic_names().find(" ".join(left))[0]:
        if topics()[topic].subjects.get("music", 0) > .6 or left[at] in COUNTS or STOP.issuperset(left[at:at + n]) or not _SONGS.intersection(words[at + n:at + n + 1]):
            continue
        f.topics, f.about = _subjects(" ".join(left[at:at + n]))
        left[at:at + n] = [GAP] * n
        return


def _refuse(f: Facets, text: str, wanted: str) -> None:
    """Note what a stretch of text leaves out. A voice or a kind of recording leaves its opposite."""
    degree = _TOO.match(text)
    said = {root for word in split(wanted) for root in roots(word)}
    asked = {cue for cue, weight in f.cues.items() if weight >= .9}
    sounds_asked = {g for ask in f.asks for g in ask.genres[:1]}
    if m := re.search(r"\babout\s+(.+)", text, re.I):
        found, rest = subject_names().find(m[1])
        f.avoid_topics += [topic for *_, topic in found]
        f.avoid_about += [w for w in rest if w.isalnum() and w not in STOP][:4]
        return
    text = re.sub(r"^\s*the\s+", " ", text, flags=re.I)
    text = _ALTERED.sub(blank, re.sub(rf"\bclean(?=\s+(?:versions?|edits?|lyrics|{MUSIC}))", blank, text, flags=re.I))
    if _SWEARING.search(text):
        f.clean, text = True, _SWEARING.sub(blank, text)
    for pattern, voice in ((_FEMALE, "m"), (_MALE, "f"), (_INSTRUMENTAL, "v"), (_SUNG, "i")):
        if voice == "i" and re.search(r"\brap(?:s|ping)?\b", wanted, re.I):
            break
        people = "wom[ae]n|girls|ladies|females?" if voice == "m" else "m[ae]n|guys|boys|dudes|males?"
        if pattern.search(text) or voice in "mf" and re.fullmatch(rf"\W*(?:(?:more|any|the)\s+)*(?:{people})\W*", text, re.I):
            text = pattern.sub(blank, text)
            if voice != "i" or not f.clean and all(w in STOP or w in SKIP or w in _FILLER or not w.isalnum() for w in split(text)):
                f.vocals = voice
            break
    text = _CLUB_REMIX.sub(r"\1", text)
    for take, pattern in (*_TAKES.items(), ("live", re.compile(r"\blive\b", re.I)), ("acoustic", _ACOUSTIC), ("collab", _GUESTS)):
        if pattern.search(text):
            f.avoid_takes.append(take)
            text = pattern.sub(blank, text)
    if _DRUMS.search(text) and not _LOUD.search(text):
        f.avoid_takes.append("drums")
        text = _DRUMS.sub(blank, text)
    if _DEEP.search(text) or _FAMOUS.search(text):
        f.popularity = 1 if _DEEP.search(text) else -1
        text = _FAMOUS.sub(blank, _DEEP.sub(blank, text))
    if _BALLADS.search(text):
        f.avoid_cues.append("ballad")
        text = _BALLADS.sub(blank, text)
    spans, sounds, text = named(text)
    if not spans and not sounds and not _sounds(text):
        span, text = period(text, ())
        if (age := _AGE.fullmatch(text)) and not re.search(NAME, text):
            span, text = (1900, 1999) if age[1].lower() in ("old", "vintage") else (ever()[1] - 6, ever()[1]), ""
        spans = [span] if span else []
    if spans:
        text = re.sub(r"\bc[oa]me out\b", blank, text)
    f.avoid_eras += [x for x in spans or sounds if not (degree and x == f.era)]
    words = split(text)
    for at, n, style in _sounds(text):
        if not spans and not sounds and not (degree and style.labels[0] in sounds_asked):
            name = " ".join(words[at:at + n])
            _refuse_style(f, name, style)
            for ask in () if any(name in vocab.ancestors(g) for g in vocab.GENRES) else f.asks:
                both = split(f"{name} {ask.style or ask.genres[0]}")
                hit = styles().at(both, 0)
                if hit and hit[0] == len(both) and hit[1].school and hit[1].school not in {*vocab.GENRES, ask.style}:
                    f.avoid_styles.append(hit[1].school)
        words[at:at + n] = [GAP] * n if not LANGUAGES.keys() & set(words[at:at + n]) or n > 1 else words[at:at + n]
    f.avoid_languages += [LANGUAGES[w] for w in words if w in LANGUAGES]
    rest = " ".join(words)
    f.avoid_topics += [topic for at, n, topic in topic_names().find(rest)[0] if _SONGS.intersection(words[at + n:at + n + 1])]
    cues = [(cue, name) for name, cue in _QUIET.items() if re.search(rf"\b{name}\b", rest)]
    cues += [(phrase.cues[0], " ".join(words[at:at + n])) for at, n, phrase in phrases().find(rest)[0]]
    f.avoid_cues += [cue for cue, name in cues
                     if cue not in asked or not degree and (cue.startswith(name) or any(not said.isdisjoint(roots(word)) for word in split(name)))]


def _refuse_style(f: Facets, name: str, style: Style) -> None:
    """Leave out the sound named, not the related ones that help to find it: "no disco" keeps the funk."""
    first, *others = style.labels
    if style.school and not {name, style.school} & set(vocab.GENRES):
        f.avoid_styles.append(style.school)
        return
    f.avoid_genres.append(first)
    if name not in vocab.GENRES:
        family = vocab.ancestors(first)
        f.avoid_genres += [x for x in others if family & vocab.ancestors(x) and x not in family and first not in vocab.ancestors(x)]


_LIVELY = frozenset(("energetic", "hype", "party", "danceable", "aggressive"))
_AWAKE = "staying awake at night"
_STILL = frozenset(("mellow", "calm", "soft", "sleep", "atmospheric"))


def _settle(f: Facets) -> None:
    """Drop what is refused from what is asked for: "pop but no dance pop", "Korean music but no K-pop"."""
    for name in ("avoid_genres", "avoid_cues", "avoid_topics", "avoid_about", "avoid_languages", "avoid_eras", "avoid_takes", "avoid_styles"):
        setattr(f, name, list(dict.fromkeys(getattr(f, name))))
    if f.era and any(a <= f.era[0] and f.era[1] <= b for a, b in f.avoid_eras):
        f.era = None
    if "ballad" in f.avoid_cues:
        for ask in f.asks:
            if all("ballad" in g for g in ask.genres):
                ask.genres, ask.style = [{"latin ballad": "latin pop", "k-pop ballads": "k-pop"}.get(ask.genres[0], "pop")], ""
    for ask in list(f.asks):
        kept = [g for g in ask.genres if g not in f.avoid_genres]
        ask.also = [g for g in ask.also if g not in f.avoid_genres]
        if kept:
            ask.genres = kept
        elif f.languages:
            f.asks.remove(ask)
        else:
            f.avoid_genres = [g for g in f.avoid_genres if g not in ask.genres]
    if "christmas" in f.topics and "holiday" not in f.avoid_cues:
        f.asks = festive(f.asks)
    f.genres = list(dict.fromkeys(g for ask in f.asks for g in ask.genres))
    f.cues = {k: w for k, w in f.cues.items() if k not in f.avoid_cues}
    for told, other in (_LIVELY, _STILL), (_STILL, _LIVELY):
        if any(f.cues.get(k, 0) >= 0.9 for k in told) and not any(f.cues.get(k, 0) >= 0.9 for k in other):
            f.cues = {k: w for k, w in f.cues.items() if k not in other}
    f.moments = {k: w for k, w in f.moments.items() if moments()[k][0] not in f.avoid_cues}
    if _AWAKE in f.moments:
        f.moments = {_AWAKE: 1.0}
    f.topics = {k: w for k, w in f.topics.items() if k not in f.avoid_topics}
    f.languages = [x for x in f.languages if x not in f.avoid_languages]
