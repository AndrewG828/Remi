"""Find artists and songs mentioned in a request, using the bundled atlas instead of the network."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Container, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from . import vocab
from .atlas import Atlas
from .spelling import one_off
from .wording import SKIP, STOP, explained, phrases, roots, split, styles, topic_names

MARK, TITLE = 0xE000, 0xEC00  # private-use characters stand in for names and songs, so their words can't be read as instructions
_LETTERS = str.maketrans({"ø": "o", "æ": "ae", "ß": "ss", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "œ": "oe", "ı": "i",
                          "$": "s", "’": "'", "‘": "'", "ʼ": "'"})
_WORD = re.compile(r"[^\W_]+|&")
_SPELLED = re.compile(r"[.'’]")  # a title with one may be typed in another way
_EXTRA = re.compile(r"\s*[\[(](?:feat(?:uring)?|ft|with|from|prod)\b[^\])]*[\])]|"
                    r"\s+-\s+(?:(?:19|20)\d\d\s+)?(?:remaster(?:ed)?|single version|radio edit).*$|"
                    r"\s*[\[(][^\])]*(?:remaster(?:ed)?|version|edit|mix)\b[^\])]*[\])]", re.I)
# Words that introduce a name, and words that may follow one at the start of a request.
_BEFORE = re.compile(r"(?:\b(?:like|by|from|of|and|or|with|without|to|plus|skip|except|avoid|out|no|not|some|more|my|x|vs|both|half|mix|"
                     r"featuring|feat|include|including|than|love|early|late|old|new|classic|minus|between|especially|as|play|if)|[,&+/(:;\"-])\s*$", re.I)
_AFTER = re.compile(r"^\s*(?:for|songs?|tracks?|music|type|vibes?|and|or|x|when|while|on|during|but|mix|playlist|radio|deep|hits|style|with|to|in|at|"
                    r"albums?|era|ballads?|bangers|meets?|only|without|if|after|before|as|that|who|from|covers?|because|greatest|best|biggest|top|"
                    r"classics|discography|essentials)\b|^\s*(?:[,&+/):;.!?-]|$)", re.I)
_MUSIC = (r"(?:songs?|tracks?|tunes?|music|playlists?|mix|hits|albums?|bangers|ballads|classics|anthems|vibes?|stuff|anything|everything|something|"
          r"nothing|ones?|cuts?|jams|grooves|beats?|b[- ]?sides?|versions?|recordings?|demos?|duets?|collab(?:oration)?s?|features?|covers?|"
          r"remix(?:es)?|instrumentals?|verses?|solos?|works?|pieces?)")
_BESIDE = (r"(?:go(?:es)?|going|mix(?:es)?|blends?|pairs?|fits?|works?|sits?)\s+(?:(?:really|so|very)\s+)?(?:well|nicely|good|great|perfectly)\s+"
           r"(?:with|into|after|before|alongside|next to)|(?:play|come|go|mix|transition|segue)\s+(?:right\s+)?(?:after|next to|out of|into)")
_BESIDES = re.compile(rf"\b{_BESIDE}\s+$", re.I)
_CUE = re.compile(rf"\b(?:{_BESIDE}|" r"(?<!would )(?<!'d )(?<!’d )like|similar to|vein of|style of|spirit of|vibes? (?:of|as)|(?:feel|sound|energy|mood|vibe) (?:as|of|to)|close to|as good as|"
                  r"reminds? me of|love|loved|similar (?:songs?|tracks?|music) (?:to|as)|goes (?:well )?with|based on|inspired by|along the lines of|same (?:\w+ )?as|(?:into|obsessed with)|"
                  r"if i like|built around|start(?:ing)? (?:from|with)|play|hear(?:ing)?)\s+$", re.I)
_LIKE = re.compile(rf"\b(?:{_BESIDE}|" r"(?<!would )(?<!'d )(?<!’d )like|than|similar to|close to|vein of|style of|spirit of|sounds? of|reminds? me of|inspired by|influenced by|fans? of|along the lines of|"
                   r"(?:vibes?|feel|energy|mood) (?:of|as)|(?:same|as) \w+ as|if (?:i|you) (?:like|love))\s+(?:(?:early|late|old|new|classic|the|some|more|90s|80s)\s+)*$", re.I)
_BY = re.compile(r"\s+by\s+$", re.I)
_MORE = re.compile(r"\b(?:and|or|&|\+) (?:(?:other|more) )?(?:similar|such|the like|others like (?:it|them))\b|\b(?:something|anything) similar\b(?! to)|"
                   r"\b(?:more|others?|something|stuff|artists?|songs?|music) (?:like|similar to) (?:that|this|them|these|those)\b", re.I)
_MINE = re.compile(r"\b(?:the|a|an|my|our|your|his|her|their|this|find(?:ing)?|reach(?:ing)?)\s+$", re.I)  # "back to the future"
_PLACE = re.compile(r"\b(?:in|through|across|around|near|into|leaving|visiting|throughout|"
                    r"(?<!listen )(?<!listening )(?<!similar )(?<!close )(?<!next )to)\s+$", re.I)  # "a drive through Texas"
# What makes an everyday word a name, besides its capital: who made a song, where a request puts its artists,
# "queen songs", or "the band queen".
_CREDITED = re.compile(r"(?<!\bfeel )(?<!\bfeels )(?<!\bfeeling )(?<!\bfelt )(?<!\blook )(?<!\blooks )(?<!\bstop )(?<!\bdrop )(?<!\bswing )(?<!\bcome )"
                       r"\b(?:by|like|featuring|feat\.?)\s+(the\s+)?$", re.I)
_SONGS_FROM = re.compile(r"\b(?:songs?|music|tracks?|hits|ballads|bangers|stuff|something|anything|nothing) from\s+$", re.I)
_COUNTED = re.compile(r"\s+(?:songs|tracks|type|vibes|feel|style|albums|discography|deep cuts|greatest hits|hits|bangers|ballads|b[- ]sides|best|classics|"
                      r"essentials)\b", re.I)
_THE_BAND = re.compile(r"\b(?:band|singer|rapper|group|artist)\s+(?:is\s+)?$", re.I)
_LOVED = re.compile(r"\bi (?:really |just )?(?:love|like)\s+$|\b(?:he|she|who|dad|mom|mum|brother|sister|husband|wife|son|daughter|boyfriend|girlfriend|friend) "
                    r"(?:really |just )?(?:loves|likes)\s+$", re.I)
_ASKED = re.compile(r"(?:^|[.!?\n]\s*|\b(?:some|more|classic|early|late|old(?: school)?|(?:best|hits|songs|music|lots) of|just|only|mostly|play|want|need|hear|"
                    r"listen(?:ing)? to|(?:give|play|get) me|put on|mood for|(?:19|20)?\d0'?s)\s+)$", re.I)
_EARLY = re.compile(r"\b(?:early|late)\s+$", re.I)
_PLAY = re.compile(r"\b(?:play|hear|listen(?:ing)? to)\s+$", re.I)
_PLAY_SOME = re.compile(r"\b(?:play|give me|put on)\s+(?:(?:me|some)\s+)*$", re.I)
_GOES_ON = re.compile(r"\s*(?:[.!?]*$|(?:for|while|when|during|but|without|minus|please|songs?|tracks?|ballads?|hits|classics|deep cuts|fans?|"
                      r"playlist|mix|the (?:band|singer|rapper|group))\b)", re.I)
# "Queen workout" and "the killers 80s", for names said in full. Not "pink party".
_GOES_WITH = re.compile(r"\s+(?:(?:19|20)?\d0'?s|workouts?|gym|road ?trips?|run(?:ning)?|driv(?:e|ing)|study(?:ing)?|live|acoustic|unplugged|karaoke|music|albums?|"
                        r"only|in the car)\b", re.I)
_SOME_SONGS = re.compile(r"\s+(?!(?:of|in|to|on|is|the|and)\b)(\w+)\s+(?:songs|tracks|music|ballads)\b", re.I)
_CAPITAL_BEFORE = re.compile(r"(?:^|\s)(?!(?:The|And|Like|By|For|With|Or|Play|Some|More|Need|Give|Songs?|Music|Mix|If|I|Want|Something|Anything|"
                             r"Stuff|Tracks?)\b)[A-Z][\w'.-]*\s$")
_CAPITAL_AFTER = re.compile(r"\s(?!(?:The|And|For|Or|With|Songs?|Mix|I)\b)[A-Z][a-z]")
_JOINED = re.compile(r"\s*(?:[,&+/x]|and|or|vs\.?|meets?|,\s*and)\s*", re.I)
_KNOWN = 1_200_000  # fans. "Queen for the gym" means a band this well known, and "rush for the exit" doesn't.
_FAMOUS = 1_500_000
_LITTLE_KNOWN = 100_000  # not enough for "birthday party" or "after school" to mean the band
_HEARD_OF = 500_000  # enough where only a name fits: "play some journey", "rush covers"
_CURE_FOR = re.compile(r"(?:the\s+)?cure\s+for\s+(?!(?:(?:the|a|an|my)\s+)?(?:gym|workout|road|drive|driving|party|run|running|study\w*|night|day|rainy|dinner|car)\b)", re.I)
_TOLD = frozenset("famous known popular obscure funky danceable".split())
_MEANS_A_KIND = frozenset("nice little big whole full guys girls ladies women men female male energy time times day days".split())
_VAGUE = frozenset("""my your her his our the this that these those all some good bad old new about with without i we be me its love summer
christmas""".split())  # don't start a title that is typed without capitals
_NOT_FROM = frozenset("weekend europe future space game magic telephone train rose twice".split())
_DIGITS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
           "twelve": "12", "twenty": "20", "thirty": "30", "fifty": "50"}
# First names that are somebody the listener knows.
_KIN = re.compile(r"\b(?:(?:friend|bestie|buddy|boyfriend|girlfriend|bf|gf|husband|wife|partner|fianc[eé]e?|(?:grand|step|god)?(?:son|daughter)|baby|kid|toddler|brother|sister|"
                  r"niece|nephew|cousin|aunt|uncle|grandma|grandpa|nana|dog|puppy|cat|kitten|horse|pony|parrot|hamster|rabbit|bunny|goldfish|turtle|boss|trainer|teacher|"
                  r"roommate|flatmate|coworker|colleague|neighbou?r)(?: is)?(?: named| called)?,?|mr\.?|mrs\.?|ms\.?|missing)\s+$", re.I)
# "His name is Ozzy", "a greyhound named Billie", "I'm Michelle", and "me and Dylan are driving".
_CALLED = re.compile(r"(?<!band )(?<!artist )(?<!singer )(?<!rapper )(?<!group )(?<!duo )(?<!song )(?<!album )(?<!guy )\b(?:named|called|name(?:['’]s| is))\s+$", re.I)
_I_AM = re.compile(r"(?:^|[.!?\n]\s*|\b(?:hi|hey|hello)\b[^.!?\n]{0,12}?)(?:i am|i['’]?m|this is|it['’]s)\s+$", re.I)
_ME_AND = re.compile(r"(?:^|[.!?,;\n]\s*)(?:me|my \w+|i)\s+and\s+$", re.I)
_AND_I = re.compile(r"\s+and\s+(?:i|me)\s+(?:are|were|have|had|got|just|will|went|go|drive|always|both|can)\b", re.I)
_TOGETHER = re.compile(r"\s+(?:are|were|have|had|got|just|will|went|go|drive|always|both|can|like|love|want|need)\b", re.I)
_FOR = re.compile(r"(?<!mood )(?<!looking )(?<!ready )(?<!time )(?<!fans )\bfor\s+$", re.I)
_OCCASION = re.compile(r"[\s.!?]*$|\s+(?:\w+ )?(?:birthday|party|wedding|shower|retirement|graduation|bedtime|nap|to (?:sleep|dance|relax|study))\b", re.I)
# "My Drake playlist" and "the Beyoncé concert" aren't somebody called Drake.
_SHOW = re.compile(r"(?:['’]s?)?\s+(?:[\w&'’-]+\s+){0,2}?(?:playlists?|mix(?:tape)?|party|concert|show|gig|tour|phase|era|songs?|tracks?|night|"
                   r"evening|fans?|records?|albums?|vinyls?|posters?|(?:cover|tribute)\s+(?:bands?|acts?))\b", re.I)
_STYLED = re.compile(r"[\s-]+(?:inspired|influenced|coded|adjacent|esque|styled?|core|flavou?red|sounding|feel)\b(?! by)|-(?:like|ish)\b", re.I)
_MANNER = re.compile(r"[\s-]+(?:type|vibes?|energy)\b", re.I)  # of two names or more: "Drake and SZA vibes"
_THE = re.compile(r"\bthe\s+$", re.I)
_A = re.compile(r"\b(?:an?|some)\s+$", re.I)
_LABEL = re.compile(r"\s*:")  # "Yes: indie folk"
_IDIOM = re.compile(r"\b(?:(?:travel|go|went|gone|com|came|cross|get|got|commut|arriv)\w*\b[^.;!?\n]*\bby train|"
                    r"(?:know|knew|learn|sing|sang|play|memori|recit)\w*\b[^.;!?\n]*\bby heart|"
                    r"(?:stopped|pulled over|arrested|caught|chased|fined|escorted)\b[^.;!?\n]*\bby (?:the )?police|"
                    r"\bby (?-i:the) (?-i:ocean|sea|lake|river|pool|fire|fireplace|beach|water|bay|shore|creek|campfire|window|church|sea ?side|dozen)|"
                    r"(?:scared|frightened|terrified|spooked|woken|awake|startled|struck|hit) (?:up )?by (?:the )?\w+)$", re.I)
_YOUTH_GROUP = re.compile(r"\b(?:my|our|the|a|church|parish|school)\s+(?:\w+\s+)?youth group$")
_PLURAL = re.compile(r"[^\Wsiu]s$", re.I)
_ESQUE = re.compile(r"([a-z]{3,}?)-?esque")
_REFUSED = re.compile(r"\b(?:no|without|except(?: for)?|minus|skip|avoid|not)\s+(?:the\s+)?$", re.I)
_DISLIKED = re.compile(r"\b(?:(?:any|every)(?:thing|one) but|other than|besides|hates?|(?:can'?t|cannot) stand|(?:sick|tired|bored) of|enough(?: of)?)\s+(?:the\s+)?$", re.I)
_ENDS = re.compile(r"\s*(?:$|[,.;:!?\n]|(?:please|pls|thanks|and|or|but|just|for|in|no|not|without|at all)\b)", re.I)
_PROPER = re.compile(r"\s+(?!(?:The|And|For|Or|With|Songs?|Mix|I|But|When|In|On|At|To|From|Type|Vibes?)\b)[A-Z][a-z]")
_NEXT = re.compile(r"\s*(?:,\s*(?:(?:and|or)\b)?|[&+/]|\b(?:and|or|plus)\b)\s*"
                   r"(?!(?:i|we)\s+(?:don['’]?t|can['’]?t|do not|cannot|hate|never|love|like)\s+(?:like\s+|love\s+|stand\s+|want\s+)?(?:the\s+)?\w)", re.I)
_QUOTED = re.compile(r"[\"“]([^\"“”]{2,80})[\"”]")
_COMPARED = re.compile("(?:" + _CUE.pattern.replace("$", "") + r")((?:(?:(?:mr|mrs|ms|dr|st|jr|vs)\.|[^\s.;!?\"“”]+)\s*){1,9})", re.I)
# "Songs they play in the club" and "I love my best friend" don't name songs. "Play In the End" does.
_NOT_COMPARED = re.compile(r"\S\s+(?:[Pp]lay|[Hh]ear(?:ing)?|[Ll]oved?)\s+\0(?:my|in|on|at|for|to|when|while|during|all)\b|\blike\s+\0no (?:one|other)\b")
_REFUSING = re.compile(r"\b(?:no|not(?! in the mood)|without|except(?: for)?|excluding|minus|skip|avoid|besides|leave out|(?:other|apart|aside) (?:than|from)|(?:any|every)thing but|"
                       r"(?:don'?t|never|stop|quit) play(?:ing)?|(?:sick|tired) of(?: hearing)?|hate)\s+(?:the song\s+)?", re.I)
_SONGS_LIKE = re.compile(rf"(?:^|\b(?:{_MUSIC}|something|anything|stuff|more)\s+)(?:like|similar to)\s+$", re.I)
_FEELS = re.compile(r"\bfeel(?:s|ing)?\s+like\s+$", re.I)
_TITLE_ENDS = re.compile(r"\s*(?:$|[,.;:!?\n)]|(?:and|or|but|for|with|by|except|please)\b)", re.I)
_REFUSED_END = re.compile(r"\s*(?:$|[,.;:!?\n)]|(?:please|and|or|but|for|in|pls|again|no|not|at|on|because)\b)", re.I)
# "Beatles covers", "punk covers of Taylor Swift", "jazz versions of the Beatles" and "Bob Dylan songs by other artists".
_COVERS_OF = re.compile(r"\b(?:cover(?:s|ed)?(?: versions?| songs?)?|(?<!live )(?<!studio )(?<!original )(?<!album )(?<!acoustic )(?<!remix )(?<!extended )(?<!clean )(?<!explicit )(?<!radio )(?<!up )"
                        r"(?:versions|renditions)|"
                        r"tributes?)\s+(?:of|to)\s+(?:(?:songs?|music|hits)\s+by\s+)?(?:the\s+)?$", re.I)
_OTHERS = r"by\s+(?:others\b|someone else\b|(?:other|different|various)\s+(?:artists|people|bands|singers|musicians)\b)"
_COVERED = re.compile(rf"(?:['’]s?)?(?:\s+songs?)?\s+cover(?:s\b(?! of\b)|\s+(?:songs|versions)\b|(?:s|ed)?\s+{_OTHERS})|"
                      rf"(?:['’]s?)?\s+(?:songs|hits|music|classics|tunes)\s+(?:\w+\s+)?{_OTHERS}|,?\s+(?:but\s+)?(?:sung|performed|played|done)\s+{_OTHERS}", re.I)
# "Early Coldplay", "new songs by Taylor Swift" and "Drake's old stuff" are about years of their own.
_WORKS = r"(?:songs?|stuff|albums?|hits|music|tracks?|work|singles|material)"
_EARLY_ON = r"(?P<early>early|old(?:er)?(?:[\s-]school)?)"
_LATE_ON = r"(?P<late>late|later|new|newer|modern)|(?P<latest>latest|newest|recent)"
_ON = rf"(?:the\s+)?(?:{_EARLY_ON}|{_LATE_ON})\s+"
_YEARS_BEFORE = re.compile(rf"(?<!\bget )(?<!\bgets )(?<!\bgetting )(?<!\bmy )(?<!\bthe )\b{_ON}(?:(?:{_WORKS}|years|days|era)\s+(?:by|of|from)\s+)?(?:the\s+)?$", re.I)
_YEARS_AFTER = re.compile(rf"(?:['’]s?)?,?\s+(?:but\s+)?(?:(?:just|only|mostly)\s+)*(?:(?:his|her|their)\s+)?{_ON}(?:{_WORKS}|years)\b", re.I)
_OWN_PART = re.compile(rf"\W*(?:(?:only|just|more|mostly|play|his|her|their|some)\s+)*{_ON}{_WORKS}(?:\s+(?:only|instead|please))*\W*", re.I)
_FIRST_ONES = re.compile(r"\b(?:the\s+)?first\s+(?:(?:\d|two|three|few|couple)\s+(?:of\s+)?)?$", re.I)
_BOTH = re.compile(r"\b(?:early|old|late|new)(?:er)?\s*(?:and|or|&|\+|,)\s*$", re.I)
_DIED = re.compile(r"\bthe\s+late\s+$", re.I)
_NEXT_ONE = re.compile(r"\b(?:who(?:['’]?s| is)\s+the\s+(?:new|next)|the\s+next)\s+$", re.I)
_NOT_WORKS = re.compile(r"\s+(?:fans?|concerts?|shows?|gigs?|tours?|tickets?|playlists?|party|shirts?|vinyls?)\b", re.I)
_ALONE = re.compile(r"\s*(.{2,60}?)(?:\s+(?:vibes?|energy|type (?:songs?|beats?|music|vibes?)|style songs?)\b.*|[\s.!?]*)$", re.I | re.S)
_FIRST_NAMED = re.compile(r"\s*(\S+\s.{2,50}?)\s+(?:for|but|and (?:other|similar|more))\s", re.I)  # "Hotel California for the car"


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
    kept: bool = False  # its words say something more: "prom" is also a mood
    covered: bool = False  # their songs by others: "Beatles covers"
    part: str = ""  # "early", "late" or "latest" years of theirs: "early Coldplay"
    credited: bool = False  # whose song it is was said: "Hello by Adele"


def fold(text: str) -> tuple[str, list[int]]:
    """Accent- and case-insensitive text with a map back to the original offsets."""
    if text.isascii():
        return text.lower().replace("$", "s"), list(range(len(text)))
    out, where = [], []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKD", ch.casefold()):
            if not unicodedata.combining(c):
                for x in c.translate(_LETTERS):
                    out.append(x)
                    where.append(i)
    return "".join(out), where


def tokens(text: str) -> tuple[str, ...]:
    text = _EXTRA.sub("", text) or text
    text = text.lower().replace("$", "s") if text.isascii() else fold(text)[0]  # the same without the map
    text = text.replace("'", "")
    if "!" in text:
        text = re.sub(r"(?<=\w)!(?=\w)", "i", text)  # P!nk
    return tuple("and" if t == "&" else t for t in _WORD.findall(text))


@dataclass
class Found:
    """Words that are an artist's name, though they may mean something else here."""

    first: int  # position of the first word, and of the word after the last
    last: int
    start: int  # the same in letters
    end: int
    artist: int
    sure: bool | None  # None: only after "by" or "like"


class Names:
    """Lookup tables over an atlas. Build once and reuse.

    `ordinary` says whether words describe music, so "party rap by X" isn't taken for a song title.
    """

    def __init__(self, atlas: Atlas, ordinary: Callable[[str], bool] = explained):
        self.atlas = atlas
        self.ordinary = lru_cache(maxsize=20_000)(ordinary)
        self.names: dict[tuple[str, ...], tuple[int, bool]] = {}  # tokens -> (artist, also an everyday word)
        ranked = sorted(range(len(atlas.artists)), key=lambda j: -atlas.artists[j].fans)
        for j in ranked:
            a = atlas.artists[j]
            self._add(tokens(a.name), j, "w" in a.common or a.fans < _LITTLE_KNOWN and _is_listed(a.name))
        for j in ranked:
            a = atlas.artists[j]
            for alias in a.aka:
                key = tokens(alias)
                other = self.names.get(key)
                if other and atlas.artists[other[0]].fans * 10 < a.fans:  # "Sabrina" isn't the 80s singer
                    del self.names[key]
                self._add(key, j, alias in a.everyday)
            words = tokens(a.name)
            if words[:1] == ("the",) and {*words} != {"the"}:
                everyday = a.fans < _LITTLE_KNOWN and self.ordinary(" ".join(words[1:]))
                self._add(words[1:], j, "t" in a.common or "w" in a.common or everyday)
        for key, (j, common) in list(self.names.items()):  # "9 inch nails" and "three doors down"
            for numbers in (_DIGITS, {digit: word for word, digit in _DIGITS.items()}):
                self._add(tuple(numbers.get(w, w) for w in key), j, common or len(key) < 3 or "years" in key)
        self.longest = max(map(len, self.names), default=0)
        self.surnames = {key[-1] for key in self.names if len(key) == 2}
        self.near: dict[str, set[tuple[str, ...]]] = defaultdict(set)  # famous names, whole and without one letter
        for key, (j, common) in self.names.items():
            if atlas.artists[j].fans > 250_000 and len("".join(key)) >= 6 and not common:
                for spelled in _without_one("".join(key)):
                    self.near[spelled].add(key)

        self.keys = [tokens(title) for title in atlas.titles]
        self.titles: dict[tuple[str, ...], int] = {}  # the best-known recording of each title, live takes and remixes last
        fans = np.minimum(atlas.fans, _FAMOUS)  # beyond this, more of them don't make a song better known
        noted = np.array([len(bare(title)) < len(key) for title, key in zip(atlas.titles, self.keys, strict=True)], dtype=bool)
        known = atlas.pop + 0.12 * np.log10(fans + 1) - atlas.alternate * np.where(noted | atlas.holiday, 0.5, 0.24)
        ranked = np.argsort(-known, kind="stable").tolist()
        for i in ranked:
            self.titles.setdefault(self.keys[i], i)
        for i in ranked:
            if _SPELLED.search(atlas.titles[i]):
                self.titles.setdefault(_respelled(atlas.titles[i]), i)
        self.songs_of = lru_cache(maxsize=1000)(self._songs_of)
        counts = Counter(w for key in self.keys for w in {*key})
        self.usual = {w for w, n in counts.items() if n > 2}
        self.frequent = {w for w, n in counts.items() if n > 5}

    def _add(self, key: tuple[str, ...], artist: int, common: bool) -> None:
        if key:
            self.names.setdefault(key, (artist, common))

    def find(self, name: str) -> int | None:
        """One artist by exact name, alias or name without "the"."""
        hit = self.names.get(tokens(name))
        return hit[0] if hit else None

    def song(self, title: str, artist: int | None = None) -> int | None:
        key = tokens(title)
        return (self.titles if artist is None else self.songs_of(artist)).get(key)

    def _songs_of(self, artist: int) -> dict[tuple[str, ...], int]:
        """An artist's songs by title, then by the title without what it has in brackets: "Drops of Jupiter (Tell Me)"."""
        out: dict[tuple[str, ...], int] = {}
        songs, alternate, pop = self.atlas.artist_songs(artist).tolist(), self.atlas.alternate, self.atlas.pop
        songs.sort(key=lambda i: (alternate[i], -pop[i]))
        for other in (False, True):  # live takes and remixes only by a title of their own
            for spelled in (self.keys.__getitem__, lambda i: _respelled(self.atlas.titles[i]), lambda i: bare(self.atlas.titles[i])):
                for i in songs:
                    if alternate[i] == other:
                        out.setdefault(spelled(i), i)
        return out

    def _has(self, artist: int, flag: str) -> bool:
        return flag in self.atlas.artists[artist].common

    # ---- artists -----------------------------------------------------------
    def scan(self, prompt: str, asked: Sequence[int] = ()) -> list[Mention]:
        """Every name in a request. `asked` are artists it named before, when this is a change to one."""
        song = self.titles.get(tokens(prompt)) if _REFUSING.search(prompt) and tokens(prompt) not in self.names else None
        if song is not None and self.atlas.pop[song] > .5:
            return [self._song(song, 0, len(prompt))] if self._famous(prompt, song) else []  # "No Air" refuses nothing
        text, where = fold(prompt)
        text = re.sub(r"(?<=\w)!(?=\w)", "i", text)  # P!nk
        words = [(m.start(), m.end(), "and" if m[0] == "&" else m[0]) for m in re.finditer(r"[^\W_]+(?:'[^\W_]+)*|&", text)]
        whole = [w.replace("'", "") for *_, w in words]  # "Destiny's Child" is a name with its 's
        plain = [re.sub(r"'s$", "", w).replace("'", "") for *_, w in words]
        said = prompt.split()
        flat = prompt == prompt.lower() or prompt.isupper()  # capitals say nothing here
        titled = len(said) > 3 and sum(w[:1].isupper() for w in said) > 0.8 * len(said)
        found: list[Found] = []
        i = 0
        while i < len(words):
            for n in range(min(self.longest, len(words) - i), 0, -1):
                hit = self.names.get(tuple(whole[i:i + n])) or self._lookup(plain[i:i + n])
                if hit is None:
                    continue
                artist, common = hit
                f = Found(i, i + n, where[words[i][0]], where[words[i + n - 1][1] - 1] + 1, artist, False)
                f.sure = self._sure(prompt, f, common and "!" not in prompt[f.start:f.end], flat, titled)
                listed = styles().at(plain, i)  # "santa songs" and "chicago house" are sounds
                if listed and listed[0] > n or plain[i:i + n] == ["live"] or common is None:
                    f.sure = None
                found.append(f)
                i += n - 1
                break
            i += 1
        return self._confirm(prompt, words, where, found, asked)

    def _lookup(self, words: list[str]) -> tuple[int, bool | None] | None:
        """The artist these words name, and whether they're also everyday words (None: rather than a name)."""
        hit = self.names.get(tuple(words))
        if hit or len(words) > 4:
            return hit
        if len(words) == 1 and words[0] in STOP:
            return None
        joined = "".join(words)
        if joined.endswith("esque") and (styled := _ESQUE.fullmatch(joined)):  # "beatlesque"
            return next((hit for end in ("", "s", "es", "le", "les") if (hit := self.names.get((styled[1] + end,)))), None)
        if len(words) > 1 and (near := self.names.get((joined,))):  # "cold play"
            if all(w in STOP or w in SKIP for w in words):
                return None  # "i am" and "me and my"
            return near[0], None if self.atlas.artists[near[0]].fans < _KNOWN and not any(map(self._unusual, words)) else True
        return self._misspelled(words, joined)

    def _misspelled(self, words: list[str], joined: str) -> tuple[int, bool] | None:
        """A well-known name with one letter off: "artic monkeys", "led zepplin"."""
        if len(joined) < 6 or words[0] in STOP or words[-1] in STOP or min(len(words[0]), len(words[-1])) < 2:
            return None
        if not any(map(self._unusual, words)):
            return None
        keys = {key for spelled in _without_one(joined) for key in self.near.get(spelled, ())}
        keys = {key for key in keys if key[0][0] == joined[0] and abs(len(key) - len(words)) < 2 and one_off("".join(key), joined)
                and (len(key) == len(words) > 1 or "".join(key).rstrip("s") != joined.rstrip("s"))}  # "cold plays" is no typo
        best = max(keys, key=lambda key: self.atlas.artists[self.names[key][0]].fans, default=None)
        return self.names[best] if best else None

    def _unusual(self, word: str) -> bool:
        """Whether a word is neither in song titles nor one that describes music."""
        return word not in self.usual and not self.ordinary(word)

    def _sure(self, prompt: str, f: Found, common: bool, flat: bool, titled: bool) -> bool:
        """Whether a name means the artist whatever is said around it."""
        before, after = prompt[:f.start], prompt[f.end:]
        name = prompt[f.start:f.end]
        own, size = tokens(self.atlas.artists[f.artist].name), f.last - f.first
        nickname = size < len(own) and tokens(name) != own[1:] and not re.search(r"['’]s$", name)
        if self._has(f.artist, "s") or size == 1 and len(name) <= 2 and (name.islower() or name.isdigit()):
            return False
        if name.islower() and (_YOUTH_GROUP.search(prompt, 0, f.end) or _A.search(before) and not (_AFTER.match(after) or _SHOW.match(after))):
            return False  # "my church youth group", "a red velvet cake"
        mine = _MINE.search(before)
        if not common and mine and size == 1 and _THE.search(before) and _PLURAL.search(name) and _AFTER.match(after):
            return True  # "the ramones"
        if not common:
            if mine and size == 1 and not (_SHOW.match(after) and tokens(name) in self.names):
                return False
            return not (nickname and _PROPER.match(after) or (nickname or size == 1) and _within(prompt, f))
        if flat or titled or _LABEL.match(after) or _CAPITAL_BEFORE.search(before) or _CAPITAL_AFTER.match(after):
            return False
        capital = all(w[:1].isupper() or w[:1].isdigit() for w in re.findall(r"\w+", name) if w not in ("and", "the", "of"))
        # Any sentence starts with a capital, so the first word needs a follower that fits a name.
        first = not before or before.rstrip().endswith((".", "!", "?"))
        if first and size == 1 and (name.lower() in styles() or name.lower() in _HAIL):
            return False  # "Rock for dinner", "Hello, I'm the DJ"
        return bool(capital and (not first or size > 1 or name.isupper() or _AFTER.match(after)) and not (mine or _PLACE.search(before)))

    def _confirm(self, prompt: str, words: list, where: list[int], found: list[Found], asked: Sequence[int]) -> list[Mention]:
        """Decide which everyday words are names after all, and read what each name is credited with."""
        found = [f for f in found if not re.fullmatch(r"\d\d?", prompt[f.start:f.end]) or _ENDS.match(prompt[f.end:])]  # "10 songs" isn't TEN
        for f in found:
            before, after = prompt[:f.start], prompt[f.end:]
            number = re.fullmatch(r"\d\d?", prompt[f.start:f.end])  # "songs like 6 or 7 minutes"
            credited = _CREDITED.search(before)
            if prompt[f.start:f.end] in ("him", "them", "her", "it", "us") or _IDIOM.search(prompt, 0, f.end) or credited and credited[1] and not _PLURAL.search(prompt[f.start:f.end]):
                credited = None  # "by the end", "produced by Kanye but not by him"
            if not f.sure and not number and credited and _AFTER.match(after):
                f.sure = True
            elif not f.sure and _SONGS_FROM.search(before) and _ENDS.match(after):  # "songs from the killers"
                said = prompt[f.start:f.end].lower()
                f.sure = self.atlas.artists[f.artist].fans > _HEARD_OF and not said.isdigit() and said.removeprefix("the ") not in _NOT_FROM and said.removeprefix("the ") not in phrases()
        for f in found:
            if f.sure is False and not self._has(f.artist, "s"):
                f.sure = self._counted(prompt, f) or self._refused(prompt, f) or self._covered(prompt, f)
        for one, f, other in zip([None, *found], found, [*found[1:], None], strict=False):
            f.sure = f.sure or f.sure is False and self._listed(prompt, one, f, other)
        for group in _groups(prompt, found):
            listed = any(f.sure for f in group)
            if listed or self._leads(prompt, group):
                for f in group:  # but "The Strokes, loud guitars" lists no band called Loud
                    f.sure = (f.sure or not listed or self.atlas.artists[f.artist].fans >= _KNOWN or not prompt[f.start:f.end].islower()
                              or _AFTER.match(prompt[f.end:]) is not None)
        mentions = [self._credit(prompt, f, words, where) for f in found if f.sure and not self._someone(prompt, f, found)]
        longest = [m for m in mentions if not any(
            o.start <= m.start and m.end <= o.end and o.end - o.start > m.end - m.start for o in mentions)]
        out = self._titles_refused(prompt, self._titles_alone(prompt, longest), asked)
        theirs = {m.artist for m in out if m.title}
        for f in found:  # "eagles no hotel california"
            if f.sure is False and f.artist in theirs and not any(m.start < f.end and f.start < m.end for m in out):
                out.append(Mention(f.start, f.end, self.atlas.artists[f.artist].name, f.artist))
        return share_likes(prompt, sorted(out, key=lambda m: m.start))

    def _counted(self, prompt: str, f: Found) -> bool:
        """"Future songs", "sad prince songs" and "pink type beats", but not "first kiss songs" or "train songs"."""
        before, after = prompt[:f.start], prompt[f.end:]
        name, famous = prompt[f.start:f.end].lower(), self.atlas.artists[f.artist].fans > _KNOWN
        if not _COUNTED.match(after) or name in _DIGITS or name == "band" or re.fullmatch(r"(?:19|20)\d\d", name):
            return False  # "six songs for a run", "big band songs" and "1975 hits"
        if not _introduced(before) or _within(prompt, f):
            return False
        subject = topic_names().at(split(name), 0)
        if subject and name in roots(subject[1]):  # "train songs" and "fun kiss songs" are about those
            return bool(_EARLY.search(before) or famous and _BEFORE.search(before or ","))
        return famous or not self.ordinary(name) or bool(_BEFORE.search(before or ","))

    def _refused(self, prompt: str, f: Found) -> bool:
        name, fans = prompt[f.start:f.end].lower(), self.atlas.artists[f.artist].fans
        if fans < 300_000 and name == prompt[f.start:f.end]:
            return False  # "no drums, please"
        said = _REFUSED.search(prompt[:f.start]) or fans > _KNOWN and _DISLIKED.search(prompt[:f.start])
        return bool(said and _ENDS.match(prompt[f.end:]) and name not in styles() and name not in phrases())

    def _covered(self, prompt: str, f: Found) -> bool:
        """"Queen covers" and "covers of kiss"."""
        if not (_COVERED.match(prompt[f.end:]) or _COVERS_OF.search(prompt[:f.start])):
            return False
        return self.atlas.artists[f.artist].fans > _HEARD_OF or not self.ordinary(prompt[f.start:f.end])

    def _listed(self, prompt: str, one: Found | None, f: Found, other: Found | None) -> bool:
        """Whether a name stands in a list without commas: "abba queen elton john"."""
        def sure(x: Found | None) -> bool:
            return bool(x and x.sure and self.atlas.artists[x.artist].fans > _HEARD_OF)

        before = sure(one) and prompt[one.end:f.start] == " "
        after = sure(other) and prompt[f.end:other.start] == " "
        return (before or after) and self.atlas.artists[f.artist].fans > _HEARD_OF and (before or not prompt[:f.start].strip()) and (
            after or not prompt[f.end:].strip())

    def _leads(self, prompt: str, group: list[Found]) -> bool:
        """Whether everyday words stand where a request puts its artists: "queen for the gym", "I love queen".

        "Rush for the exit" isn't about the band, so less-known names need more than that.
        """
        before, after = prompt[:group[0].start], prompt[group[-1].end:]
        if any(_within(prompt, f) for f in group):
            return False
        names, whole = [prompt[f.start:f.end].lower() for f in group], not after.strip(" .!?")
        if _THE_BAND.search(before) and _AFTER.match(after) or after.startswith((" the band", " the singer", " the rapper", " the group")):
            return True
        liked = max(self.atlas.artists[f.artist].fans for f in group)
        play = _PLAY.search(before) or liked > _HEARD_OF and _PLAY_SOME.search(before)
        famous = liked > _KNOWN
        # "Ghost" and "fun" may be all a request says about its sound. "Play ghost" is the band.
        sound = not (play and liked > _HEARD_OF) and any(self._has(f.artist, "s") for f in group)
        if whole and (play or not before.strip()) and not any(
                x in STOP or x.isdigit() and len(x) != 3 or not famous and x in styles() or liked < _HEARD_OF and x in phrases()
                for x in names) and not sound:
            return True
        plain = [x for x in names if not self.ordinary(x)]
        rare = len(plain) > 1 or any(w not in self.usual and not w.isdigit() and w not in _DIGITS for x in plain for w in split(x))
        if not famous and not rare:
            return False
        if loved := _LOVED.search(before):
            return bool(_AFTER.match(after) and (famous or loved[0].startswith("i ")))
        own = {"".join(tokens(self.atlas.artists[f.artist].name)) for f in group}
        if not _ASKED.search(before) or _CURE_FOR.match(prompt, group[0].start):
            return False
        if _GOES_ON.match(after):
            return True
        if not famous or after[:1] != " " or not any("".join(tokens(x)) in own for x in names):
            return False
        kind = _SOME_SONGS.match(after)
        return bool(_GOES_WITH.match(after) or styles().at(split(after[:60]), 0) or kind and (kind[1] in phrases() or kind[1] in topic_names()))

    def _someone(self, prompt: str, f: Found, found: list[Found]) -> bool:
        """Whether a first name is somebody else's: "my daughter Ella", "for Taylor's birthday", "dylan scott"."""
        before, after = prompt[:f.start], prompt[f.end:]
        if _FOR.search(before) and re.match(r"'?s?\s+(?:birthday|party|wedding|house|graduation)\b", after, re.I):
            return True
        if f.last - f.first > 1:
            return False
        if _CALLED.search(before) or _I_AM.search(before) and re.match(r"\s*(?:$|[,.!]|and\b|from\b)", after):
            return True
        if _ME_AND.search(before) and _TOGETHER.match(after) or not before.strip(" .!?,") and _AND_I.match(after):
            return True
        if _KIN.search(before) and not _SHOW.match(after) and not any(other.sure and other.end == f.start - 1 for other in found):
            return True
        if len(tokens(self.atlas.artists[f.artist].name)) == 1:
            return False
        if _FOR.search(before) and _OCCASION.match(after):
            return True
        following = re.match(r" ([^\W\d_]{3,})(?: ([^\W\d_]{3,}))?", after)
        if not following or following[1].lower() in STOP or any(other.sure and other.start == f.end + 1 for other in found):
            return False
        return any(word and word.lower() in self.surnames and not self.ordinary(word) for word in following.groups())  # "Billie Joe Armstrong"

    def _credit(self, prompt: str, f: Found, words: list, where: list[int]) -> Mention:
        """Extend "TITLE by ARTIST" to cover the title."""
        lo, hi, artist = f.start, f.end, f.artist
        name = self.atlas.artists[artist].name
        by = _BY.search(prompt[:lo])
        titles = self.songs_of(artist)
        if not by:
            style = _STYLED.match(prompt[hi:])  # "Sade-inspired"
            like = bool(style or prompt[lo:hi].lower().endswith("esque") or _LIKE.search(prompt[:lo]) or re.match(r"[\s-]+type\b", prompt[hi:], re.I))
            hi += style.end() if style else 0
            lo = beside.start() if (beside := _BESIDES.search(prompt[:lo])) else lo
            owned = re.match(r"\s+[\"“']?", prompt[hi:])  # "Fleetwood Mac's Dreams"
            if owned and (like or re.search(r"['’]s?$", prompt[lo:hi])):
                rest = list(re.finditer(r"\S+", prompt[hi + owned.end():]))[:8]
                for n in range(len(rest), 0, -1):
                    raw = prompt[hi + owned.end():hi + owned.end() + rest[n - 1].end()].rstrip(" .,!?\"'”’")
                    if (song := titles.get(tokens(raw))) is not None and raw[:1].isupper():
                        return Mention(lo, hi + owned.end() + rest[n - 1].end(), name, artist, self.atlas.titles[song], song, credited=True)
            return Mention(lo, hi, name, artist, like=like)
        stop = f.first - 1  # the word "by"
        flat = [w.replace("'", "") for _, _, w in words[:stop]]
        for a in range(max(0, stop - 14), stop):
            if (song := titles.get(tuple(flat[a:stop]))) is not None:
                start = where[words[a][0]]
                while start and prompt[start - 1] in "\"'“‘(":
                    start -= 1
                return Mention(start, hi, name, artist, self.atlas.titles[song], song, credited=True)
        left = prompt[:by.start()]
        if m := re.search(r"\b(?:inspired|influenced)$", left, re.I):
            return Mention(m.start(), hi, name, artist, like=True)
        quote = re.search(r"[\"“']([^\"“”]+)[\"”']$", left)
        if quote:
            start = quote.start()
        elif re.search(rf"\b(?:{_MUSIC}|some|more|most(?:ly)?|few|all|only|just|lots|plenty|not|isn't|aren't|wasn't|is|are|was|were|made|sung|"
                       r"recorded|performed|written|produced|released)$", left, re.I):
            start = None  # "love songs, nothing by X"
        else:  # a title nobody here knows starts after the last comma or comparison
            clause = max((m.end() for m in re.finditer(r"[,;:.!?\n]\s*", left)), default=0)
            cues = [clause + m.end() for m in re.finditer(_CUE.pattern.replace("$", ""), left[clause:], re.I)]
            start = max(cues, default=clause if len(left[clause:].split()) <= 8 else None)
        title = left[start:].strip(" \"'“”‘’") if start is not None else ""
        if not title:
            return Mention(lo, hi, name, artist)
        everyday = title[1:] == title[1:].lower() and (re.search(rf"\b{_MUSIC}\b", title, re.I) or self.ordinary(title))
        if not quote and everyday:
            return Mention(lo, hi, name, artist, like=bool(_LIKE.search(prompt[:start])))  # "party rap by X"
        return Mention(start, hi, name, artist, title, credited=True)

    # ---- songs ---------------------------------------------------------------
    def _titles_alone(self, prompt: str, mentions: list[Mention]) -> list[Mention]:
        """"Something like Bohemian Rhapsody": a well-known title after a comparison, in quotes, or on its own."""
        for pattern in (_ALONE, _FIRST_NAMED):
            alone = pattern.match(prompt)
            song = self.titles.get(tokens(alone[1])) if alone else None
            inside = [m for m in mentions if not m.title and alone and m.end <= alone.end(1) and m.end - m.start < len(alone[1]) - 1]
            if song is not None and not _CURE_FOR.match(prompt) and len(inside) == len(mentions) and self._famous(alone[1], song):
                return [self._song(song, *alone.span(1))]
        spans = [(*m.span(1), True) for m in _QUOTED.finditer(prompt)]
        spans += [(*m.span(1), False) for m in _COMPARED.finditer(prompt) if not _NOT_COMPARED.search(prompt[:m.start(1)] + "\0" + m[1])]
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

    def _titles_refused(self, prompt: str, mentions: list[Mention], asked: Sequence[int]) -> list[Mention]:
        """"Coldplay but not Yellow", "no Sweet Caroline": a song of an artist the request names, or a well-known one."""
        artists = list(dict.fromkeys([*asked, *(m.artist for m in mentions if m.artist is not None)]))
        for m in _REFUSING.finditer(prompt):
            at = m.end()
            while (title := self._title_refused(prompt, at, mentions, artists)) is not None:
                mentions = [x for x in mentions if x.end <= title.start or title.end <= x.start] + [title]
                if (more := _NEXT.match(prompt, title.end)) is None:
                    break
                at = more.end()
        return sorted(mentions, key=lambda m: m.start)

    def _title_refused(self, prompt: str, at: int, mentions: list[Mention], artists: list[int]) -> Mention | None:
        here = next((m for m in mentions if m.start <= at < m.end), None)
        if here and here.title:
            return None
        pieces = [at + m.end() for m in re.finditer(r"\S+", prompt[at:at + 80])][:8]
        for end in reversed(pieces):
            end = at + len(prompt[at:end].rstrip(" .,!?"))
            raw = prompt[at:end]
            if not _REFUSED_END.match(prompt[end:]) or raw.lower() in styles():
                continue
            key = tokens(raw)
            for artist in artists:
                if (song := self.songs_of(artist).get(key)) is not None and not (here and here.artist == artist):
                    return self._song(song, at, end)
            song = self.titles.get(key)
            if song is not None and key not in self.names and self._well_known(raw, song):
                return self._song(song, at, end)
        return None

    def _well_known(self, raw: str, song: int) -> bool:
        """Whether refused words mean a song by themselves: "no macarena" and "no hotel california", but not "no happy songs"."""
        pop, words = self.atlas.pop[song], split(raw)
        if len(words) < 4 and self.ordinary(raw):
            return bool(len(words) > 1 and pop >= (.8 if len(words) < 3 else .7) and not any(raw in table for table in (phrases(), styles(), topic_names())))
        return bool(pop > {1: .9, 2: .6}.get(len(words), .5) or pop > .45 and any(map(self._unusual, words))
                    or pop > .7 and not self.frequent.issuperset(words))

    def famous(self, title: str) -> bool:
        song = self.song(title)
        return song is not None and self._famous(title, song)

    def _song(self, song: int, start: int, end: int) -> Mention:
        owner = int(self.atlas.owner[song])
        if self.atlas.alternate[song]:
            song = self.songs_of(owner).get(bare(self.atlas.titles[song]), song)
        return Mention(start, end, self.atlas.artists[owner].name, owner, self.atlas.titles[song], song)

    def _famous(self, raw: str, song: int) -> bool:
        """Whether a title is known well enough to be recognized without its capitals. A carol means the holidays."""
        size = len(tokens(raw))
        return not self.atlas.holiday[song] and self.atlas.pop[song] > (.7 if size > 1 else .9) and (
            size > 3 and not any(raw in table for table in (phrases(), topic_names())) or not self.ordinary(raw))

    def _plainly(self, raw: str, song: int) -> bool:
        """Whether two words in lower case are a well-known title and nothing else: "billie jean", but not "good times"."""
        listed = any(raw.lower() in table for table in (phrases(), styles(), topic_names()))
        return bool(self.atlas.pop[song] >= .7 and not listed and split(raw)[0] not in _VAGUE)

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
        by = [at + m.start() for m in re.finditer(r"\bby\s+\S", prompt[at:stop], re.I)]
        if quoted and re.match(r".?\s*by\s+\S", prompt[stop:], re.I):
            return None  # credited to an artist the atlas doesn't have
        pieces = list(re.finditer(r"\S+", prompt[at:stop]))
        for n in range(len(pieces), 0, -1):
            raw = prompt[at:at + pieces[n - 1].end()].rstrip(" .,!?\"'")
            song = self.titles.get(tokens(raw))
            if song is None:
                continue
            size, end = len(raw.split()), at + len(raw)
            if by and by[-1] >= end:
                return None  # credited too, unless it's a word of the title: "Stand by Me"
            capital = sum(w[:1].isupper() or w[:1].isdigit() for w in raw.split()) >= max(1, size - 2)
            covered = [m for m in mentions if m.start < end and at < m.end]
            if covered and not (size >= 2 and (capital or size > 2 or self._plainly(raw, song)) and all(at <= m.start and m.end <= end for m in covered)
                                and len(tokens(raw)) > max(len(tokens(prompt[m.start:m.end])) for m in covered)):
                continue  # an artist's name, unless it's only part of the title ("Pink + White")
            after = prompt[end:]
            if size == 1 and not quoted and (_PROPER.match(after) or re.match(rf"\s+{_MUSIC}\b", after, re.I)):
                continue  # "like Girl Ray", "play Christmas music"
            likened = size == 1 and _SONGS_LIKE.search(prompt[:at]) and not self.ordinary(raw)  # "sad songs like jolene"
            plain = (size == 2 or likened) and self._plainly(raw, song) and _TITLE_ENDS.match(after)
            famous = plain or capital and self.atlas.pop[song] > (.6 if len(raw) > 3 else .75) or self._famous(raw, song)
            if not quoted and not capital and self.ordinary(raw) and _FEELS.search(prompt[:at]):
                continue  # "songs that feel like falling in love in Paris"
            if quoted or famous or size >= 2 and (capital or size >= 3):
                return self._song(song, at, end)
        return None


_HAIL = frozenset("hello hi hey yo help please thanks sorry morning evening".split())


def _is_listed(name: str) -> bool:
    """Whether a name of several words is also a sound, a situation or a subject."""
    return " " in name and any(name.lower() in table for table in (styles(), phrases(), topic_names()))


def bare(title: str) -> tuple[str, ...]:
    """The words of a title without what is added in brackets or after a dash."""
    return tokens(re.split(r"(?<=\S)(?:\s*[\[(]|\s[-–—]\s)", title)[0])


def clean_title(title: str) -> str:
    """A title without its guests and notes about the release: "Yesterday", not "Yesterday (Remastered 2015)"."""
    return _EXTRA.sub("", title).strip() or title


def _respelled(title: str) -> tuple[str, ...]:
    """A title as people type it: "Party In The USA", "Livin' On A Prayer" with its g, "Sweet Child of Mine"."""
    if not _SPELLED.search(title):
        return tokens(title)
    title = re.sub(r"\b(?:\w\.){2,}", lambda m: m[0].replace(".", ""), title)
    return tokens(re.sub(r"\b[Oo]['’](?=\s)", "of", re.sub(r"(?<=\win)['’](?!\w)", "g", title)))


def _introduced(before: str) -> bool:
    """Whether what stands before "queen songs" leaves queen a name: "best", "sad" and "80s" do, "drag" and "back to the" don't."""
    if _BEFORE.search(before or ",") or before.rstrip()[-1:] in tuple(".!?\n"):
        return True
    word = split(before)[-1]
    if word == "the":
        return not re.search(r"\b(?:to|of|in)\s+the\s+$", before, re.I)
    hit = phrases().at([word], 0)
    return bool(word in STOP - _MEANS_A_KIND or word in _TOLD or re.fullmatch(r"(?:19|20)?\d0s", word) or hit and hit[1].cues[0] in vocab.DESCRIPTIVE)


def _without_one(word: str) -> list[str]:
    """A word, and the word with each of its letters left out."""
    return [word, *(word[:k] + word[k + 1:] for k in range(len(word)))]


def _groups(prompt: str, found: list[Found]) -> list[list[Found]]:
    """Names joined to each other: "boston, kansas and journey". One of them says what the others are."""
    groups: list[list[Found]] = []
    for f in found:
        if f.sure is not None:
            if groups and _JOINED.fullmatch(prompt[groups[-1][-1].end:f.start]):
                groups[-1].append(f)
            else:
                groups.append([f])
    return groups


def _within(prompt: str, f: Found) -> bool:
    """Whether a name is only a part of something else listed: "first kiss", "broken heart"."""
    before, name = split(prompt[:f.start])[-2:], split(prompt[f.start:f.end])
    words, at = [*before, *name, *split(prompt[f.end:f.end + 40])[:4]], len(before)
    for i in range(at + 1):
        for table in (phrases(), topic_names(), styles()):
            end = i + hit[0] if (hit := table.at(words, i)) else 0
            if end > at + len(name) or end > at > i:
                return True
    return False


def whole(prompt: str, mentions: list[Mention]) -> list[Mention]:
    """Names with what is said about them: "Beatles covers" and "early Coldplay"."""
    out: list[Mention] = []
    for k in reversed(range(len(mentions))):
        m, after = mentions[k], out[0] if out else None
        start, end = mentions[k - 1].end if k else 0, after.start if after else len(prompt)
        if not m.title and not m.collection:
            of, by = _COVERS_OF.search(prompt, start, m.start), _COVERED.match(prompt, m.end, end)
            shared = after and after.covered and _JOINED.fullmatch(prompt[m.end:after.start])  # "Beatles and Queen covers"
            if of or by or shared:
                m = replace(m, start=of.start() if of else m.start, end=by.end() if by else m.end, covered=True)
            elif _NEXT_ONE.search(prompt, start, m.start):
                m = replace(m, like=True)
            else:
                m = _dated(prompt, m, start, end)
        out.insert(0, m)
    for k in range(1, len(out)):  # "covers of Queen and ABBA"
        if out[k - 1].covered and not out[k].title and _JOINED.fullmatch(prompt[out[k - 1].end:out[k].start]):
            out[k] = replace(out[k], covered=True)
    return out


def _dated(prompt: str, m: Mention, start: int, end: int) -> Mention:
    """A name with the years of theirs it's about: "old songs by Drake", "early Coldplay", "the first two Queen albums"."""
    if _NOT_WORKS.match(prompt, m.end) or _DIED.search(prompt, start, m.start):
        return m  # "a new Drake fan" and "the late Amy Winehouse"
    if after := _YEARS_AFTER.match(prompt, m.end, end):
        return replace(m, end=after.end(), part=after.lastgroup)
    if before := _YEARS_BEFORE.search(prompt, start, m.start):
        if _BOTH.search(prompt, start, before.start()):
            return m  # "old and new Drake"
        return replace(m, start=before.start(), part=before.lastgroup)
    if (first := _FIRST_ONES.search(prompt, start, m.start)) and re.compile(r"\s+(?:albums?|songs?|records?|years)\b", re.I).match(prompt, m.end):
        return replace(m, start=first.start(), part="early")
    return m


def own_part(prompt: str) -> str:
    """The years a change like "early stuff only" means of the artist asked for before."""
    m = _OWN_PART.fullmatch(prompt)
    return m.lastgroup if m else ""


_LISTED_WITH = re.compile(r"\s*(?:,|and|or|&|\+|x|meets?|,\s*and)\s*(?:the\s+)?", re.I)
_MEETS = re.compile(r"\s*meets?\b", re.I)


def share_likes(prompt: str, mentions: list[Mention]) -> list[Mention]:
    """"Like Metallica and Slayer" compares to both, and so does "like Creep and Radiohead"."""
    out = list(mentions)
    if _MORE.search(prompt):  # "I love Clairo, more like that please"
        out = [m if m.title or m.collection else replace(m, like=True) for m in out]
    for k in reversed(range(1, len(out))):  # "Drake and SZA type beats", "Coldplay and U2 vibes"
        one, other = out[k - 1], out[k]
        if one.title or one.collection or other.title or other.collection or not _LISTED_WITH.fullmatch(prompt[one.end:other.start]):
            continue
        if other.like or _MANNER.match(prompt, other.end) or _MEETS.match(prompt, one.end):
            out[k - 1], out[k] = replace(one, like=True), replace(other, like=True)
    for k in range(1, len(out)):
        one, other = out[k - 1], out[k]
        compared = one.like or one.title and _LIKE.search(prompt[:one.start])
        if compared and not other.title and not other.collection and _LISTED_WITH.fullmatch(prompt[one.end:other.start]):
            out[k] = replace(other, like=True)
    return out


@dataclass(frozen=True)
class Guess:
    """Words that look like an artist the atlas doesn't have."""

    name: str
    like: bool
    start: int
    end: int


_CLAUSE = re.compile(r"\s*(?:[,;:.!?()\n\"“”]|\b(?:and|or|but|for|with|while|when|to|that|in|on|at|from|x|vs|because|so|then|plus|minus|not|no)\b)", re.I)
_CREDIT = re.compile(r"\b(?:by|(?<!would )(?<!'d )(?<!’d )like|similar to|vein of|style of|spirit of|fans? of|inspired by|reminds? me of)\s+"
                     r"(?!(?:a|an|my|i|you|it|this|that|when|we)\b)", re.I)
_ALSO = re.compile(r"\s*(?:,\s*(?:(?:and|or)\b)?|&|\b(?:and|or)\b)\s*(?!the\b)", re.I)
_CAPITALS = re.compile(r"(?<![\w'])[A-Z0-9][\w$'’.&!-]*(?:\s+(?:(?:of|the|and the|&)\s+)?[A-Z0-9][\w$'’.&!-]*)*")
_SENTENCE = re.compile(r"(?<=[a-z]{2})(?<!\b[Mm]r)(?<!\b[Dd]r)(?<!\b[Ss]t)(?<!\bft)(?<!\bvs)[.!]\s+")
_FIRST = STOP | SKIP - {"the"} | {"play", "add", "queue", "put", "include", "no", "not", "without", "skip", "avoid", "except", "mostly", "maybe"}


_SOUNDS = re.compile(r"(?<!\w)['’]?(?:\d{2}|\d{4})['’]?s\b|\b\d+\s?bpm\b|\b(?:(?:fe)?males?|vocals?|singers?|lyrics|instrumentals?|tempo|samples?|drops?|"
                     r"choruses|harmonies|basslines?|bass|beats?|drums?|guitars?|synths?|strings?|horns?|classics|bangers|hits|set)\b", re.I)


def guesses(prompt: str, mentions: list[Mention], everyday: Container[str], explained: Callable[[str], bool]) -> list[Guess]:
    """Possible names, most likely first: credited or compared to, quoted, then capitalized."""
    taken = [(m.start, m.end) for m in mentions]
    big = [w[:1].isupper() for w in re.findall(r"[^\W\d_][\w'’&-]*", prompt) if w.lower() not in SKIP and w.lower() not in STOP]
    # "80s Hip Hop with Jazz Samples": where every word has a capital, capitals say nothing.
    shout = prompt == prompt.upper() or len(big) > 2 and all(big) and explained(_SOUNDS.sub("song", prompt))
    found: dict[str, Guess] = {}

    def add(lo: int, hi: int, evidence: bool) -> bool:
        while lo < hi and prompt[lo] in " .,!?\"'“”":
            lo += 1
        while lo < hi and prompt[hi - 1] in " .,!?\"'“”":
            hi -= 1
        text = prompt[lo:hi]
        words = tokens(text)
        if not words or len(words) > 5 or any(a < hi and lo < b for a, b in taken) or all(re.fullmatch(r"\d+s?", w) for w in words):
            return False
        named = evidence and not shout and all(w[:1].isupper() for w in re.findall(r"[^\W\d_]+", text))  # "by Garage Heroes"
        if (explained(text) or explained(_SOUNDS.sub("song", text))) and not named or len(words) == 1 and (words[0] in SKIP or not evidence and words[0] in everyday):
            return False
        found.setdefault(" ".join(words), Guess(text, bool(_LIKE.search(prompt[:lo])), lo, hi))
        return True

    for m in _CREDIT.finditer(prompt):
        at = m.end()
        while True:
            stop = _CLAUSE.search(prompt, at)
            stop = stop.start() if stop else len(prompt)
            known = next((b for a, b in taken if a <= at < b), None)
            if known is None and not add(at, stop, True):
                break
            more = _ALSO.match(prompt, known or stop)  # "like Orville Peck, Colter Wall and Drake"
            if more is None or more.end() >= len(prompt):
                break
            at = more.end()
    for m in re.finditer(r"[\"“]([^\"“”]{2,60})[\"”]", prompt):
        add(*m.span(1), True)
    for m in _CAPITALS.finditer("" if shout else prompt):
        for lo, hi in _pieces(prompt, m.start(), m.end(), taken):
            # Any sentence starts with a capital, so its first word is no evidence.
            first = not prompt[:lo].strip() or prompt[:lo].rstrip()[-1] in ".!?"
            words = prompt[lo:hi].split()
            while first and len(words) > 1 and (tokens(words[0]) or ("",))[0] in _FIRST:
                lo += prompt[lo:hi].index(words[1], len(words[0]))
                words = words[1:]
            if first and len(words) > 1 and tokens(words[0])[0] in everyday and explained(words[0]):
                lo += prompt[lo:hi].index(words[1], len(words[0]))
            if not (first and len(words) == 1 and lo == m.start()):
                add(lo, hi, False)
    return list(found.values())


def _pieces(prompt: str, lo: int, hi: int, taken: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """A run of capitalized words, cut where a sentence ends and around names already known."""
    cuts = [(m.start(), m.end()) for m in _SENTENCE.finditer(prompt, lo, hi)]
    cuts += [(max(a, lo), min(b, hi)) for a, b in taken if a < hi and lo < b]
    out = []
    for a, b in [*sorted(cuts), (hi, hi)]:
        if lo < a:
            out.append((lo, a))
        lo = max(lo, b)
    joined = re.compile(r"\s*(?:(?:and|or|&)\s+)?(.*?)(?:\s+(?:and|or|&))?\s*", re.I | re.S)
    return [(a + m.start(1), a + m.end(1)) for a, b in out if (m := joined.fullmatch(prompt[a:b])) and m[1]]


def mask(prompt: str, mentions: list[Mention]) -> str:
    """Replace each mention with one private-use character, or put it in front if its words say something more."""
    out, at = [], 0
    for k, m in enumerate(mentions):
        out += [prompt[at:m.start], chr((TITLE if m.title else MARK) + k), " " * m.kept]
        at = m.start if m.kept else m.end
    return "".join([*out, prompt[at:]])
