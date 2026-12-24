"""Find artists and songs mentioned in a request, using the bundled atlas instead of the network."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Container, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations

import numpy as np

from . import vocab
from .atlas import Atlas
from .spelling import mended, one_off
from .translate import foreign
from .wording import SKIP, STOP, explained, phrases, roots, split, styles, topic_names

MARK, TITLE = 0xE000, 0xEC00
_LETTERS = str.maketrans({"ø": "o", "æ": "ae", "ß": "ss", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "œ": "oe", "ı": "i",
                          "$": "s", "’": "'", "‘": "'", "ʼ": "'"})
_WORD = re.compile(r"[^\W_]+|&")
_SPELLED = re.compile(r"[.'’]")
_EXTRA = re.compile(r"\s*[\[(](?:feat(?:uring)?|ft|with|from|prod)\b[^\])]*[\])]|"
                    r"\s+-\s+(?:(?:19|20)\d\d\s+)?(?:remaster(?:ed)?|single version|radio edit).*$|"
                    r"\s*[\[(][^\])]*(?:remaster(?:ed)?|version|edit|mix)\b[^\])]*[\])]", re.I)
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
                  r"if i like|built around|start(?:ing)? (?:from|with)|build(?:ing)?(?: \w+){0,2} around|around|fits? (?:in )?with|play|hear(?:ing)?)\s+$", re.I)
_OWN_VERSION = re.compile(r"\(\w+['’]s Version\)")
_LIKE = re.compile(rf"\b(?:{_BESIDE}|" r"(?<!would )(?<!'d )(?<!’d )like|than|similar to|close to|vein of|style of|spirit of|sounds? of|reminds? me of|inspired by|influenced by|fans? of|along the lines of|"
                   r"como(?:\s+l[ao]s?)?(?:\s+de)?|comme|wie|(?:vibes?|feel|energy|mood) (?:of|as)|(?:same|as) \w+ as|if (?:i|you) (?:like|love))\s+(?:(?:early|late|old|new|classic|the|some|more|90s|80s)\s+)*$", re.I)
_BY = re.compile(r"\s+by\s+$", re.I)
_OF_THEIRS = re.compile(r"\b(?:his|her|their)\s+[\"“'‘]?$", re.I)
_ERA_OF = re.compile(r"[\"”'’]?[\s-]+(?:era|days|phase|albums?|records?|period|tour)\b", re.I)
_RECORDING = frozenset(("remix", "song", "track", "version", "single", "cover"))
_WITH_WHOM = re.compile(r"\s*(?:,\s*(?:and\b)?|&|\+|\b(?:and|with|x|feat\.?|ft\.?|featuring)(?=\s))\s*(?:the\s+)?", re.I)
_THE_ONE = re.compile(r"\s*[,(–—-]\s*(?:(?:i mean|you know|as in|specifically)\s+)?(?:the|that)\s+$", re.I)
_ONE_OF_THEIRS = re.compile(r"(?:['’]s)?(?:\s+(?:and|&|x|with)\s+(?:[\w.'’-]+\s+){0,2}?[\w.'’-]+)?\s+(?:one|version|song|track|hit)\b\)?", re.I)
_CAPITAL_PART = re.compile(r"(?:^|[.!?;:]\s+|\s(?=[A-Z]))((?:[A-Z\d][\w'’.-]*\s*)+,\s*)$")
_PLAYED_ON = re.compile(r"[\"”]?(?:,?\s+(?:(?:has|have|is|was)\s+)?(?:been\s+)?(?:on|in)\s+(?:(?:a|constant|endless|heavy)\s+)?(?:repeat|loop|rotation)\b|\s+(?:is\s+)?stuck in my head|"
                        r"[\s-]+type\s+(?:songs?|tracks?|beats?|vibes?|stuff|music|energy)\b)", re.I)
_THAT_SONG = re.compile(r"\b(?:(?:the|that|this|my|favou?rite|ult(?:imate)?|fav)\s+(?:song|track|tune|jam|single)(?:\s+(?:is|called|named|titled))?[,:]?|"
                        r"(?:queue|line|put|spin|play|listen to|hear|follow|mix)\s+(?:up\s+)?(?:next\s+)?after|(?:next|step|songs?|tracks?|something|anything|what comes) after|"
                        r"(?:rush|energy|feel(?:ing)?|vibes?|mood|groove|sound|slow burn|spirit|magic|drama|swagger|bounce|sweetness) of|loop(?:ing|ed)|replaying|can['’]?t stop (?:playing|listening to))\s+[\"“‘']?$", re.I)
_IN_A_PLACE = re.compile(r"\b(?:in|at|near|around|through|across|from|to|for|of|the|a|an|on|during|this|every|my|our|happy|merry)\s+$", re.I)
_MORE = re.compile(r"\b(?:and|or|&|\+) (?:(?:other|more) )?(?:similar|such|the like|others like (?:it|them))\b|\b(?:something|anything) similar\b(?! to)|"
                   r"\b(?:more|others?|something|stuff|artists?|songs?|music) (?:like|similar to) (?:that|this|them|these|those)\b", re.I)
_MINE = re.compile(r"\b(?:the|a|an|my|our|your|his|her|their|this|find(?:ing)?|reach(?:ing)?)\s+$", re.I)
_PLACE = re.compile(r"\b(?:in|through|across|around|near|into|leaving|visiting|throughout|"
                    r"(?<!listen )(?<!listening )(?<!similar )(?<!close )(?<!next )to)\s+$", re.I)
_OWNED = re.compile(r"(?:['’]s?)?\s+(?:[\w&'’-]+\s+){0,4}?(?:side|era|songs?|stuff|hits|ballads|music|sound|tracks?|b[- ]?sides?|bangers|anthems|singles|albums?|"
                    r"discography|classics|deep cuts|title tracks?|(?:[\w-]+[- ])?pop|r&b|rap|rock)\b", re.I)
_CREDITED = re.compile(r"(?<!\bfeel )(?<!\bfeels )(?<!\bfeeling )(?<!\bfelt )(?<!\blook )(?<!\blooks )(?<!\bstop )(?<!\bdrop )(?<!\bswing )(?<!\bcome )"
                       r"\b(?:by|like|featuring|feat\.?)\s+(the\s+)?$", re.I)
_SONGS_FROM = re.compile(r"\b(?:songs?|music|tracks?|hits|ballads|bangers|stuff|something|anything|nothing) from\s+$", re.I)
_COUNTED = re.compile(r"\s+(?:songs|tracks|radio|type|vibes|feel|style|albums|discography|deep cuts|greatest hits|hits|bangers|ballads|b[- ]sides|best|classics|"
                      r"essentials)\b", re.I)
_EVERY, _ONE_SONG = re.compile(r"\b(?:every|each|any)\s+$", re.I), re.compile(r"\s+(?:song|track|album|hit|ballad)\b", re.I)
_THE_BAND = re.compile(r"\b(?:band|singer|rapper|group|artist)\s+(?:is\s+)?$", re.I)
_LOVED = re.compile(r"\bi (?:really |just )?(?:love|like)\s+$|\b(?:i|he|she|who)(?:['’]?m|['’]?s| am| is) (?:(?:really|so|a|big|huge|massive) )*(?:into|fan of)\s+$|^big fan of\s+$|\b(?:he|she|who|dad|mom|mum|brother|sister|husband|wife|son|daughter|boyfriend|girlfriend|friend) "
                    r"(?:really |just )?(?:loves|likes)\s+$", re.I)
_ASKED = re.compile(r"(?:^|[.!?\n]\s*|\b(?:some|more|classic|early|late|old(?: school)?|(?:best|hits|songs|music|lots) of|just|only|mostly|play|want|need|hear|"
                    r"listen(?:ing)? to|(?:give|play|get) me|put on|mood for|(?:19|20)?\d0'?s)\s+)$", re.I)
_EARLY = re.compile(r"\b(?:early|late)\s+$", re.I)
_PLAY = re.compile(r"\b(?:play|hear|listen(?:ing)? to)\s+$", re.I)
_PLAY_SOME = re.compile(r"\b(?:play|give me|put on)\s+(?:(?:me|some)\s+)*$", re.I)
_GOES_ON = re.compile(r"\s*(?:[.!?]*$|(?:for|while|when|during|but|without|minus|please|songs?|tracks?|ballads?|hits|classics|deep cuts|fans?|"
                      r"playlist|mix|the (?:band|singer|rapper|group))\b)", re.I)
_GOES_WITH = re.compile(r"\s+(?:(?:19|20)?\d0'?s|workouts?|gym|road ?trips?|run(?:ning)?|driv(?:e|ing)|study(?:ing)?|live|acoustic|unplugged|karaoke|music|albums?|"
                        r"only|in the car)\b", re.I)
_SOME_SONGS = re.compile(r"\s+(?!(?:of|in|to|on|is|the|and)\b)(\w+)\s+(?:songs|tracks|music|ballads)\b", re.I)
_CAPITAL_BEFORE = re.compile(r"(?:^|\s)(?!(?:The|And|Like|By|For|With|Or|Play|Some|More|Need|Give|Songs?|Music|Mix|If|I|Want|Something|Anything|"
                             r"Stuff|Tracks?)\b)[A-Z][\w'.-]*\s$")
_LONGER_NAME = re.compile(r"(?:^|\s)(?!(?:The|And|Like|By|For|With|Or|Play|Some|More|Need|Give|Songs?|Music|Mix|If|I|Want|Something|Anything|Stuff|Tracks?|Early|Old|"
                          r"New|Late|Best|Any|Only|Just|My|Put|Love|Korean|[A-Z]\w+['’]s)\b)[A-Z][\w'.-]+\s$")
_CAPITAL_AFTER = re.compile(r"\s(?!(?:The|And|For|Or|With|Songs?|Mix|I)\b)[A-Z][a-z]")
_JOINED = re.compile(r"\s*(?:[,&+/x]|and|or|vs\.?|meets?|,\s*and)\s*", re.I)
_KNOWN = 1_200_000
_FAMOUS = 1_500_000
_LITTLE_KNOWN = 100_000
_HEARD_OF = 500_000
_CURE_FOR = re.compile(r"(?:the\s+)?cure\s+for\s+(?!(?:(?:the|a|an|my)\s+)?(?:gym|workout|road|drive|driving|party|run|running|study\w*|night|day|rainy|dinner|car)\b)", re.I)
_TOLD = frozenset("famous known popular obscure funky danceable".split())
_MEANS_A_KIND = frozenset("nice little big whole full guys girls ladies women men female male energy time times day days".split())
_ARTICLES = frozenset("los las la el os as les die grupo banda conjunto orquesta".split())
_BACKING = re.compile(r"\s+(?:(?:&|and|y|e)\s+(?:his|her|their|su|sus|seus|the|los|las|la|os|as)\s.*|(?:big band|band|trio|quartet|quintet|sextet|orchestra))$", re.I)
_HALVES = re.compile(r"\s+(?:&|and|y|with|feat\.?|vs\.?)\s+", re.I)
_VAGUE = frozenset("""my your her his our the this that these those all some right good bad old new about with without i we be me its love summer
christmas""".split())
_COMPOUND = re.compile(r"(?<!\bnon)(?<!\banti)(?<!\bpre)(?<!\bpost)(?<=[^\W\d_])-$", re.I)
_NO_NAMES = frozenset("please thanks features do does did".split())
_BROAD = frozenset("day days night nights time times body party mood vibe vibes music song songs hits mix set you summer chill".split())
_OPEN = frozenset("something anything everything more new old good best some any similar like my your one just".split())
_NOT_OWNERS = frozenset("today tonight tomorrow yesterday rock pop".split())
_NOT_FROM = frozenset("weekend europe future space game magic telephone train rose twice".split())
_DIGITS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
           "twelve": "12", "twenty": "20", "thirty": "30", "fifty": "50"}
_KIN = re.compile(r"\b(?:(?:friend|bestie|buddy|boyfriend|girlfriend|bf|gf|husband|wife|partner|fianc[eé]e?|(?:grand|step|god)?(?:son|daughter)|baby|kid|toddler|brother|sister|"
                  r"niece|nephew|cousin|aunt|uncle|grandma|grandpa|nana|dog|puppy|cat|kitten|horse|pony|parrot|hamster|rabbit|bunny|goldfish|turtle|boss|trainer|teacher|"
                  r"roommate|flatmate|coworker|colleague|neighbou?r)(?: is)?(?: named| called)?,?|mr\.?|mrs\.?|ms\.?|missing)\s+$", re.I)
_CALLED = re.compile(r"(?<!band )(?<!artist )(?<!singer )(?<!rapper )(?<!group )(?<!duo )(?<!song )(?<!album )(?<!guy )\b(?:named|called|name(?:['’]s| is))\s+$", re.I)
_I_AM = re.compile(r"(?:^|[.!?\n]\s*|\b(?:hi|hey|hello)\b[^.!?\n]{0,12}?)(?:i am|i['’]?m|this is|it['’]s)\s+$", re.I)
_ME_AND = re.compile(r"(?:^|[.!?,;\n]\s*)(?:me|my \w+|i)\s+and\s+$", re.I)
_AND_I = re.compile(r"\s+and\s+(?:i|me)\s+(?:are|were|have|had|got|just|will|went|go|drive|always|both|can)\b", re.I)
_TOGETHER = re.compile(r"\s+(?:are|were|have|had|got|just|will|went|go|drive|always|both|can|like|love|want|need)\b", re.I)
_FOR = re.compile(r"(?<!mood )(?<!looking )(?<!ready )(?<!time )(?<!fans )\bfor\s+$", re.I)
_OCCASION = re.compile(r"[\s.!?]*$|\s+(?:\w+ )?(?:birthday|party|wedding|shower|retirement|graduation|bedtime|nap|to (?:sleep|dance|relax|study))\b", re.I)
_SHOW = re.compile(r"(?:['’]s?)?\s+(?:[\w&'’-]+\s+){0,2}?(?:playlists?|mix(?:tape)?|party|concert|show|gig|tour|phase|era|songs?|tracks?|night|"
                   r"evening|fans?|records?|albums?|vinyls?|posters?|(?:cover|tribute)\s+(?:bands?|acts?))\b", re.I)
_STYLED = re.compile(r"[\s-]+(?:inspired|influenced|coded|adjacent|esque|styled?|core|flavou?red|sounding|feel|mou?ld|vein|lane|tradition|orbit|wheelhouse|territory|"
                     r"(?:kind|sort) of (?:mood|vibe|feel(?:ing)?|energy|sound|thing|stuff|songs?|music))\b(?! by)|-(?:like|ish)\b", re.I)
_IN_THEIR, _MOULD = re.compile(r"\bin (?:the|an?) $", re.I), re.compile(r"\s+(?:mou?ld|vein|lane|tradition|orbit|wheelhouse|(?:kind|sort) of (?:mood|vibe|energy))\b", re.I)
_MANNER = re.compile(r"[\s-]+(?:type|vibes?|energy)\b", re.I)
_THE = re.compile(r"\bthe\s+$", re.I)
_A = re.compile(r"\b(?:an?|some)\s+$", re.I)
_LABEL = re.compile(r"\s*:")
_IDIOM = re.compile(r"\b(?:(?:travel|go|went|gone|com|came|cross|get|got|commut|arriv)\w*\b[^.;!?\n]*\bby train|"
                    r"(?:know|knew|learn|sing|sang|play|memori|recit)\w*\b[^.;!?\n]*\bby heart|"
                    r"(?:stopped|pulled over|arrested|caught|chased|fined|escorted)\b[^.;!?\n]*\bby (?:the )?police|"
                    r"\bby (?-i:the) (?-i:ocean|sea|lake|river|pool|fire|fireplace|beach|water|bay|shore|creek|campfire|window|church|sea ?side|dozen)|"
                    r"\bby (?-i:motor(?:cycle|bike)|bi(?:ke|cycle)|bus|car|boat|ferry|plane|tram|scooter|canoe|kayak|foot|hand|(?:candle|moon|star|lamp|fire|street|torch)light)|"
                    r"(?:scared|frightened|terrified|spooked|woken|awake|startled|struck|hit) (?:up )?by (?:the )?\w+)$", re.I)
_SURNAME = re.compile(r" ([^\W\d_]{4,})(?!['’\w])")
_AGAIN = re.compile(r"\b(?:artists?|bands?|singers?|rappers?|anyone|anybody|nobody|songs?|same (?:one|thing)|more than|once or) twice$")
_YOUTH_GROUP = re.compile(r"\b(?:my|our|the|a|church|parish|school)\s+(?:\w+\s+)?youth group$")
_PLURAL = re.compile(r"[^\Wsiu]s$", re.I)
_ESQUE = re.compile(r"([a-z]{3,}?)-?esque")
_REFUSED = re.compile(r"\b(?:no|without|except(?: for)?|minus|skip|avoid|not)\s+(?:the\s+)?$", re.I)
_DISLIKED = re.compile(r"\b(?:(?:any|every)(?:thing|one) but|other than|besides|hates?|(?:can'?t|cannot) stand|(?:sick|tired|bored) of|enough(?: of)?|don['’]?t (?:really )?(?:like|want))\s+(?:the\s+)?$", re.I)
_ENDS = re.compile(r"\s*(?:$|[,.;:!?\n]|(?:please|pls|thanks|and|or|but|just|for|in|no|not|without|at all|man|though|tho|lol)\b)", re.I)
_PROPER = re.compile(r"\s+(?!(?:The|And|For|Or|With|Songs?|Mix|I|But|When|In|On|At|To|From|Type|Vibes?)\b)[A-Z][a-z]")
_NEXT = re.compile(r"\s*(?:,\s*(?:(?:and|or)\b)?|[&+/]|\b(?:and|or|plus)\b)\s*"
                   r"(?!(?:i|we)\s+(?:don['’]?t|can['’]?t|do not|cannot|hate|never|love|like)\s+(?:like\s+|love\s+|stand\s+|want\s+)?(?:the\s+)?\w)", re.I)
_QUOTED = re.compile(r"[\"“]([^\"“”]{2,80})[\"”]")
_COMPARED = re.compile("(?:" + _CUE.pattern.replace("$", "") + r")((?:(?:(?:mr|mrs|ms|dr|st|jr|vs)\.|[^\s.;!?\"“”]+)\s*){1,9})", re.I)
_NOT_COMPARED = re.compile(r"\S\s+(?:[Pp]lay|[Hh]ear(?:ing)?|[Ll]oved?)\s+\0(?:my|in|on|at|for|to|when|while|during|all)\b|\blike\s+\0no (?:one|other)\b|\0right now\b")
_REFUSING = re.compile(r"\b(?:no|not(?! in the mood)|without|except(?: for)?|excluding|minus|skip|avoid|besides|leave out|(?:other|apart|aside) (?:than|from)|(?:any|every)thing but|"
                       r"(?:don'?t|never|stop|quit) play(?:ing)?|(?:sick|tired) of(?: hearing)?|hate)\s+(?:the song\s+)?", re.I)
_SONGS_LIKE = re.compile(rf"(?:^|\b(?:{_MUSIC}|something|anything|stuff|more)\s+)(?:like|similar to)\s+$", re.I)
_BESIDE_EACH_OTHER = re.compile(r"\s*(?:(?:please\s+)?(?:play|(?:songs?|music|something)\s+like|like)\s+)?([^,;:\n]+?)(?<!\bby)(?<!\band)(?<!\bor)(?<!\bfor)(?<!\bno)(?<!\bnot)(?<!\bbut)"
                                r"[\s.!?]*$", re.I)
_BUT_NOT = re.compile(r"\s+but\s+(?:not|no|only|without|just|nothing|skip|minus|the)\b", re.I)
_NO_TITLE = frozenset("style live radio cover covers remix remixes acoustic instrumental hits music songs mix karaoke unplugged".split())
_A_DECADE = re.compile(r"(?:the\s+)?'?(?:19|20)?\d0'?s", re.I)
_FEELS = re.compile(r"\bfeel(?:s|ing)?\s+like\s+$", re.I)
_I_FEEL = re.compile(r"\b(?:i|i['’]?m|we|we['’]?re|you|you['’]?re|me|us|he|she|they)\s+(?:\w+\s+)?feel(?:s|ing)?\s+like\s+$", re.I)
_A_SONG_LIKE = re.compile(r"\b(?:songs?|tracks?|tunes?|bangers?)\s+(?:like|similar to)\s+$", re.I)
_TITLE_ENDS = re.compile(r"\s*(?:$|[,.;:!?\n)]|(?:and|or|but|for|with|by|except|please)\b)", re.I)
_REFUSED_END = re.compile(r"\s*(?:$|[,.;:!?\n)]|(?:please|and|or|but|for|in|pls|again|no|not|at|on|because)\b)", re.I)
_COVERS_OF = re.compile(r"\b(?:cover(?:s|ed)?(?: versions?| songs?)?|(?<!live )(?<!studio )(?<!original )(?<!album )(?<!acoustic )(?<!remix )(?<!extended )(?<!clean )(?<!explicit )(?<!radio )(?<!up )"
                        r"(?:versions|renditions)|"
                        r"tributes?)\s+(?:of|to)\s+(?:(?:songs?|music|hits)\s+by\s+)?(?:the\s+)?$", re.I)
_OTHERS = r"by\s+(?:others\b|someone else\b|(?:other|different|various)\s+(?:artists|people|bands|singers|musicians)\b)"
_COVERED = re.compile(rf"(?:['’]s?)?(?:\s+songs?)?\s+cover(?:s\b(?! of\b)|\s+(?:songs|versions)\b|(?:s|ed)?\s+{_OTHERS})|"
                      rf"(?:['’]s?)?\s+(?:songs|hits|music|classics|tunes)\s+(?:\w+\s+)?{_OTHERS}|,?\s+(?:but\s+)?(?:sung|performed|played|done)\s+{_OTHERS}", re.I)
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
_FIRST_NAMED = re.compile(r"\s*(\S+\s.{2,50}?)\s+(?:for|but|and (?:other|similar|more))\s", re.I)


@dataclass(frozen=True)
class Mention:
    """A name in a request. `artist` and `song` are rows in the atlas, if it has them.

    title: set when a specific song was meant, which is `credited` if the request says whose it is
    like: "like X" asks for similar music, "X for a run" for X
    collection: set instead of an artist when a film, producer or instrument was meant
    kept: whether its words say something more, as "prom" is also a mood
    covered: whether others should play their songs, as in "Beatles covers"
    company: the share of a mix that is theirs when others belong in it too, as in "X and friends"
    part: "early", "late" or "latest" for those years of theirs, as in "early Coldplay"
    """

    start: int
    end: int
    name: str
    artist: int | None = None
    title: str = ""
    song: int | None = None
    like: bool = False
    collection: str = ""
    kept: bool = False
    covered: bool = False
    part: str = ""
    credited: bool = False
    company: float = 0.0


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
    text = text.lower().replace("$", "s") if text.isascii() else fold(text)[0]
    text = text.replace("'", "")
    if "!" in text:
        text = re.sub(r"(?<=\w)!(?=\w)", "i", text)
    return tuple("and" if t == "&" else t for t in _WORD.findall(text))


@dataclass
class Found:
    """Words that are an artist's name, though they may mean something else here.

    `first` and `last` are the positions of its first word and of the word after it, and `start` and `end`
    the same in letters. `sure` is None for a name that only counts after "by" or "like".
    """

    first: int
    last: int
    start: int
    end: int
    artist: int
    sure: bool | None


class Names:
    """Lookup tables over an atlas. Build once and reuse.

    `ordinary` says whether words describe music, so "party rap by X" isn't taken for a song title.

    names: the artist of each name, and whether it's also an everyday word
    near: famous names by their spelling, whole and without one letter
    said: famous names by how they sound
    titles: the best-known recording of each title, with live takes and remixes last
    """

    def __init__(self, atlas: Atlas, ordinary: Callable[[str], bool] = explained):
        self.atlas = atlas
        self.ordinary = lru_cache(maxsize=20_000)(ordinary)
        self.names: dict[tuple[str, ...], tuple[int, bool]] = {}
        self.keys = [tokens(title) for title in atlas.titles]
        counts = Counter(w for key in self.keys for w in {*key})
        self.usual = {w for w, n in counts.items() if n > 2}
        self.frequent = {w for w, n in counts.items() if n > 5}
        ranked = sorted(range(len(atlas.artists)), key=lambda j: -atlas.artists[j].fans)
        for j in ranked:
            a = atlas.artists[j]
            self._add(tokens(a.name), j, "w" in a.common or a.fans < _LITTLE_KNOWN and _is_listed(a.name))
        for j in ranked:
            a = atlas.artists[j]
            for alias in a.aka:
                key = tokens(alias)
                other = self.names.get(key)
                if other and atlas.artists[other[0]].fans * 5 < a.fans:
                    del self.names[key]
                self._add(key, j, alias in a.everyday)
            words = tokens(a.name)
            if words[:1] == ("the",) and {*words} != {"the"}:
                everyday = a.fans < _LITTLE_KNOWN and self.ordinary(" ".join(words[1:]))
                self._add(words[1:], j, "t" in a.common or "w" in a.common or everyday)
        for j in ranked:
            for words in _shorter(atlas.artists[j].name):
                if not _is_listed(" ".join(words)):
                    self._add(words, j, len(words) == 1 or self.usual.issuperset(words) or self.ordinary(" ".join(words)))
        for key, (j, common) in list(self.names.items()):
            for numbers in (_DIGITS, {digit: word for word, digit in _DIGITS.items()}):
                self._add(tuple(numbers.get(w, w) for w in key), j, common or len(key) < 3 or "years" in key)
        self.longest = max(map(len, self.names), default=0)
        self.surnames = {key[-1] for key in self.names if len(key) == 2}
        self.near: dict[str, set[tuple[str, ...]]] = defaultdict(set)
        self.joined: dict[str, int] = {}
        self.said: dict[tuple[str, ...], tuple[str, ...]] = {}
        for key, (j, common) in self.names.items():
            whole = "".join(key)
            fans = atlas.artists[j].fans
            if fans > (5_000_000 if len(whole) < 6 else 250_000 if len(key) < 2 or len(whole) < 9 else 50_000 if len(whole) < 12 else 10_000):
                if len(key) > 1:
                    self.joined.setdefault(whole, j)
                for spelled in () if common else _without_one(whole):
                    self.near[spelled].add(key)
                if not common and len(whole) >= 8 and (said := tuple(map(_sounding, key))):
                    self.said[said] = max(self.said.get(said, key), key, key=lambda k: atlas.artists[self.names[k][0]].fans)

        self.guests: dict[tuple[str, ...], list[int]] = {}
        for i, credited in enumerate(atlas.credits):
            for name in credited:
                self.guests.setdefault(tokens(name), []).append(i)
        self.duos: dict[int, list[int]] = {}
        for j, a in enumerate(atlas.artists):
            halves = _HALVES.split(a.name)
            for hit in map(self.names.get, map(tokens, halves)) if len(halves) > 1 else ():
                if hit and hit[0] != j:
                    self.duos.setdefault(hit[0], []).append(j)
                    self.duos.setdefault(j, []).append(hit[0])
        self.titles: dict[tuple[str, ...], int] = {}
        fans = np.minimum(atlas.fans, _FAMOUS)
        noted = np.array([len(bare(title)) < len(key) for title, key in zip(atlas.titles, self.keys, strict=True)], dtype=bool)
        own = np.array([_OWN_VERSION.search(title) is not None for title in atlas.titles], dtype=bool)
        known = atlas.pop + 0.12 * np.log10(fans + 1) - atlas.alternate * np.where(own, 0, np.where(noted | atlas.holiday, 0.5, 0.24))
        known += atlas.meant
        keyed = [(-known[i], i, key) for i, key in enumerate(self.keys)]
        keyed += [(0.15 - known[i], i, bare(title)) for i, title in enumerate(atlas.titles)
                  if "(" in title and not atlas.alternate[i]]
        for _, i, key in sorted(keyed, key=lambda x: x[:2]):
            self.titles.setdefault(key, i)
        for i in np.argsort(-known, kind="stable").tolist():
            if _SPELLED.search(atlas.titles[i]):
                self.titles.setdefault(_respelled(atlas.titles[i]), i)
            if not atlas.titles[i].isascii() and (key := _in_letters(atlas.titles[i])):
                self.titles.setdefault(key, i)
        self.songs_of = lru_cache(maxsize=1000)(self._songs_of)
        self.shared_by = lru_cache(maxsize=1000)(self._shared_by)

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
        for other in (False, True):
            for spelled in (self.keys.__getitem__, lambda i: _respelled(self.atlas.titles[i]), lambda i: bare(self.atlas.titles[i]),
                            lambda i: _in_letters(self.atlas.titles[i])):
                for i in songs:
                    if alternate[i] == other:
                        out.setdefault(spelled(i), i)
        out.pop((), None)
        return out

    def _shared_by(self, artist: int) -> dict[tuple[str, ...], int]:
        """Songs of the bands and duos that an artist is in, and those of others that credit them, by title."""
        a, out = self.atlas, {}
        acts = [*filter(None, [a.leader.get(artist)]), *a.bands.get(artist, ()), *self.duos.get(artist, ())]
        for act in acts:
            for key, song in self.songs_of(act).items():
                out.setdefault(key, song)
        for song in sorted(self.guests.get(tokens(a.artists[artist].name), ()), key=lambda i: (a.alternate[i], -a.pop[i])):
            for key in (self.keys[song], bare(a.titles[song])):
                out.setdefault(key, song)
        return out

    def _sung_by(self, artist: int, title: tuple[str, ...]) -> int | None:
        song = self.songs_of(artist).get(title)
        return self.shared_by(artist).get(title) if song is None else song

    def _has(self, artist: int, flag: str) -> bool:
        return flag in self.atlas.artists[artist].common

    def _beside(self, prompt: str) -> Mention | None:
        """A request that is only an artist and one of their songs: "purple rain prince", "Oasis - Wonderwall"."""
        said = _BESIDE_EACH_OTHER.match(prompt) if prompt.count(" ") < 10 else None
        text = re.sub(r"(?<=\w)!(?=\w)", "i", fold(said[1])[0].replace("'", "").replace("&", " and ")) if said else ""
        keys = [tuple(_WORD.findall(w)) for w in text.split()]
        for cut in range(1, len(keys)):
            for first in (True, False):
                name, key = (sum(part, ()) for part in ((keys[:cut], keys[cut:]) if first else (keys[cut:], keys[:cut])))
                hit = self.names.get(name)
                if hit is None or not key or hit[1] and key in self.names or " ".join(key) in _NO_TITLE:
                    continue
                song = self.songs_of(hit[0]).get(key)
                dash = not keys[cut - 1] or not keys[cut]
                certain = dash or len(key) > 2 or not self.ordinary(" ".join(key))
                least = 0.4 if certain else 1.0 if first and len(key) == 1 else 0.7
                if song is not None and self.atlas.pop[song] > least:
                    return Mention(*said.span(1), self.atlas.artists[hit[0]].name, hit[0], self.atlas.titles[song], song, credited=True)
        return None

    def scan(self, prompt: str, asked: Sequence[int] = ()) -> list[Mention]:
        """Every name in a request. `asked` are artists it named before, when this is a change to one."""
        if (both := self._beside(prompt)) is not None:
            return [both]
        song = self.titles.get(tokens(prompt)) if _REFUSING.search(prompt) and tokens(prompt) not in self.names else None
        if song is not None and self.atlas.pop[song] > .5:
            alone = self._famous(prompt, song) or self._nothing_else(prompt, song)
            return [self._song(song, 0, len(prompt))] if alone else []
        text, where = fold(prompt)
        text = re.sub(r"(?<=\w)!(?=\w)", "i", text)
        words = [(m.start(), m.end(), "and" if m[0] == "&" else m[0]) for m in re.finditer(r"[^\W_]+(?:'[^\W_]+)*|&", text)]
        whole = [w.replace("'", "") for *_, w in words]
        plain = [re.sub(r"'s$", "", w).replace("'", "") for *_, w in words]
        said = prompt.split()
        flat = prompt == prompt.lower() or prompt.isupper()
        titled = len(said) > 3 and sum(w[:1].isupper() for w in said) > 0.8 * len(said)
        found: list[Found] = []
        i = 0
        while i < len(words):
            for n in range(min(self.longest, len(words) - i), 0, -1):
                hit = self.names.get(tuple(whole[i:i + n]))
                if hit is None and (hit := self._lookup(plain[i:i + n])) and 1 < n < len(words) - i and any(
                        tuple(whole[j:i + n + 1]) in self.names for j in range(i + 1, i + n)):
                    continue
                if hit is None:
                    continue
                artist, common = hit
                f = Found(i, i + n, where[words[i][0]], where[words[i + n - 1][1] - 1] + 1, artist, False)
                f.sure = self._sure(prompt, f, common and "!" not in prompt[f.start:f.end], flat, titled)
                listed = styles().at(plain, i)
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
        if joined.endswith("esque") and (styled := _ESQUE.fullmatch(joined)):
            return next((hit for end in ("", "s", "es", "le", "les") if (hit := self.names.get((styled[1] + end,)))), None)
        if len(words) > 1 and (near := self.names.get((joined,))):
            if all(w in STOP or w in SKIP for w in words):
                return None
            return near[0], None if self.atlas.artists[near[0]].fans < _KNOWN and not any(map(self._unusual, words)) else True
        if joined in self.joined and (len(words) > 1 or self._unusual(joined)):
            return self.joined[joined], False
        if words[0] in STOP - {"the"} and tuple(words[1:]) in self.names:
            return None
        return self._misspelled(words, joined)

    def _misspelled(self, words: list[str], joined: str) -> tuple[int, bool] | None:
        """A well-known name with one letter off: "artic monkeys", "led zepplin"."""
        words, long = tuple(words), len(words) > 2 and len(joined) >= 10
        if len(joined) < 5 or words[0] in STOP - {"the"} and not long or words[-1] in STOP or min(len(words[0]), len(words[-1])) < 2:
            return None
        unusual = any(map(self._unusual, words))
        if foreign(joined) or not unusual and (len(words) < 2 or len(words) == 2 and (min(map(len, words)) < 4 or self.ordinary(" ".join(words)))):
            return None
        keys = {key for spelled in _without_one(joined) for key in self.near.get(spelled, ())
                if unusual or len(key) == len(words) and key[-1] == words[-1]
                or len(key) == len(words) and key[:-1] == words[:-1] and (
                    len(words) > 2 or self.atlas.artists[self.names[key][0]].fans > _KNOWN)}
        if len(joined) == 5:
            keys = {key for key in keys if sorted("".join(key)) == sorted(joined)}
        keys = {key for key in keys if key[0][0] == joined[0] and abs(len(key) - len(words)) < 2 and one_off("".join(key), joined)
                and (len(key) == len(words) > 1 or "".join(key).rstrip("s") != joined.rstrip("s"))}
        best = max(keys, key=lambda key: self.atlas.artists[self.names[key][0]].fans, default=None)
        best = best or self._sounds_like(words, unusual)
        return self.names[best] if best else None

    def _sounds_like(self, words: tuple[str, ...], unusual: bool) -> tuple[str, ...] | None:
        """The famous name that these words sound like: "brittany spears", "lauren hill", "the cranberrys"."""
        said = tuple(map(_sounding, words))
        key, clear = self.said.get(said), unusual and len("".join(said)) >= 6
        if key is None or len(words) == 1 and not (clear and len(words[0]) >= 9) or min(map(len, words)) < 3:
            return None
        if not unusual and any(a != b and (abs(len(a) - len(b)) > 1 or self.ordinary(b)) for a, b in zip(key, words, strict=True)):
            return None
        return key if clear or key[-1] == words[-1] and len(key[-1]) > 3 or unusual and key[0] == words[0] != "the" else None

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
            return False
        if nickname and tokens(name) == own[:1] and (surname := _SURNAME.match(after)):
            if all(map(self._unusual, (surname[1].lower(), re.sub("z$", "s", surname[1].lower())))):
                return False
        mine = _MINE.search(before)
        if not common and mine and size == 1 and _THE.search(before) and _PLURAL.search(name) and _AFTER.match(after):
            return True
        if not common and name.startswith("the ") and name.islower() and self.atlas.artists[f.artist].fans < _LITTLE_KNOWN and (
                size == 2 or self.usual.issuperset(tokens(name))):
            return False
        if not common and size == 1 and self.atlas.artists[f.artist].fans < _LITTLE_KNOWN and _LONGER_NAME.search(before):
            return False
        if not common:
            if mine and size == 1 and not (_SHOW.match(after) and tokens(name) in self.names):
                return False
            return not (nickname and _PROPER.match(after) or (nickname or size == 1) and _within(prompt, f))
        if not mine and not titled and self._owns(prompt, f):
            return True
        if flat or titled or _LABEL.match(after) or _CAPITAL_BEFORE.search(before) or _CAPITAL_AFTER.match(after):
            return False
        capital = all(w[:1].isupper() or w[:1].isdigit() for w in re.findall(r"\w+", name) if w not in ("and", "the", "of"))
        first = not before or before.rstrip().endswith((".", "!", "?"))
        if first and size == 1 and name.lower() in _HAIL:
            return False
        shouted = self._shouted(prompt, f)
        return bool(capital and (not first or size > 1 or shouted or name.isupper() or _AFTER.match(after)) and not mine
                    and (shouted or not _PLACE.search(before)))

    def _shouted(self, prompt: str, f: Found | Mention) -> bool:
        name = re.sub(r"['’]s?$", "", prompt[f.start:f.end])
        return f.artist is not None and len(name) > 3 and name.isupper() and name == self.atlas.artists[f.artist].name and not prompt.isupper()

    def _owns(self, prompt: str, f: Found) -> bool:
        name = re.sub(r"['’]s?$", "", prompt[f.start:f.end])
        owns = name != prompt[f.start:f.end] or re.match(r"['’]", prompt[f.end:])
        if not owns or not _OWNED.match(prompt, f.end):
            return False
        known = self.atlas.artists[f.artist].fans > _HEARD_OF
        if name.islower():
            return known and not self.ordinary(name)
        return name[:1].isupper() and (known or " " in name or len(name) > 2 and name.isupper() and not prompt.isupper())

    def _confirm(self, prompt: str, words: list, where: list[int], found: list[Found], asked: Sequence[int]) -> list[Mention]:
        """Decide which everyday words are names after all, and read what each name is credited with."""
        found = [f for f in found if not _AGAIN.search(prompt, 0, f.end) and not self._sounds(prompt, f)
                 and not (prompt[f.start:f.end].lower() in styles() and not _FROM_THEM.search(prompt, 0, f.start))
                 and (not re.fullmatch(r"\d\d?", prompt[f.start:f.end]) or _ENDS.match(prompt[f.end:]))
                 and not (prompt[f.start:f.end] in _NO_NAMES and not _CREDITED.search(prompt[:f.start]))
                 and not (f.last - f.first == 1 and prompt[f.start:f.end].islower() and _COMPOUND.search(prompt, 0, f.start))]
        found = [f for f in found if not re.fullmatch(rf"(?:{'|'.join(_NOT_OWNERS)})['’]?s?", prompt[f.start:f.end], re.I)
                 or not re.search(r"['’]s?$", prompt[f.start:f.end]) and not re.match(r"['’]", prompt[f.end:])]
        for f in found:
            before, after = prompt[:f.start], prompt[f.end:]
            number = re.fullmatch(r"\d\d?", prompt[f.start:f.end])
            credited = _CREDITED.search(before)
            if prompt[f.start:f.end] in ("him", "them", "her", "it", "us") or _IDIOM.search(prompt, 0, f.end) or credited and credited[1] and not _PLURAL.search(prompt[f.start:f.end]):
                credited = None
            if not f.sure and not number and (credited and _AFTER.match(after) or _IN_THEIR.search(before) and _MOULD.match(after)):
                f.sure = True
            elif not f.sure and _SONGS_FROM.search(before) and _ENDS.match(after):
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
                for f in group:
                    f.sure = f.sure or not listed or self._joined(prompt, f)
        mentions = [self._credit(prompt, f, words, where) for f in found if f.sure and not self._someone(prompt, f, found)]
        mentions = [self._with_guests(prompt, m, mentions[k + 1:]) for k, m in enumerate(mentions)]
        mentions = self._by_a_guest(prompt, mentions)
        longest = [m for m in mentions if not any(
            o.start <= m.start and m.end <= o.end and o.end - o.start > m.end - m.start for o in mentions)]
        out = self._titles_refused(prompt, self._titles_capital(prompt, self._titles_alone(prompt, longest)), asked)
        theirs = {m.artist for m in out if m.title}
        for f in found:
            if f.sure is False and f.artist in theirs and not any(m.start < f.end and f.start < m.end for m in out):
                out.append(Mention(f.start, f.end, self.atlas.artists[f.artist].name, f.artist))
        return share_likes(prompt, sorted(out, key=lambda m: m.start))

    def _sounds(self, prompt: str, f: Found) -> bool:
        """Whether a name is only a part of a sound: "boom-bap", "like nu-metal", but not "like hans zimmer style"."""
        said, own = split(prompt[f.start:f.end]), tokens(self.atlas.artists[f.artist].name)
        joined = re.search(r"\w[\w-]*-$", prompt[:f.start])
        if joined and _sound(prompt, joined.start(), f.end):
            return True
        size = _sound(prompt, f.start, f.end) if _LIKE.search(prompt, 0, f.start) else 0
        return size > len(said) and (len(own) == 1 or own != tuple(said)) or bool(size) and self.atlas.artists[f.artist].fans < _KNOWN

    def _counted(self, prompt: str, f: Found) -> bool:
        """"Future songs", "sad prince songs" and "pink type beats", but not "first kiss songs" or "train songs"."""
        before, after = prompt[:f.start], prompt[f.end:]
        name, famous = prompt[f.start:f.end].lower(), self.atlas.artists[f.artist].fans > _KNOWN
        counted = _COUNTED.match(after) or _EVERY.search(before) and _ONE_SONG.match(after)
        if not counted or name in _DIGITS or name == "band" or re.fullmatch(r"(?:19|20)\d\d", name):
            return False
        if not _introduced(before) or _within(prompt, f):
            return False
        subject = topic_names().at(split(name), 0)
        if subject and name in roots(subject[1]):
            return bool(_EARLY.search(before) or famous and _BEFORE.search(before or ","))
        return famous or not self.ordinary(name) or bool(_BEFORE.search(before or ","))

    def _refused(self, prompt: str, f: Found) -> bool:
        name, fans = prompt[f.start:f.end].lower(), self.atlas.artists[f.artist].fans
        if fans < 300_000 and name == prompt[f.start:f.end]:
            return False
        said = _REFUSED.search(prompt[:f.start]) or fans > _KNOWN and _DISLIKED.search(prompt[:f.start])
        return bool(said and _ENDS.match(prompt[f.end:]) and name not in styles() and name not in phrases())

    def _covered(self, prompt: str, f: Found) -> bool:
        """"Queen covers" and "covers of kiss"."""
        if not (_COVERED.match(prompt[f.end:]) or _COVERS_OF.search(prompt[:f.start])):
            return False
        return self.atlas.artists[f.artist].fans > _HEARD_OF or not self.ordinary(prompt[f.start:f.end])

    def _joined(self, prompt: str, f: Found) -> bool:
        """Whether an everyday word joined to a name is one too, but neither "strings, Bach" nor the half of "Black Thought"."""
        if self.atlas.artists[f.artist].fans >= _KNOWN:
            return True
        after = prompt[f.end:]
        if prompt[f.start:f.end].islower():
            return _AFTER.match(after) is not None and not self._has(f.artist, "s")
        return not _PROPER.match(after)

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
        sound = any(self._has(f.artist, "s") for f in group)
        if _THE_BAND.search(before) and _AFTER.match(after) and not (sound and names[0].islower() and not re.search(r"\bthe \w+\s+$", before)) or after.startswith(
                (" the band", " the singer", " the rapper", " the group")):
            return True
        liked = max(self.atlas.artists[f.artist].fans for f in group)
        play = _PLAY.search(before) or liked > _HEARD_OF and _PLAY_SOME.search(before)
        famous = liked > _KNOWN
        sound = sound and not (play and liked > _HEARD_OF)
        if whole and (play or not before.strip()) and not any(
                x in STOP or x.isdigit() and len(x) != 3 or not famous and x in styles() or liked < _HEARD_OF and x in phrases()
                for x in names) and not sound:
            return True
        if not before.strip() and _BUT_NOT.match(after) and liked > _HEARD_OF and not any(
                x in STOP or x in phrases() or x in styles() or x in topic_names() for x in names):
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
        return any(word and word.lower() in self.surnames and not self.ordinary(word) for word in following.groups())

    def _credit(self, prompt: str, f: Found, words: list, where: list[int]) -> Mention:
        """Extend "TITLE by ARTIST" to cover the title."""
        lo, hi, artist = f.start, f.end, f.artist
        name = self.atlas.artists[artist].name
        by = _BY.search(prompt[:lo])
        titles = self.songs_of(artist)
        if not by and (theirs := self._that_one(prompt, f, words, where)):
            return theirs
        if not by:
            style = _STYLED.match(prompt[hi:])
            like = bool(style or prompt[lo:hi].lower().endswith("esque") or _LIKE.search(prompt[:lo]) or re.match(r"[\s-]+type\b", prompt[hi:], re.I))
            hi += style.end() if style else 0
            lo = beside.start() if (beside := _BESIDES.search(prompt[:lo])) else lo
            owned = re.match(r"\s+[\"“']?", prompt[hi:])
            if owned and (like or re.search(r"['’]s?$", prompt[lo:hi])):
                rest = list(re.finditer(r"\S+", prompt[hi + owned.end():]))[:8]
                for n in range(len(rest), 0, -1):
                    raw = prompt[hi + owned.end():hi + owned.end() + rest[n - 1].end()].rstrip(" .,!?\"'”’")
                    if (song := titles.get(tokens(raw))) is not None and raw[:1].isupper():
                        return Mention(lo, hi + owned.end() + rest[n - 1].end(), name, artist, self.atlas.titles[song], song, credited=True)
            return Mention(lo, hi, name, artist, like=like)
        stop = f.first - 1
        flat = [w.replace("'", "") for _, _, w in words[:stop]]
        if len(flat) > 1 and flat[-1] in _RECORDING and all(
                self._sung_by(artist, tuple(flat[a:])) is None for a in range(max(0, stop - 14), stop)):
            stop -= 1
            by = re.compile(r"\s+\w+\s+by\s+$", re.I).search(prompt[:lo]) or by
        for a in range(max(0, stop - 14), stop):
            if (song := self._sung_by(artist, tuple(flat[a:stop]))) is not None:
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
            start = None
        else:
            clause = max((m.end() for m in re.finditer(r"[,;:.!?\n]\s*", left)), default=0)
            cues = [clause + m.end() for m in re.finditer(_CUE.pattern.replace("$", ""), left[clause:], re.I)]
            start = max(cues, default=clause if len(left[clause:].split()) <= 8 else None)
        while start and (part := _CAPITAL_PART.search(left[:start])) and not re.search(r"\b[a-z]{4,}", left[start:]):
            start = part.start(1)
        title = left[start:].strip(" \"'“”‘’") if start is not None else ""
        if not title:
            return Mention(lo, hi, name, artist)
        everyday = title[1:] == title[1:].lower() and (re.search(rf"\b{_MUSIC}\b", title, re.I) or self.ordinary(title))
        if not quote and everyday:
            return Mention(lo, hi, name, artist, like=bool(_LIKE.search(prompt[:start])))
        return Mention(start, hi, name, artist, title, credited=True)

    def _that_one(self, prompt: str, f: Found, words: list, where: list[int]) -> Mention | None:
        """A song told apart from others by its singer: "Harvest Moon, the Neil Young one"."""
        one, the = _ONE_OF_THEIRS.match(prompt, f.end), _THE_ONE.search(prompt, 0, f.start)
        if not one or not the:
            return None
        before = [k for k in range(f.first) if where[words[k][1] - 1] < the.start()]
        flat, best = [words[k][2].replace("'", "") for k in before], None
        for a in range(len(flat)):
            for b in range(len(flat), a, -1):
                song = self._sung_by(f.artist, tuple(flat[a:b]))
                start = where[words[a][0]]
                if song is not None and (b == len(flat) or prompt[start].isupper()) and (best is None or b - a > best[0]):
                    best = b - a, start, song
        if best is None:
            return None
        return Mention(best[1], one.end(), self.atlas.artists[f.artist].name, f.artist, self.atlas.titles[best[2]], best[2], credited=True)

    def _with_guests(self, prompt: str, m: Mention, others: list[Mention]) -> Mention:
        """A song with everybody it's credited to: "Shallow by Lady Gaga and Bradley Cooper"."""
        if not m.title or not m.credited:
            return m
        after = next((o for o in others if o.start >= m.end), None)
        if m.song is None and after and not after.title and after.artist is not None and _WITH_WHOM.fullmatch(prompt[m.end:after.start]):
            song = self._sung_by(after.artist, tokens(m.title))
            return replace(m, end=after.end) if song is None else replace(m, end=after.end, name=after.name, artist=after.artist, title=self.atlas.titles[song], song=song)
        if m.song is None:
            return m
        singers = {tokens(self.atlas.artists[self.atlas.owner[m.song]].name), *map(tokens, self.atlas.credits[m.song])}
        told = " " + " ".join(_WORD.findall(fold(self.atlas.titles[m.song])[0])) + " "
        while more := _WITH_WHOM.match(prompt, m.end):
            said = [more.end() + w.end() for w in re.finditer(r"\S+", prompt[more.end():more.end() + 60])][:6]
            for end in reversed(said):
                end = more.end() + len(prompt[more.end():end].rstrip(" .,!?:;"))
                key = tokens(re.sub(r"['’]s$", "", prompt[more.end():end]))
                known = self.names.get(key)
                if key and (key in singers or f" {' '.join(key)} " in told or known and tokens(self.atlas.artists[known[0]].name) in singers):
                    m = replace(m, end=end)
                    break
            else:
                break
        return m

    def _by_a_guest(self, prompt: str, mentions: list[Mention]) -> list[Mention]:
        """A song by somebody the atlas only knows as a guest or under a joint name: "Leave the Door Open by Silk Sonic"."""
        for by in re.finditer(r"\s+by\s+(?=\S)", prompt, re.I):
            if any(m.start < by.end() < m.end for m in mentions):
                continue
            said = [by.end() + w.end() for w in re.finditer(r"\S+", prompt[by.end():by.end() + 60])][:5]
            for end in reversed(said):
                end = by.end() + len(prompt[by.end():end].rstrip(" .,!?:;"))
                songs = self.guests.get(tokens(prompt[by.end():end]))
                if not songs:
                    continue
                titles = {key: i for i in sorted(songs, key=self.atlas.pop.__getitem__) for key in (self.keys[i], bare(self.atlas.titles[i]))}
                for word in re.finditer(r"\S+", prompt[:by.start()]):
                    if (song := titles.get(tokens(prompt[word.start():by.start()]))) is not None:
                        owner = int(self.atlas.owner[song])
                        m = Mention(word.start(), end, self.atlas.artists[owner].name, owner, self.atlas.titles[song], song, credited=True)
                        return sorted([m, *(x for x in mentions if x.end <= m.start or m.end <= x.start)], key=lambda x: x.start)
        return mentions

    def _titles_capital(self, prompt: str, mentions: list[Mention]) -> list[Mention]:
        """A title that only its capitals give away: "I've had Call Me Maybe on repeat"."""
        said = list(re.finditer(r"\S+", prompt))
        if not said or sum(w[0][:1].isupper() for w in said) > 0.8 * len(said) and len(said) > 3:
            return mentions
        taken, at = [(m.start, m.end) for m in mentions], 0
        while at < len(said):
            for n in range(min(8, len(said) - at), 0, -1):
                start = said[at].start() + len(said[at][0]) - len(said[at][0].lstrip("\"“‘(['"))
                end = start + len(prompt[start:said[at + n - 1].end()].rstrip(" .,!?:;\"”’)]"))
                end += prompt[end:end + 1] == "." and re.search(r"(?:^|\W)(?:\w\.)+\w$", prompt[start:end]) is not None
                song = self.titles.get(tokens(prompt[start:end])) if not any(a < end and start < b for a, b in taken) else None
                if song is not None and self._capital(prompt, start, end, song, mentions):
                    mentions, at = [*mentions, self._song(song, start, end)], at + n - 1
                    break
            at += 1
        return sorted(mentions, key=lambda m: m.start)

    def _titles_listed(self, prompt: str) -> list[Mention]:
        """A request that only lists titles: "Dreams, Landslide and Rhiannon"."""
        items = [m.span(1) for m in re.finditer(r"([^,;+&\n]+?)\s*(?:,\s*(?:and\b)?|;|\+|&|\n|\band\b|[.!?]?\s*$)\s*", prompt)]
        songs = [self.titles.get(tokens(prompt[a:b])) for a, b in items]
        raw = [prompt[a:b] for a, b in items]
        if len(items) < 2 or None in songs or tokens(prompt) in self.titles or any(self.atlas.pop[song] < .4 or not said[:1].isupper() or said in styles() for song, said in zip(songs, raw, strict=True)):
            return []
        telling = any(not self.ordinary(said) and said not in topic_names() or said.count(" ") > 1 and self.atlas.pop[song] > .5
                      for song, said in zip(songs, raw, strict=True))
        return [self._song(song, a, b) for song, (a, b) in zip(songs, items, strict=True)] if telling else []

    def _capital(self, prompt: str, start: int, end: int, song: int, mentions: list[Mention]) -> bool:
        """Whether capitalized words are a title here, and neither a place, an occasion nor part of a longer name."""
        raw, before, after = prompt[start:end], prompt[:start], prompt[end:]
        words = re.findall(r"[^\s,/&-]+", raw)
        big = [w[:1].isupper() or w[:1].isdigit() or w[:1] in "'’" for w in words]
        if not words or not big[0] or not big[-1] or sum(big) < max(1, len(words) - 2) or not re.search(r"[^\W\d_]\W?[^\W\d_]", raw):
            return False
        listed = any(m.title and m.end <= start and _NEXT.fullmatch(prompt[m.end:start]) for m in mentions)
        cued = _PLAYED_ON.match(after) or _THAT_SONG.search(before) or listed
        if not (before.strip() or after.strip(" .!?") or self.atlas.pop[song] >= .4):
            return False
        if len(words) == 1 and not (cued and (self.atlas.pop[song] > .3 or not self.ordinary(raw))):
            return False
        plain = self.ordinary(raw) and not (len(words) > 2 and self.atlas.pop[song] > .7)
        if not cued and (self.atlas.pop[song] < .3 or plain or any(raw in table for table in (phrases(), styles(), topic_names()))):
            return False
        if _LONGER_NAME.search(before) and before.count(" ") > 1 or re.match(r"['’]s\b", after) or _BY.search(before) or not cued and (_PROPER.match(after) or _IN_A_PLACE.search(before)):
            return False
        return len(words) > 1 or re.fullmatch(r"(?:\w\.)+\w?", raw) is not None or bool(cued)

    def _titles_alone(self, prompt: str, mentions: list[Mention]) -> list[Mention]:
        """"Something like Bohemian Rhapsody": a well-known title after a comparison, in quotes, or on its own."""
        if all(m.title for m in mentions) and (listed := self._titles_listed(prompt)):
            return listed
        for pattern in (_ALONE, _FIRST_NAMED):
            alone = pattern.match(prompt)
            song = self.titles.get(tokens(alone[1])) if alone else None
            inside = [m for m in mentions if not m.title and alone and m.end <= alone.end(1) and (
                m.end - m.start < len(alone[1]) - 1 or self._better_as_song(prompt, m, mentions))]
            if song is not None and not _CURE_FOR.match(prompt) and len(inside) == len(mentions) and (
                    self._famous(alone[1], song) or self._nothing_else(prompt, song)):
                return [self._song(song, *alone.span(1))]
        spans = [(*m.span(1), True) for m in _QUOTED.finditer(prompt)]
        spans += [(*m.span(1), False) for m in _COMPARED.finditer(prompt) if not _NOT_COMPARED.search(prompt[:m.start(1)] + "\0" + m[1])]
        for at, stop, quoted in spans:
            while at < stop:
                at += len(prompt[at:stop]) - len(prompt[at:stop].lstrip())
                named = next((m for m in mentions if m.start <= at < m.end), None)
                if named and not named.title and self._better_as_song(prompt, named, mentions):
                    mentions, named = [m for m in mentions if m is not named], None
                title = None if named and named.title else self._title(prompt, at, stop, quoted, mentions)
                if title is not None:
                    mentions = [m for m in mentions if m.end <= title.start or title.end <= m.start] + [title]
                if (last := title or named) is None:
                    break
                more = _NEXT.match(prompt[last.end:stop])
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
            capital = " " in raw and all(w[:1].isupper() for w in raw.split()) and not self.ordinary(raw)
            if song is not None and key not in self.names and (capital or self._well_known(raw, song)):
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

    def _nothing_else(self, prompt: str, song: int) -> bool:
        """Whether a whole request is a well-known title: "dancing queen" and "take on me", but not "lonely day"."""
        raw = " ".join(re.findall(r"[\w'&-]+", prompt.lower()))
        words, tables = raw.split(), (phrases(), styles(), topic_names())
        title = tokens(raw) in (self.keys[song], bare(self.atlas.titles[song]))
        artist = self.names.get(tokens(raw))
        if artist and self.atlas.fans[song] < 100 * self.atlas.artists[artist[0]].fans:
            return False
        if not words or not title or self.atlas.holiday[song] or raw in styles() or raw in _HAIL:
            return False
        if self.atlas.alone[song] or raw in phrases() or raw in topic_names():
            return bool(self.atlas.alone[song])
        said = split(raw)
        if said[0] in ("i", "im") and len(said) < 5 and any((hit := phrases().at(said, i)) and hit[0] > 1 for i in range(len(said))):
            return False
        telling = [w for w in words if w not in STOP]
        known = [w for w in telling if w in _BROAD or any(w in table for table in tables)]
        if not telling:
            least = 1 if words[0] in _OPEN else .85
        elif len(known) < len(telling):
            least = (.6 if len(words) < 4 else .4) + (.1 if known else 0)
        elif len(known) > 1 and words[-1] not in _BROAD:
            least = .8 if len(words) < 4 else .6
        else:
            least = 1
        return bool(self.atlas.pop[song] >= least)

    def _is_one(self, raw: str, song: int) -> bool:
        """Whether everyday words after "songs like" are a well-known title: "flowers", "fast car", but not "summer"."""
        several = " " in raw
        listed = raw.lower() in styles() or not several and raw.lower() in phrases()
        return bool(self.atlas.alone[song] or not listed and self.atlas.pop[song] >= (.85 if several else .8))

    def _plainly(self, raw: str, song: int) -> bool:
        """Whether two words in lower case are a well-known title and nothing else: "billie jean", but not "good times"."""
        listed = any(raw.lower() in table for table in (phrases(), styles(), topic_names()))
        return bool(self.atlas.pop[song] >= .7 and not listed and split(raw)[0] not in _VAGUE)

    def _theirs(self, key: tuple[str, ...], mentions: list[Mention]) -> int | None:
        """A song by one of the artists named: "Adele songs like Hello"."""
        songs = (self.songs_of(m.artist).get(key) for m in mentions if m.artist is not None and not m.title)
        return next((song for song in songs if song is not None), None)

    def _better_as_song(self, prompt: str, named: Mention, mentions: list[Mention]) -> bool:
        """"Songs like September" means the hit, not the much less known singer called September."""
        if self._shouted(prompt, named):
            return False
        key = tokens(prompt[named.start:named.end])
        theirs = self._theirs(key, [m for m in mentions if m is not named])
        song = self.titles.get(key) if theirs is None else theirs
        if song is None or named.artist is None or re.search(r"\b(?:artists?|bands?|singers?|rappers?|groups?)\s+\S+\s*$", prompt[:named.start], re.I):
            return False
        artist = self.atlas.artists[named.artist]
        ratio = (self.atlas.fans[song] + 1) / (artist.fans + 1)
        return bool(self.atlas.pop[song] >= (.75 if theirs is None else .4) and (ratio > 100 or (ratio > 10 and "w" in artist.common and artist.fans < 120_000)))

    def _title(self, prompt: str, at: int, stop: int, quoted: bool, mentions: list[Mention]) -> Mention | None:
        """The longest song title starting here, if it reads like one."""
        by = [at + m.start() for m in re.finditer(r"\bby\s+\S", prompt[at:stop], re.I)]
        if quoted and re.match(r".?\s*by\s+\S", prompt[stop:], re.I):
            return None
        pieces = list(re.finditer(r"\S+", prompt[at:stop]))
        for n in range(len(pieces), 0, -1):
            raw = prompt[at:at + pieces[n - 1].end()].rstrip(" .,!?\"'")
            key = tokens(raw)
            song = self._theirs(key, mentions)
            song = self.titles.get(key) if song is None else song
            if song is None or _A_DECADE.fullmatch(raw) or not quoted and _sound(prompt, at, at + len(raw)):
                continue
            size, end = len(raw.split()), at + len(raw)
            if by and by[-1] >= end:
                return None
            capital = sum(w[:1].isupper() or w[:1].isdigit() for w in raw.split()) >= max(1, size - 2)
            covered = [m for m in mentions if m.start < end and at < m.end]
            if covered and not (size >= 2 and (capital or size > 2 or self._plainly(raw, song)) and all(at <= m.start and m.end <= end for m in covered)
                                and len(tokens(raw)) > max(len(tokens(prompt[m.start:m.end])) for m in covered)):
                continue
            after = prompt[end:]
            if size == 1 and not quoted and (_PROPER.match(after) or re.match(rf"\s+{_MUSIC}\b", after, re.I)):
                continue
            likened = size == 1 and _SONGS_LIKE.search(prompt[:at]) and not self.ordinary(raw)
            asked = (_SONGS_LIKE if size > 1 else _A_SONG_LIKE).search(prompt[:at]) and self._is_one(raw, song)
            plain = (asked or (size == 2 or likened) and self._plainly(raw, song)) and _TITLE_ENDS.match(after)
            famous = plain or capital and self.atlas.pop[song] > (.6 if len(raw) > 3 else .75) or self._famous(raw, song)
            if not quoted and not capital and (_I_FEEL.search(prompt[:at]) or self.ordinary(raw) and _FEELS.search(prompt[:at])):
                continue
            if quoted or famous or size >= 2 and (capital or size >= 3):
                return self._song(song, at, end)
        return None


_FROM_THEM = re.compile(r"\b(?:by|from|like|love|artists?|bands?|singers?|rappers?|the)\s+$|[\"“‘']$", re.I)
_ADJECTIVE = re.compile(r"^\w+(?:(?<!countr)y|ish)$")
_HAIL = frozenset("hello hi hey yo help please thanks sorry morning evening whatever title test true".split())


def _sound(prompt: str, start: int, end: int) -> int:
    """How many words from here on name a sound, if they go at least up to `end`: "nu-metal", "rock and roll"."""
    said, hit = prompt[start:end], styles().at(split(prompt[start:start + 60]), 0)
    if not hit or not said.islower() or hit[0] < len(split(said)) or hit[0] == 1 and _ADJECTIVE.match(said):
        return 0
    return hit[0]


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


def _shorter(name: str) -> list[tuple[str, ...]]:
    """What a band is called for short: "Enanitos Verdes" without its Los, "Vince Guaraldi" without his Trio."""
    out, words = [], tokens(name)
    if len(words) > 1 and words[0] in _ARTICLES and (len(words) > 2 or len(words[1]) > 3):
        out.append(words[1:])
    front = tokens(_BACKING.sub("", name))
    front = front[1:] if front[:1] == ("the",) else front
    if len(front) > 1 and len(front) < len(words) - (words[0] == "the"):
        out.append(front)
    return out


def _in_letters(title: str) -> tuple[str, ...]:
    """The English half of a title in another script: "Replay" of "누난 너무 예뻐 Replay"."""
    plain = re.sub(r"[^\x00-\u024f\u2010-\u2027]+", " ", title)
    return tokens(plain) if plain != title and re.search(r"[A-Za-z]{2}", plain) else ()


def _introduced(before: str) -> bool:
    """Whether what stands before "queen songs" leaves queen a name: "best", "sad" and "80s" do, "drag" and "back to the" don't."""
    if _BEFORE.search(before or ",") or before.rstrip()[-1:] in tuple(".!?\n"):
        return True
    word = split(before)[-1]
    if word == "the":
        return not re.search(r"\b(?:to|of|in)\s+the\s+$", before, re.I)
    hit = phrases().at([word], 0)
    return bool(word in STOP - _MEANS_A_KIND or word in _TOLD or re.fullmatch(r"(?:19|20)?\d0s", word) or hit and hit[1].cues[0] in vocab.DESCRIPTIVE)


_SOUNDS_AS = (("ph", "f"), ("ck", "k"), ("x", "ks"), ("gn", "n"), ("ce", "se"), ("ci", "si"), ("cy", "sy"), ("c", "k"), ("z", "s"))


@lru_cache(maxsize=50_000)
def _sounding(word: str) -> str:
    """Roughly how a word sounds: "dillan" and "dylan", "hendricks" and "hendrix"."""
    for letters, sound in _SOUNDS_AS:
        word = word.replace(letters, sound)
    return word[:1] + re.sub(r"(.)\1+", r"\1", re.sub(r"[aeiouyhw]", "", word[1:]))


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
            shared = after and after.covered and _JOINED.fullmatch(prompt[m.end:after.start])
            if of or by or shared:
                m = replace(m, start=of.start() if of else m.start, end=by.end() if by else m.end, covered=True)
            elif _NEXT_ONE.search(prompt, start, m.start):
                m = replace(m, like=True)
            else:
                m = _dated(prompt, m, start, end)
        out.insert(0, m)
    for k in range(1, len(out)):
        if out[k - 1].covered and not out[k].title and _JOINED.fullmatch(prompt[out[k - 1].end:out[k].start]):
            out[k] = replace(out[k], covered=True)
    return out


def _dated(prompt: str, m: Mention, start: int, end: int) -> Mention:
    """A name with the years of theirs it's about: "old songs by Drake", "early Coldplay", "the first two Queen albums"."""
    if _NOT_WORKS.match(prompt, m.end) or _DIED.search(prompt, start, m.start):
        return m
    if after := _YEARS_AFTER.match(prompt, m.end, end):
        return replace(m, end=after.end(), part=after.lastgroup)
    if before := _YEARS_BEFORE.search(prompt, start, m.start):
        if _BOTH.search(prompt, start, before.start()):
            return m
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
    if _MORE.search(prompt):
        out = [m if m.title or m.collection else replace(m, like=True) for m in out]
    for k in reversed(range(1, len(out))):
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
    """Words that look like an artist the atlas doesn't have. `weak`: only for being odd words."""

    name: str
    like: bool
    start: int
    end: int
    weak: bool = False


_CLAUSE = re.compile(r"\s*(?:[,;:.!?()\n\"“”]|\b(?:and|or|but|for|with|while|when|to|that|in|on|at|from|x|vs|because|so|then|plus|minus|not|no)\b)", re.I)
_CREDIT = re.compile(r"\b(?:by|(?<!would )(?<!'d )(?<!’d )like|similar to|vein of|style of|spirit of|fans? of|inspired by|reminds? me of)\s+"
                     r"(?!(?:a|an|my|i|you|it|this|that|when|we)\b)", re.I)
_ALSO = re.compile(r"\s*(?:,\s*(?:(?:and|or)\b)?|&|\b(?:and|or)\b)\s*(?!the\b)", re.I)
_CAPITALS = re.compile(r"(?<![\w'-])[A-Z0-9][\w$'’.&!-]*(?:\s+(?:(?:of|the|and the|&)\s+)?[A-Z0-9][\w$'’.&!-]*)*")
_SENTENCE = re.compile(r"(?<=[a-z]{2})(?<!\b[Mm]r)(?<!\b[Dd]r)(?<!\b[Ss]t)(?<!\bft)(?<!\bvs)[.!]\s+")
_FIRST = STOP | SKIP - {"the"} | {"play", "add", "queue", "put", "include", "no", "not", "without", "skip", "avoid", "except", "mostly", "maybe", "if", "fully",
                                  "whats", "whos", "wheres", "hows", "whatever", "whichever", "whoever", "next", "got", "surprise", "recommend", "suggest"}
_LOCATED = re.compile(r"(?<!songs )(?<!music )(?<!tracks )(?<!stuff )(?<!something )(?<!anything )(?<!believe )(?<!interested )\b(?:in|at|near|down|across|along|crossing|through|around|over|outside|"
                      r"leaving|visiting|from|to)\s+(?:(?:the|our|my|old|downtown|north|south|east|west)\s+)*$", re.I)
_PLACE_AFTER = re.compile(r"\s+(?:scene|hall|river|street|avenue|boulevard|beach|valley|coast|city|town|county|island|mountains?|airport|stadium|festival)\b", re.I)
_PEOPLE = re.compile(r"[A-Z][a-z]+(?:ian|ean|nese|lese|guese|ish)|Swahili|Yoruba|Igbo|Zulu|Xhosa|Hausa|Amharic|Arabic|Hindi|Urdu|Punjabi|Bengali|Tamil|Telugu|Farsi|Thai|Malay|Tagalog|"
                     r"Hebrew|Greek|Czech|Dutch|French|German|Welsh|Gaelic|Icelandic|Quechua|Kurdish|Cantonese|Mandarin|Creole|Catalan|Basque|Pashto|Wolof")
_ORDINAL = re.compile(r"\d+(?:st|nd|rd|th)", re.I)
_YEARS = re.compile(r"(?:\s+['’]?(?:\d\d|\d{4})['’]?s)+$", re.I)


_SOUNDS = re.compile(r"(?<!\w)['’]?(?:\d{2}|\d{4})['’]?s\b|\b\d+\s?bpm\b|\b(?:(?:fe)?males?|vocals?|singers?|lyrics|instrumentals?|tempo|samples?|drops?|"
                     r"choruses|harmonies|basslines?|bass|beats?|drums?|guitars?|synths?|strings?|horns?|classics|bangers|hits|set)\b", re.I)
_PIECES = re.compile(r"\b(?:duets?|collab(?:oration)?s?|mash-?ups?|demos?|outtakes|(?:inter|pre)ludes?|overtures?|intros?|outros?|openers?|"
                     r"closers?|encores?|earworms?|riffs?|hooks?|jingles?|scores?|themes?|freestyles?)\b", re.I)


_OPENS = re.compile(r"\s*(?:(?:play|some|more|just|only|the best of)\s+)*((?:[^\W\d_][\w'’&.-]*\s+){0,2}?[^\W\d_][\w'’&.-]*)\s*"
                    r"(?=[.!?]?$|\b(?:for|vibes?|type|radio|but|with|instead)\b)", re.I)


def guesses(prompt: str, mentions: list[Mention], everyday: Container[str], explained: Callable[[str], bool]) -> list[Guess]:
    """Possible names, most likely first: credited or compared to, quoted, capitalized, then odd words that a request opens with."""
    taken = [(m.start, m.end) for m in mentions]
    big = [w[:1].isupper() for w in re.findall(r"[^\W\d_][\w'’&-]*", prompt) if w.lower() not in SKIP and w.lower() not in STOP]
    shout = prompt == prompt.upper() or len(big) > 2 and all(big) and explained(_SOUNDS.sub("song", prompt))
    found: dict[str, Guess] = {}

    def add(lo: int, hi: int, evidence: bool, weak: bool = False) -> bool:
        while lo < hi and prompt[lo] in " .,!?\"'“”":
            lo += 1
        while lo < hi and prompt[hi - 1] in " .,!?\"'“”":
            hi -= 1
        hi -= len(years[0]) if (years := _YEARS.search(prompt[lo:hi])) else 0
        text = prompt[lo:hi]
        words = tokens(text)
        if _OF_THEIRS.search(prompt[:lo]) and _ERA_OF.match(prompt, hi):
            return False
        if _ORDINAL.fullmatch(text) or not evidence and (
                _PEOPLE.fullmatch(text) or _LOCATED.search(prompt[:lo]) and not _STYLED.match(prompt, hi) or _PLACE_AFTER.match(prompt, hi)):
            return False
        if evidence and text.islower() and all(w in everyday or w in STOP or w in SKIP for w in words):
            return False
        if not words or len(words) > 5 or any(a < hi and lo < b for a, b in taken) or all(re.fullmatch(r"\d+s?", w) for w in words):
            return False
        named = evidence and not shout and all(w[:1].isupper() for w in re.findall(r"[^\W\d_]+", text))
        plain = text if evidence else _PIECES.sub("song", text)
        if (explained(plain) or explained(_SOUNDS.sub("song", plain))) and not named or len(words) == 1 and (words[0] in SKIP or not evidence and words[0] in everyday):
            return False
        found.setdefault(" ".join(words), Guess(text, bool(_LIKE.search(prompt[:lo]) or _STYLED.match(prompt, hi)), lo, hi, weak))
        return True

    for m in _CREDIT.finditer(prompt):
        at = m.end()
        while True:
            stop = _CLAUSE.search(prompt, at)
            stop = stop.start() if stop else len(prompt)
            known = next((b for a, b in taken if a <= at < b), None)
            if known is None and not add(at, stop, True):
                break
            more = _ALSO.match(prompt, known or stop)
            if more is None or more.end() >= len(prompt) or (tokens(prompt[more.end():]) or ("",))[0] in _FIRST and not prompt[more.end()].isupper():
                break
            at = more.end()
    for m in re.finditer(r"[\"“]([^\"“”]{2,60})[\"”]", prompt):
        add(*m.span(1), True)
    for m in _CAPITALS.finditer("" if shout else prompt):
        for lo, hi in _pieces(prompt, m.start(), m.end(), taken):
            first = not prompt[:lo].strip() or prompt[:lo].rstrip()[-1] in ".!?"
            words = _YEARS.sub("", prompt[lo:hi]).split()
            while first and len(words) > 1 and (tokens(words[0]) or ("",))[0] in _FIRST:
                lo += prompt[lo:hi].index(words[1], len(words[0]))
                words = words[1:]
            if first and len(words) > 1 and tokens(words[0])[0] in everyday and explained(words[0]):
                lo += prompt[lo:hi].index(words[1], len(words[0]))
            if not (first and len(words) == 1 and lo == m.start()):
                add(lo, hi, False)
    if m := _OPENS.match(prompt):
        words = tokens(m[1])
        known = any(explained(" ".join(words[a:b])) for a, b in combinations(range(len(words) + 1), 2)) or words[0] in _FIRST
        if not known and any(len(w) > 3 and w not in everyday and mended(w) == w for w in words):
            add(*m.span(1), False, weak=True)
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
