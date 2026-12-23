"""What people say around their wish: greetings, complaints, old habits and children in the room.

"My last mix was way too sad" doesn't ask for sad songs, "good evening" isn't about the night, and "my son is 6"
says that nobody should swear.
"""

from __future__ import annotations

import re

from .degrees import TOO_WHAT
from .refusals import NAME, musical, refuses
from .wording import holds
from .years import MUSIC

_SMALL = r"(?:[1-9]|1[0-2]|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_SMALL_TH = (r"(?:(?:[1-9]|1[0-2])(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|"
             r"tenth|eleventh|twelfth)")
_CHILD = (r"(?:(?:step|grand|god)?(?:daughters?|sons?|child(?:ren)?|kids?)|nieces?|nephews?|twins|triplets|"
          r"toddlers?|(?:little |baby )?(?:sister|brother|cousin)s?|girls?|boys?)")
_NOT_AN_AGE = (r"(?!\s*(?:[:%]|am\b|pm\b|o['’]?clock|hours?|hrs?|minutes?|mins?|months? pregnant|songs?|of\b|out of\b|"
               r"feet|foot|times|miles|km|weeks?|days?|years? (?:older|younger|into|away|sober|clean))\b)")
_OLD_THINGS = (r"(?:dogs?|cats?|pupp(?:y|ies)|horses?|cars?|trucks?|vans?|laptops?|phones?|bikes?|whisk\w+|wines?|"
               r"scotch|rum|company|business|house|band|playlists?|songs?|tracks?|relationship|marriage)")
_CHILDREN = re.compile(
    rf"\b{_SMALL}[\s-]?(?:(?:and|to|or|-)\s?{_SMALL}[\s-]?)?(?:years?|yrs?|months?)[\s-]?olds?\b(?!\s+{_OLD_THINGS}\b)|"
    rf"\bage[sd]?\s+{_SMALL}\b(?!\s*(?:-|to|and)\s*(?:[2-9]\d|1[89]))|"
    r"\b(?:[1-6](?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth)[\s-]grade\w*|"
    r"\b(?:kid'?s'?|children'?s?|child's) (?:birthday|bday|part(?:y|ies)|disco|dance|songs?|music|playlist|"
    r"road ?trip|sleepover|class|camp|choir|show|play ?room|group)\b|"
    r"\b(?:toddlers?|pre-?school\w*|day ?care|nursery school|kindergart\w*|(?:elementary|primary) school|"
    r"play ?dates?|babysit\w*|(?:my|our|a|two|the) little (?:girls?|boys?|ones?))\b|"
    rf"\b{_SMALL_TH} (?:birthday|bday)\b|\bturn(?:s|ing|ed)? {_SMALL}\b{_NOT_AN_AGE}|"
    rf"\b{_CHILD}(?: [\w-]+)?(?:['’]s| is| are)(?: only| just| nearly| almost| now)? (?!one\b){_SMALL}\b{_NOT_AN_AGE}|"
    r"(?<!\bwithout )(?<!\bfrom )\b(?:my|our|the) (?:(?:\d|two|three|four) )?(?:kids?|children)\b"
    r"(?!(?: (?:are|is|were|finally|all|now|both|still|have|went|go))* "
    r"(?:asleep|sleeping|sleep|away|gone|in bed|to bed|out|grown|left|off|at)\b)|"
    r"\bstudents (?:will|can|would|to|love|like|want)\b|"
    r"\b(?:for|with|and) (?:my |the |our |a |some )?(?:\w+ )?(?:kids?(?! are asleep)|children|toddlers?|kindergart\w*|"
    r"classroom|class party|students|grandkids|grandparents|grandma|grandpa|niece|nephew|daughter|son|baby|"
    r"little (?:brother|sister|ones|cousins)|abuela|sunday school)(?:'?s'?)?\b", re.I)
_NO_CHILD = re.compile(rf"\b{_OLD_THINGS}\s+(?:is|are|was|turns?|turned)\s+(?:\w+\s+)?{_SMALL}\b", re.I)
_WAS_A_CHILD = re.compile(
    r"\b(?:(?P<when>back when|when|since)\s+)?(?:i|we|he|she|they|my \w+ and i)\s+(?:was|were)\s+"
    r"(?:(?:just|still|only|a|an|little|small|young|both|all)\s+)*(?:kids?|child(?:ren)?|toddlers?)\b", re.I)
_AWAY = re.compile(
    r"\b(?:the|my|our|both)\s+(?:\w+\s+)?(?:kids?|children|twins|little ones?)\s+(?:is|are|have|has)\s+"
    r"(?:(?:finally|already|now|all|both|just|fast|sound)\s+)*(?:(?P<asleep>asleep|sleeping|in bed)|away|gone|out(?! of)|"
    r"(?:all )?grown(?:[\s-]?up)?(?: and gone)?|at (?:school|camp|(?:my|their|his|her|the)\s+\w+|(?:grand\w+|nana)\S*))\b",
    re.I)

_WOULD = re.compile(r"\b(i|we|you|they|she|he|who|that|it|there)['’]d\b", re.I)
_POLITE = re.compile(
    r"(?:^|(?<=[!.?\n]))\s*(?:(?:hi|hey|hello)\b[\s,!.]*)?(?:there\b[\s,!.]*)?good\s+(?:morning|evening|afternoon|day)\b"
    r"(?=\s*(?:[!,.;:\n-]|there\b|everyone\b|(?:i|we|can|could|would|please|my|our)\b))|"
    r"\bhav(?:e|ing) a (?:good|great|nice|lovely|wonderful) (?:morning|evening|afternoon|night|day|weekend)\s*(?=$|[!.])|"
    r"\bquick (?:question|request|favou?r)\b|"
    r"\bi know (?:it|this|that)(?: (?:is|may|might|will|probably|be))* (?:sounds?|seems?|is|be)? ?(?:a (?:bit|little) )?"
    r"(?:silly|weird|strange|odd|random|crazy|funny|stupid|dumb|cheesy|a lot)\b", re.I)
_BOSS = re.compile(r"(?<!hate )(?<!hating )(?<!mad at )(?<!angry at )\b(?:my|our|his|her|their|new|old)\s+boss(?:es|['’]s)?\b"
                   r"(?! (?:battle|fight|music|bitch|(?:is|was)(?: being)? (?:an?|the|so|such|mean|awful|horrible|killing|driving|yell\w+)))|\bboss(?=\s+(?:says?|said|wants?|told)\b)", re.I)
_HOT = re.compile(
    r"\bhot(?=\s+(?:pans?|stove|oven|iron|water|plates?|soup|food|sauce|meal|pot|glue|air)\b)|"
    r"(?<!\w)(?P<thing>(?:soup|coffee|tea|food|pizza|pan|stove|oven|iron|water|laptop|phone|engine)\s+(?:is|was|gets?|got)\s+"
    r"(?:\w+\s+)?)hot\b", re.I)
_TOO = re.compile(
    rf"(?P<what>\b(?:{MUSIC}|ones?|that|it|this|these|those|they|everything|stuff|you (?:gave|made|played))"
    r"(?:['’]?(?:s|re)\b|\b(?:(?!n['’]?t\b|\bnot\b|\bnever\b)[^,.;:!?\n])*?"
    r"\b(?:is|was|were|are|sounds?|sounded|felt|feels?|gets?|got|been)))\s+"
    r"(?:(?:all|way|just|much|a (?:bit|little|tad)|far|so)\s+)*too\s+"
    rf"(?:{TOO_WHAT})(?:\s+(?:and|or)\s+(?:(?:way\s+)?too\s+)?(?:{TOO_WHAT}))*\b", re.I)
_TOO_MUCH = re.compile(r"\btoo\s+(?:much|many)\s+([^,.;:!?\n]+?)(?:\s+(?:last|the\s+other)\s+(?:time|night|week|day)|\s+(?:yesterday|lately|already))?"
                       r"(?=\s*(?:$|[,.;:!?\n]|(?:so|and|but|in|on)\b))", re.I)
_USED_TO = re.compile(
    r"\b(?:i|we|he|she|they)\s+used\s+to\s+(?:listen|love|like|play|be|hear)\b[^.;!?\n]*?\b(?:but|and)\s+(?:now|these days)\b",
    re.I)
_DIDNT = (r"(?:hated?|(?:can|could)(?:n'?t|not| not)\s+stand|(?:did|do|does)(?:n'?t| not)\s+(?:like|enjoy|work\s+for\s+me)|"
          r"(?:it\s+)?(?:is|was)(?:n'?t|\s+not)\s+for\s+me|"
          r"(?:it|they)\s+(?:is|was|were|got)\s+(?:(?:so|too|just|really|very|kinda|pretty)\s+)*(?:boring|awful|terrible|bad|annoying|horrible))")
_TRIED = re.compile(
    r"\b(?:(?:i|we|he|she)\s+)?(?:tried|gave|put\s+on|listened\s+to|heard|played)\s+([^,.;!?\n]{1,40}?)"
    r"(?:\s+a\s+(?:try|chance|go|shot))?(?:,|,?\s+(?:and|but))\s+(?:(?:i|we|he|she|they)\s+)?"
    rf"{_DIDNT}\s*(?:it|them|that|those)?\b", re.I)
_TIRED = re.compile(r"\b(?:(?:so|really|very)\s+)?(?:sick|tired|bored)\s+of\s+(?:listening\s+to|hearing)\s+(?:the\s+)?"
                    r"(?:radio|news|traffic|neighbou?rs?|noise|same)\b", re.I)

_UNTIL = re.compile(
    r"(?:\b(?:i|we|he|she|they)\s+)?(?:\b(?:really|always|used\s+to)\s+)?\b(?:hated?|disliked?|never\s+(?:really\s+)?(?:liked|loved|enjoyed|cared\s+for|got|understood)|"
    r"(?:could|did)(?:n['’]?t|\s+not)\s+(?:really\s+)?(?:stand|like|love|enjoy|get|care\s+for|listen\s+to))\b[^,.;!?\n]*?\s(?:until|till?|before)\s+"
    rf"(?:(?:i|we|he|she|they)\s+(?:first\s+)?(?:heard|found|discovered|met|tried|saw|got\s+into|listened\s+to)\s+)?(?={NAME})", re.I)

_RUN = re.compile(r"\brun(?:s|ning)?\s+(?:(?:a|an|the|my|our|his|her|their)\s+(?:[\w-]+\s+){0,2}?(?:shop|store|caf[eé]|bar|business|company|restaurant|bakery|"
                  r"salon|studio|farm|hotel|school|club|errands?|bath)|for\s+(?:\w+\s+){0,2}?(?:president|mayor|office|council|governor|senate|captain))\b", re.I)
_SPENT = re.compile(rf"\b((?:talked|waited|worked|studied|slept|cried|driven|drove|walked|sat|stood|flew|practi[cs]ed|argued)\b[^,.;!?\n]{{0,30}}?)\s+for\s+"
                    rf"(?:\d+|{_SMALL}|an?|several|many)\s+(?:hours?|minutes?)\b", re.I)
_NO_MATTER = re.compile(r"\b(?:don['’]?t|do\s+not|no\s+need\s+to|needn['’]?t)\s+(?:you\s+)?(?:worry|care|bother|fuss)\s+(?:too\s+much\s+)?about\b[^,.;:!?\n]*?"
                       r"(?=\s+(?:but|just|and|as|so)\b|\s*(?:$|[,.;:!?\n]))", re.I)
_TOWN = re.compile(r"\bsanta\s+(?=(?:fe|monica|barbara|cruz|clara|ana|maria|rosa)\b)", re.I)
_PET = re.compile(r"(\bwith\s+[^,.;!?\n]{0,24}?\b)(?:(?:very|really|super)\s+)?(?:anxious|nervous|scared|angry|grumpy|crazy|hyper|sleepy|sad)\s+"
                  r"(?=(?:cats?|dogs?|pupp(?:y|ies)|kittens?|horses?|toddlers?|passengers?)\b)", re.I)



def children(text: str) -> bool:
    """Whether small children are part of the scene: "kids party", "my niece is ten", "for a bunch of 7 year olds"."""
    return _CHILDREN.search(text) is not None and _CHILDREN.search(_NO_CHILD.sub(" ", text)) is not None


def leave_out(text: str) -> str:
    """The request without what it only says in passing."""
    text = _WOULD.sub(r"\1 would", text)
    if holds(text, ("kid", "child", "toddler", "twins", "baby", "little one")):
        text = _WAS_A_CHILD.sub(lambda m: "when i was a kid" if m["when"] else " , ", text)
        text = _AWAY.sub(lambda m: "kids are asleep" if m["asleep"] else " , ", text)
    if holds(text, ("good", "nice", "lovely", "wonder", "great", "quick", "i know")):
        text = _POLITE.sub(" , ", text)
    if holds(text, ("boss", "hot")):
        text = _HOT.sub(lambda m: m["thing"] or " ", _BOSS.sub(" someone ", text))
    if holds(text, ("santa",)):
        text = _TOWN.sub("", text)
    if holds(text, (" about",)):
        text = _NO_MATTER.sub(" , ", text)
    if holds(text, ("run", " for ", "with ")):
        text = _PET.sub(r"\1", _SPENT.sub(r"\1", _RUN.sub("manage", text)))
    if holds(text, ("too ", "used to", "hate", "stand", "like", "enjoy", "for me", " of ", "until", "till", "was ", "were ")):
        text = _UNTIL.sub(" ", _TOO.sub(_complaint, text))
        text = _TOO_MUCH.sub(lambda m: f" no {m[1]}, " if musical(m[1]) and not _refused(m) else m[0], text)
        text = _TRIED.sub(r" no \1, ", _USED_TO.sub(" , ", _TIRED.sub(" , ", text)))
    return text


def _complaint(m: re.Match) -> str:
    """What is left of "my last mix was too sad". "No songs that are too slow" refuses them, so it stays."""
    return m[0] if _refused(m) else m["what"]


def _refused(m: re.Match) -> bool:
    return refuses(re.split(r"[,.;:!?\n]", m.string[:m.start()])[-1])
