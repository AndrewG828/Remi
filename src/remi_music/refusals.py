"""Tell what a request wants from what it refuses: "no rap, country or metal", "anything but Drake"."""

from __future__ import annotations

import re
from typing import NamedTuple

from . import vocab
from .names import MARK, TITLE
from .wording import GAP, SKIP, STOP, holds, phrases, split, styles, topic_names
from .years import MUSIC

NAME = f"[{chr(MARK)}-\uf8ff]"  # stands for an artist, a song or a collection found earlier
_TITLE = f"[{chr(TITLE)}-\uf8ff]"  # a song
_REFUSAL = re.compile(r"""
    \b(?:(?:any|every)(?:thing|one|body|\ (?:genre|kind|artist))|all)\ (?:but|except)\b
  | \b(?:besides|(?:aside|apart|other|rather)\ (?:from|than)|instead\ of|except(?:\ for)?|exclud(?:e|ing))\b
  | \b(?:that|which)\ (?:(?:do|does|did|wo|would|have|has)(?:n't|nt)|(?:do|does|did|will|would|have|has)\ not)\b
      (?!\ (?:(?:have|need)\ to|sleep|stop|nap|suck)\b)
  | \b(?:don't|dont|do\ not|doesn't|doesnt|does\ not|didn't|didnt|never|won't|wouldn't)
      \ (?:(?:really|even|ever|actually|want\ to|wanna|like\ to|feel\ like|you\ dare|think\ about)\ )*
      (?:want|wanna|like|love|enjoy|need|include|play|playing|add|use|put|give\ me|hear|hearing|do|care\ for|throw\ in|listen(?:ing)?\ to|
      be|sound|feel|remind\ me)\b
  | \b(?:can't|cant|cannot|can\ not|(?:impossible|hard|difficult|not\ (?:made|meant|easy|possible))\ to)
      \ (?:(?:really|actually|even|possibly)\ )*(?=danc\w+\ to\b)
  | \b(?:isn't|isnt|aren't|arent|wasn't|weren't|ain't|not|no(?!\ wave\b)|never|without|unlike|avoid|skip|less|minus|zero|nothing|leave\ out|
      stay\ away\ from|steer\ clear\ of|free\ of|(?:stop|quit)\ (?:playing|giving\ me)|ban|w/out|sans|neither|(?:hardly|barely)\ any|
      fewer|very\ (?:little|few)|refuse\ to\ listen\ to)\b
  | (?P<maybe>\b(?:hate[sd]?|dislike[sd]?|detests?|loathes?|(?:can't|cant|cannot|can\ not|couldn't|couldnt|could\ not)\ stand|(?:sick|tired|bored)\ (?:of|with)|fed\ up\ with|allergic\ to|not\ a\ fan\ of|none\ of|nobody\ (?:wants\ to\ hear|likes)|spare\ me|(?:stop|quit)\ (?:being|feeling|with))\b)
  | (?:(?<![\w'\x00]\ )|(?<=\bhad\ )|(?<=\band\ )|(?<=\bbut\ ))(?P<enough>\benough(?:\ (?:with|of))?)\b(?!\ (?:\w+\ )?(?:music|songs)\ (?:for|to)\b)
  | (?P<loose>(?:(?<![\w'\x00]\ )|(?<=\band\ )|(?<=\bbut\ ))\b(?:ditch|lose|drop|cut(?:\ out)?|hold)\b(?!\ (?:the\ |that\ )?beat\b)
      | \b(?:done\ with|(?:i'm|im|i\ am|so)\ over|screw|(?:hard\ )?pass\ on)\b)
""", re.I | re.X)
_REFUSALS = tuple("""but impossible difficult except exclud besides aside apart other rather instead n't nt no never without unlike avoid skip less minus zero leave
away clear free stop quit ban w/out sans hard barely fewer little refuse hate dislike detest loathe stand sick tired bored fed allergic spare enough
ditch lose drop cut hold done over screw pass""".split())  # one of these is in anything _REFUSAL matches
_EXCEPTION = re.compile(r"\b(?:except(?: for)?|unless|besides|(?:other|apart|aside) (?:than|from))\b", re.I)
# Other ways to say "no country": "country isn't my thing", "country-free", "country is banned", "keep country out of it",
# "country? no thanks" and "country is trash".
_SAID = r"(?:^|(?<=[,.;:!?\n])|(?<=\bbut))\s*((?:(?!\bbut\b)[^,.;:!?\n])+?)"  # from the start of a clause, or it takes long
_NOT_MINE = re.compile(rf"{_SAID}\s+(?:is|are)(?:n't|nt|\s+not)\s+(?:really\s+|exactly\s+)?(?:my|our|his|her|their)\s+"
                       r"(?:thing|cup\s+of\s+tea|style|taste|vibe|jam|favou?rites?)\b", re.I)
_BANNED = re.compile(rf"(?<![\w'])([\w&'{NAME[1:-1]}-]+?)-free\b(?!\s+(?:form|jazz|style|time|day|download|music|to|from|bird|fall|your|my|world))|"
                     rf"{_SAID}(?:\s+(?:is|are)\s+(?:strictly\s+)?(?:banned|forbidden|off[\s-]limits|a no[\s-]go|not (?:allowed|welcome|for me)|"
                     r"trash|mid|garbage|overrated|awful|terrible|the worst)|\s+are out|\s+not allowed)(?=\s*(?:$|[,.;:!?\n]))|"
                     r"\bkeep\s+(?:the\s+)?([^,.;:!?\n]+?)\s+out\b(?:\s+of\s+(?:it|this|(?=my\b)))?|"
                     rf"{_SAID}\?\s*(?:no|nope|nah)(?:\s+thank\w*)?(?=\s*(?:$|[,.;:!?\n]))", re.I)
# What a request merely allows: "live versions are ok", "no rap, but Eminem is fine", "it doesn't have to be sad".
_ALLOWED = re.compile(r"(?:^|(?<=[,.;:!?\n])|\bbut\b|\band\b)\s*(?!any(?:thing)?\b|something\b)(?:[^\s,.;:!?]+\s+){1,4}?(?:is|are)\s+(?:also\s+)?"
                      r"(?:ok(?:ay)?|fine|allowed|welcome|alright)\b(?:\s+(?:too|though|with me|by me))*(?=\s*(?:$|[,.;:!?\n]|but\b))", re.I)
_BUT_NO = re.compile(r"[\s,;.]*(?:but|just|and)?\s*(?:no|not|nothing)\b", re.I)
_NO_MATTER = re.compile(r"\b(?:it |they |that |songs? )?do(?:es)?(?:n't|nt| not) (?:have|need) to (?:be|have) [^,.;:!?\n]+|\bnot necessarily [^,.;:!?\n]+|"
                        r"\b(?:i )?do(?:n't|nt| not) mind (?:if )?[^,.;:!?\n]+|\b(?:it )?does(?:n't|nt| not) matter (?:if|whether) [^,.;:!?\n]+", re.I)
_RATHER = re.compile(rf"\bmore\s+(?:like\s+|of\s+)?(?!than\b)((?:(?!than\b)[^\s,.;!?]+\s+){{1,5}})than\s+(?:like\s+)?({NAME}|[\w&'-]+(?:\s+[\w&'-]+)?)", re.I)
# Words that look like a refusal and aren't one. They say nothing, unless they're a listed phrase ("can't sleep").
_NEVER = r"(?:(?:ca|could|do|did|wo)(?:n'?t)|cannot|can not|do not|never|not)"
_ISNT = r"(?:(?:that|which) )?(?:(?:do|does|wo|are|is)(?:n'?t)|(?:do|does|will|are|is) not)"
_TROUBLE = r"stress|anxi|nervous|worr|overwhelm|tense|panic|scare\b"
_FIXED = re.compile(
    # "can't get enough of Drake", "never get tired of jazz", "don't stop playing ABBA"
    rf"\b{_NEVER} (?:(?:ever )?(?:get|gets|got|had|have|getting) )?(?:enough|tired|sick|bored)(?: (?:of|with))?\b|\bnever gets? old\b|"
    rf"\b{_NEVER} (?:ever )?(?:stop|quit) (?:playing|listening to)\b|\b{_NEVER} hate\b|"
    r"\bwithout (?:a )?(?:doubt|question)\b|\bnothing (?:beats|says|hits|(?:better|slower|calmer|softer|sadder|harder|heavier|louder|faster) than|wrong with|like a|compares to)\b|"
    r"\bthere(?: is|'?s| was) nothing (?:quite )?like\b|\bwhy not\b|\bnot (?:that|the same|quite that) (?:kind|type|sort|style|brand) of\b|"
    r"\bif (?:it|that|this)(?: is|'?s) (?:not|no) (?:too much )?(?:trouble|work|hassle|bother|problem)\b|"
    r"\bthere(?: is| are|'?s) (?:no|not (?:a|any|much|enough)) (?:good |decent |real )?(?=[^,.;!?\n]*\b(?:on|in) (?:my|the|this)\b)|\bnot (?:opposed to|against)\b|"
    r"\bno (?:joke|lie|offen[cs]e|pressure|judge?ment|big deal|filters?|strings attached|wi-?fi|phones?|boys allowed|traffic|hard feelings|budget)\b|"
    r"\bnothing (?:but\b|to do\b)|\bnot (?:just|only|sure|gonna|ready|okay|ok|crying|invited|well|great)\b|"
    r"\b(?:no|not) one\b(?! singing| (?:\w+ ){0,2}(?:song|track)s?\b)|"
    r"\bno (?:idea|matter|worries|problem|reason|doubt|limits?|rush|stopping|clue|cap|thoughts?|days? off|plans?|alarms?|shame|motivation|contact|makeup|signal)\b"
    rf"(?! {MUSIC}\b)|\bno (?:time|energy|money) to\b|\bno sleep\b|"
    r"\bno (?:school|work|class(?:es)?|kids|homework)(?= (?:today|tonight|tomorrow|tmrw|tmr|this|until|til|on \w+day)\b)|"
    r"\bnever(?:[\s-]ending| (?:mind|gonna|been|heard|listened to|gone|let|stop|too late|want to leave|leave|leaving|drinking again))\b|"
    r"\btrying (?:so hard )?not to(?: \w+){1,2}\b|\b(?:less|not|nothing) (?:boring|annoying|alone|lonely|awkward|painful)\b|"
    rf"\b(?:no|{_ISNT})(?: (?:have|sound|feel|be|get|an|any|so|too|that))* (?:boring|annoying)\b|\b{_ISNT} (?:bore|annoy)(?: (?:me|us|anyone|everyone))?\b|"
    r"\bnot (?:a |the |my )?\w+(?: \w+)? without\b|\b(?:live|go|function|start) \w*(?: \w+)? ?without\b|"
    r"\bwithout (?:thinking|a care|waking|stopping|crying|falling)\b|\bcan(?:'?t|not) (?!stand\b|(?:\w+ )?danc\w+ to\b)\w+\b|"
    # "less stressed" and "no anxiety" ask for calm, as the feeling itself does
    rf"\b(?:no|not|less|without|zero|nothing|{_ISNT})(?: (?:more|so|too|being|feel|feeling|any|that|makes?|me|him|her))* (?=(?:{_TROUBLE})\w*)|"
    rf"\b{_ISNT} (?=wake (?:up )?(?:the|my|our) baby\b)", re.I)
# Nothing above matches without one of these.
_BANS = ("n't", "nt", "no", "-free", "ban", "forbid", "off", "trash", "mid", "garbage", "overrated", "awful", "terrible", "worst", " out")
_DENIALS = ("n't", "nt", "no", "never", "without", "less", "zero")
_CLAUSE_END = re.compile(r"[,.;:!?\n]|\bbut\b|\bjust\b|\bonly\b|\binstead\b|\bplease\b|\b(?:(?:i|we|so i|so we) )?(?:need|gimme|give me|looking for|let's|put on)\b|"
                         r"\band (?:i|we|you|it|he|she|they)\b|\b(?:so|because) (?:i|we|i'm|im|my|it's|its|the)\b|\band (?:lots|plenty|keep|make|mostly)\b|(?<!\bno )(?:\band )?\bmore\b(?! than)", re.I)
_SETTING = re.compile(r"\s+(?:for|while|when|during|because|since|at(?! all\b)|on (?:a|my|the|our)(?! radio\b)|in (?:my|the)(?! (?:early |mid |late )?'?\d))\s", re.I)
# "Nothing too heavy, maybe indie rock or folk" goes on with a wish.
_WISH = (r"(?!(?:maybe|perhaps|some(?:thing)?|like|more|mostly|kinda|i|i'm|we|you|it|it's|its|my|give|play|make|just|please|lots|preferably|rather|"
         r"instead|only|but|how|what|if|can|could|would)\b)")
_ITEM = _WISH + r"[^\s,.;:!?\n]+(?:\s+(?!(?:and|or|nor|but|for|with|just|only|more|is|are)\b)[^\s,.;:!?\n]+){0,2}"
_ALSO = re.compile(rf"(?:,\s*{_ITEM})*,?\s*\b(?:or|nor)\s+(?:any\s+)?{_ITEM}(?=\s*(?:$|[,.;:!?\n]|\b(?:but|for|please|while|when)\b))", re.I)
_ALSO_NAMED = re.compile(rf"(?:\s*(?:,|&|\+|\b(?:and|or|nor)\b)+\s*(?:(?:and|or|nor)\s+)?{NAME})+(?!\s*(?:instead|only))", re.I)
_ALSO_TITLED = re.compile(_ALSO_NAMED.pattern.replace(NAME, _TITLE), re.I)
# "Not aggressive workout music" wants workout music. "Not country songs" doesn't want songs.
_NOT_A = re.compile(r"(?:not|less|isn't|isnt|aren't|arent)", re.I)
_DEGREE = re.compile(r"\s+(?:(?:the|a|an|your|those|these|all|that|too|so|as|super|very|really|overly|well|same|old)[\s-]+)*", re.I)
# "I don't want to study" and "don't feel like working out" are about the listener's day.
_CHORE = re.compile(r"\s+(?:to|like) (?:(?:go|going|do|doing|be|start|get|getting|to|the|any|my)\s+)*(?:gym|work(?:ing)?(?: out)?|workout|exercis\w+|train|run|running|study\w*|focus|clean\w*|cook\w*|"
                    r"commut\w+|chores|homework|get up|wake up)\b", re.I)
_VERY = re.compile(r"\b(?:too|so|as|super|very|really|overly|same|well)\b", re.I)
_QUALITY = frozenset("""usual typical average obvious mainstream popular famous known played overplayed common commercial generic basic standard regular
cheesy corny sappy cringe tacky boring serious childish silly explicit dirty polished produced fast slow loud quiet""".split())
_RECORDED = (r"live|versions?|recordings?|albums?|covers?|remix(?:es)?|duets?|acoustic|instrumentals?|vocals?|singing|singers?|lyrics|swearing|"
             r"cursing|explicit|autotune|falsetto|screaming|stuff|ballads?|(?:1[6-9]|20)?\d0'?s|guitar solos?|drums")
_ANYONE = {"artist", "artists", "band", "bands", "singer", "singers", "rapper", "rappers", "genre", "genres", "tracks"}
_SEASONS = {"winter", "summer", "autumn", "rainy", "holiday", "romantic", "love", "sad", "lonely", "heartbreak"}


# A label takes its whole line or sentence: "Avoid: rap, metal", "Things I don't like: disco". Others say nothing.
_NOTHING_OF = re.compile(
    r"(?:(?:^|(?<=[.;!?\n,]))[ \t]*(?:no|nope|nah|without)|\b(?:(?:things?|stuff|genres?|artists?|songs?|music)\s+(?:to\s+)?|(?:i|we|she|he|they)\s+)?"
    r"(?:avoid|skip|exclude|leave out|no[\s-]?gos?|not (?:allowed|wanted|ok|okay)|banned|(?:don'?t|do not|doesn'?t|never) (?:want|like|play|need|include)|"
    r"dislikes?|hates?))\s*:\s*([^.;!?\n]*)", re.I)
_LABEL = re.compile(
    r"(?:^|(?<=[.;!?\n,]))[ \t]*(?:vibes?|genres?|styles?|era|decades?|mood|length|duration|tempo|energy|theme|for|purpose|occasion|event|setting|"
    r"likes?|loves?|wants?|yes|must[\s-]+(?:haves?|include)|(?:things|stuff|artists|songs) to include|includ(?:e|ing)|artists?|bands?|songs?|notes?|ps)\s*:", re.I)


class Parts(NamedTuple):
    wanted: str
    refused: list[str]
    allowed: list[str]  # neither: "no rap, but Eminem is fine"


def divide(text: str) -> Parts:
    """The request without what it refuses, each stretch of text it refuses, and each it only allows."""
    text = re.sub(r" {2,}", " ", text)  # gaps left by words already read
    refused = _NOTHING_OF.findall(text) if ":" in text else []
    if refused:
        text = _NOTHING_OF.sub(f" {GAP} ", text)
    if ":" in text:
        text = _LABEL.sub(" , ", text)
    text, allowed = _without_allowed(text)
    if " than " in text:
        text = _RATHER.sub(_rather, text)
    if holds(text, _BANS):
        text = _BANNED.sub(_banned, _NOT_MINE.sub(r" no \1", text))
    if holds(text, _DENIALS):
        text = _FIXED.sub(_fixed, text)
    wanted, start = [], 0
    for m in _REFUSAL.finditer(text) if holds(text, _REFUSALS) else ():
        if m.start() < start or _subject(text, m.start()) or _listed(text, m):
            continue  # "songs about not giving up", "never give up"
        stop = _adjective(m[0], text, m.end(), _end(text, m.end()))
        if instead := re.match(r"(?:instead|rather)\b.*?(?=\bi(?:'?m)?\b)", text[m.start():stop], re.I):
            stop = m.start() + instead.end()  # "instead of crying I'm dancing"
        said = text[m.end():stop]
        if m["maybe"] or m["enough"] or m["loose"]:
            if not _musical(said) or m["loose"] and not _music_first(said):
                continue  # "I hate my job" isn't about the music, and "drop some jazz" asks for it
            before = re.sub(r"\b(?:i|we|that|which|who)(?:\s+\w+)?\s*$", "", text[start:m.start()], flags=re.I)
        elif _CHORE.match(said):
            if re.search(r"\b(?:have to|need|must|gotta|motivat\w*)\b", text[stop:], re.I):
                continue  # "don't want to go to the gym but I have to"
            wanted, start = [*wanted, text[start:m.start()]], stop
            continue
        else:
            before = re.sub(r"\b(?:that|which|who)\s*$", "", text[start:m.start()], flags=re.I)
        wanted.append(before)
        start = stop
        if _EXCEPTION.match(m[0]):
            if (refused or GAP in before) and not before.replace(GAP, "").strip(" ,.;"):
                allowed.append(said)  # "no rap, except Eminem"
                continue
        elif (but := _EXCEPTION.search(said)) and split(said[:but.start()]):
            said, spared = said[:but.start()], said[but.end():]
            if all(w in STOP or w in SKIP or w in _ANYONE for w in split(said)):
                wanted.append(f"{GAP} {spared}")  # "no artists except the Beatles"
                continue
            allowed.append(spared)
        refused.append(said)
    # "No country, actually country is fine" takes it back.
    refused = [said for said in refused if not any({*split(said)} <= {*split(x)} for x in allowed)]
    return Parts(f" {GAP} ".join([*wanted, text[start:]]), refused, allowed)


def refuses(text: str) -> bool:
    return holds(text, _REFUSALS) and _REFUSAL.search(text) is not None


def _without_allowed(text: str) -> tuple[str, list[str]]:
    text, allowed = _NO_MATTER.sub(f" {GAP} ", text), []

    def allow(m: re.Match) -> str:
        if not text[:m.start()].strip() and _BUT_NO.match(text, m.end()) and _musical(m[0]):
            return m[0]  # "rap is fine but no country" wants rap
        allowed.append(m[0])
        return f" {GAP} "

    def named(said: str) -> bool:
        return bool(re.search(NAME, said) or styles().find(said)[0])

    left = _ALLOWED.sub(allow, text)
    if left != text and any(map(named, allowed)) and not named(left) and not refuses(left):
        return text, []  # "something for dinner, soul is fine" asks for soul
    return (left, allowed) if split(left.replace(GAP, " ")) else (text, [])  # "live is fine" may be all it says


def _rather(m: re.Match) -> str:
    """"More Nirvana than Nickelback" leaves out the second, if that names an artist or a sound."""
    return f"{m[1]}, no {m[2]}, " if re.fullmatch(NAME, m[2]) or styles().at(split(m[2]), 0) else m[0]


def _banned(m: re.Match) -> str:
    said = next(filter(None, m.groups()))
    return f" no {said}, " if _musical(said) and not re.search(r"\babout\b", said) else m[0]


def subject_end(text: str, at: int) -> int:
    """Where a listed subject that starts here ends, or here if none does."""
    at = re.compile(rf"\s*(?:(?:{'|'.join(SKIP)})\s+)*", re.I).match(text, at).end()
    end, hit = at, topic_names().at(split(text[at:at + 120]), 0)
    while hit and len(split(text[at:end])) < hit[0]:
        end = re.compile(r"[^\w&+$]*[\w&+$]+(?:['’]\w+)*").match(text, end).end()
    return end


def _subject(text: str, at: int) -> bool:
    """Whether the word here is part of what songs are about: "rock and roll will never die"."""
    about = list(re.finditer(r"\babout\s+", text[:at], re.I))
    return bool(about) and (subject_end(text, about[-1].end()) > at or len(text[about[-1].end():at].split()) < 2)


def _listed(text: str, m: re.Match) -> bool:
    """Whether a listed phrase holds the refusal: "never give up", "no friends", "hate my job"."""
    before = split(text[max(0, m.start() - 40):m.start()])[-2:]
    words = [*before, *split(text[m.start():m.end() + 60])]
    own = len(split(m[0])) if m["maybe"] else 0
    return any((hit := phrases().at(words, i)) and hit[0] > 1 and i + hit[0] > len(before) + own for i in range(len(before) + 1))


def _fixed(m: re.Match) -> str:
    words = split(m.string[m.start():m.start() + 80])
    phrase, subject = phrases().at(words, 0), topic_names().at(words, 0)
    if subject and not (re.search(r"\babout\s+$", m.string[:m.start()]) or re.fullmatch(MUSIC, " ".join(words[subject[0]:][:1]))):
        subject = None  # "never gets old" is one, but only in "songs about never getting old"
    return m[0] if any(hit and hit[0] > 1 for hit in (phrase, subject)) else f" {GAP} "


def _end(text: str, at: int) -> int:
    """Where a refusal ends: with its clause, or with the list it starts ("no rap, country or metal")."""
    if listed := re.compile(r"\s*:[^.;!?\n]+").match(text, at):
        return listed.end()  # "no: country, rap, metal"
    stop = _CLAUSE_END.search(text, at)
    stop = stop.start() if stop else len(text)
    first = text[at:stop]
    for m in _SETTING.finditer(first):  # "no sad songs for my party" wants the party. "no songs for kids" doesn't.
        if m[0].strip().lower() == "at" or any(w not in STOP and w not in SKIP for w in split(first[:m.start()])):
            return at + m.start()
    if re.search(rf"{NAME}\s*$", first):
        only = re.search(rf"{_TITLE}\s*$", first)  # "no Hotline Bling, Drake" wants Drake
        also = (_ALSO_TITLED if only else _ALSO_NAMED).match(text, stop)
        return also.end() if also and _joined(text, also) else stop
    listed = _ALSO.match(text, stop)
    whole = listed and re.search(rf"\b{MUSIC}\s*$", first, re.I) and not re.search(rf"\b{MUSIC}\s*$", listed[0], re.I)
    return listed.end() if listed and not whole else stop  # "no sad songs, upbeat or happy" ends at the comma


def _joined(text: str, m: re.Match) -> bool:
    """Whether names after "no X" belong to it: "X, Y or Z", or a list that ends the request."""
    return bool(re.search(r"\b(?:and|or|nor)\b|&", m[0], re.I) or not text[m.end():].strip(" .!?"))


def _adjective(refusal: str, text: str, at: int, stop: int) -> int:
    """Where "not aggressive workout music" stops refusing. "No sad songs" and "not soft rock" refuse it all."""
    first = _DEGREE.match(text, at)
    word = first and re.compile(r"[\w'-]+(?=\s+(?!(?:and|or|nor|enough|but)\b)[^\s,.;:!?])").match(text, first.end())
    if not word or word.end() >= stop or not (_NOT_A.fullmatch(refusal) or _kind_of_song(refusal, split(text[first.end():stop]))):
        return stop
    if re.search(r"\bsame\b", first[0], re.I):
        return first.end()  # "not the same old Christmas songs"
    words = split(text[first.end():stop])
    style, phrase = styles().at(words, 0), phrases().at(words, 0)
    if (style or phrase and phrase[0] > 1) and refusal.lower() != "less" and not _VERY.search(first[0]):
        return stop
    return word.end() if words[0] in _QUALITY or phrase and phrase[1].cues[0] in vocab.DESCRIPTIVE else stop


def _kind_of_song(refusal: str, words: list[str]) -> bool:
    """Whether "no sad love songs" leaves out a kind of love songs, and not love songs."""
    subject = topic_names().at(words, 1) or phrases().at(words, 1)
    return bool(refusal.lower() in ("no", "without") and subject and not styles().at(words, 1) and words[1] not in STOP
                and re.fullmatch(MUSIC, " ".join(words[1 + subject[0]:2 + subject[0]])))


def _music_first(text: str) -> bool:
    """Whether "drop ..." goes on with music: "the country", "all slow songs", but not "the bass" or "me some jazz"."""
    words = split(text)
    while words and words[0] in ("the", "all", "any", "that", "those", "these", "your", "with", "of", "listening", "to"):
        words = words[1:]
    first = " ".join(words[:1])
    if re.match(NAME, first) or styles().at(words, 0) or re.fullmatch(rf"{MUSIC}|{_RECORDED}", first, re.I):
        return True
    hit = phrases().at(words, 0) if words else None
    return bool(hit and hit[1].cues[0] in vocab.DESCRIPTIVE and (len(words) == hit[0] or re.fullmatch(MUSIC, words[hit[0]])))


def _musical(text: str) -> bool:
    """Whether words say something about music, or a season or feeling and nothing else ("sick of winter")."""
    words = split(text)
    while words and words[0] in STOP:
        words = words[1:]
    hit = phrases().at(words, 0) if words else None
    felt = hit and hit[0] == len(words) and hit[1].cues[0] in _SEASONS
    return bool(felt or re.search(rf"{NAME}|\b(?:{MUSIC}|{_RECORDED})\b", text, re.I) or styles().find(text)[0])
