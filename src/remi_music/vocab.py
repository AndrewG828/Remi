"""One vocabulary for prompts and songs: genres, moods, scenes and how they relate.

The parser turns words into these labels, the atlas (`atlas.py`) describes songs with
them, and matching compares the two. Labels are plain English so a wrong song label can
be fixed by editing one line of `resources/atlas.tsv`.

`FEELINGS` has the order of the digits in the "feel" column of that file. 0 is the opposite, 5 is
passable, and 9 is a first choice. In `_TREE`, a request for a parent accepts every descendant.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

SEASONAL = re.compile(
    r"\b(?:christmas\w*|x-?mas|navidad(?:es)?|no[eë]l|natale?|weihnacht\w*|yule\w*|hanukkah|halloween|"
    r"santa(?=['’]s|,| (?!(?:\w*[aá]|cruz|f[eéè]|muerte|de|no|y)\b)\w)|(?:oh|hey|dear|please|secret|must be) santa|"
    r"happy holidays?|the holidays|holidays are coming|holiday (?:season|album|collection|classics|songs?|wishes)|"
    r"jingle|mistletoe|sleigh|rudolph|grinch|winter wonderland|marshmallow world|let it snow|frosty the snowman|"
    r"(?:silent|holy) night|silver bells|carol of the bells|drummer boy|deck the halls?|away in a manger|"
    r"baby,? it.?s cold outside|wonderful time of the year|auld lang syne|herald angels|angels we have heard|"
    r"we three kings|god rest (?:ye|you)|town of bethlehem|all ye faithful|adeste fidel[ei]s|what child is this|"
    r"do you hear what i hear|o tannenbaum|stille nacht|noche de paz|douce nuit)\b", re.I)

_TREE = """
hip-hop: trap, melodic rap, conscious hip-hop, boom bap, old school hip-hop, west coast hip-hop, \
southern hip-hop, gangsta rap, drill, cloud rap, emo rap, jazz rap, pop rap, alternative hip-hop, \
lo-fi, uk rap, grime, phonk, crunk, french rap, german rap
rnb: contemporary rnb, alternative rnb, 90s rnb, neo soul, soul, slow jams, new jack swing
soul: classic soul, southern soul
funk: disco, p-funk
pop: dance pop, synthpop, electropop, indie pop, bedroom pop, teen pop, art pop, acoustic pop, \
pop ballad, adult contemporary, singer-songwriter, europop, hyperpop, pop rock
rock: classic rock, hard rock, soft rock, alternative rock, indie rock, punk, new wave, garage rock, \
psychedelic rock, progressive rock, folk rock, blues rock, southern rock, metal, rap rock, \
rock and roll, surf rock, industrial rock, pop rock
alternative rock: grunge, post-grunge, britpop, shoegaze, dream pop, emo, nu metal
punk: pop punk, post-punk, hardcore punk, ska punk
metal: heavy metal, thrash metal, glam metal, metalcore, death metal, doom metal, nu metal
electronic: edm, house, techno, trance, dubstep, future bass, drum and bass, uk garage, hardstyle, \
eurodance, synthwave, downtempo, ambient, idm, breakbeat, electro, bass music
edm: big room, electro house, future house, tropical house, slap house, melodic dubstep, progressive house
house: deep house, tech house, progressive house, afro house, bass house, french house, tropical house, \
future house, slap house, electro house, classic house, melodic house, acid house
techno: melodic techno, hard techno, minimal techno, acid techno
trance: psytrance, progressive trance
dubstep: melodic dubstep, riddim
downtempo: trip hop, chillout
drum and bass: liquid drum and bass
country: classic country, outlaw country, country pop, modern country, bro country, country rock, \
bluegrass, americana, alternative country, red dirt, honky tonk, country rap, country folk, 90s country
folk: indie folk, folk pop, traditional folk, celtic
latin: latin pop, reggaeton, latin trap, bachata, salsa, merengue, cumbia, regional mexican, latin rock, \
dembow, bolero, vallenato, latin ballad, latin alternative, flamenco, tango, brazilian
regional mexican: corridos tumbados, corridos, banda, norteño, mariachi, tejano
brazilian: bossa nova, mpb, samba, sertanejo, brazilian funk, brazilian pop, pagode
k-pop: k-pop ballads, k-pop dance, k-rnb, k-hip-hop, k-indie, k-rock
j-pop: j-rock, city pop, anime
african: afrobeats, afrobeat, amapiano, highlife, african folk
caribbean: reggae, dancehall, dub, soca, ska
reggae: roots reggae, lovers rock
jazz: vocal jazz, smooth jazz, bebop, cool jazz, jazz fusion, swing, jazz funk, latin jazz, nu jazz
blues: electric blues, acoustic blues, soul blues
classical: piano, orchestral, baroque, romantic era, opera, choral, modern classical
christian: gospel, worship, christian pop, christian hip-hop, christian rock
soundtrack: film score, video game music, musical theatre, disney
indian: bollywood, punjabi, indian classical, indian indie
world: french pop, italian pop, german pop, turkish pop, arabic pop, mandopop, cantopop, thai pop, opm, \
indonesian pop, nordic pop, greek pop, balkan
other: holiday, children's, new age, comedy, spoken word
"""

_NEAR = """
pop~dance pop .95, pop~electropop .95, pop~teen pop .9, pop~synthpop .85, pop~indie pop .7, pop~pop rock .75
pop~bedroom pop .6, pop~art pop .6, pop~hyperpop .5, pop~europop .7, pop~adult contemporary .7
pop~singer-songwriter .6, pop~acoustic pop .75, pop~pop ballad .8, pop~disco .4, pop~contemporary rnb .4
pop~new wave .35, pop~folk pop .45, pop~edm .3, pop~pop rap .3, pop~pop punk .3, pop~soft rock .4
dance pop~edm .6, dance pop~house .45, dance pop~disco .6, dance pop~eurodance .6, dance pop~electropop .85
dance pop~teen pop .65, dance pop~europop .75, dance pop~synthpop .65, electropop~synthpop .8
electropop~hyperpop .6, electropop~indie pop .45, synthpop~new wave .75, synthpop~synthwave .7
indie pop~bedroom pop .85, indie pop~indie rock .65, indie pop~dream pop .65, indie pop~indie folk .5
indie pop~synthpop .5, indie pop~art pop .6, indie pop~singer-songwriter .5, bedroom pop~dream pop .65
bedroom pop~lo-fi .4, bedroom pop~alternative rnb .4, bedroom pop~singer-songwriter .5
acoustic pop~singer-songwriter .85, acoustic pop~folk pop .8, acoustic pop~indie folk .6
acoustic pop~pop ballad .55, acoustic pop~soft rock .5, singer-songwriter~folk .65
singer-songwriter~indie folk .75, singer-songwriter~folk rock .6, singer-songwriter~soft rock .55
singer-songwriter~americana .5, singer-songwriter~pop ballad .6, pop ballad~adult contemporary .8
pop ballad~soft rock .5, adult contemporary~soft rock .75, teen pop~pop punk .3
hip-hop~pop rap .8, hip-hop~lo-fi .45, hip-hop~french rap .5, hip-hop~german rap .5, hip-hop~phonk .5
hip-hop~emo rap .75, trap~melodic rap .75, trap~drill .7, trap~southern hip-hop .7, trap~gangsta rap .6
trap~cloud rap .65, trap~pop rap .55, trap~crunk .55, trap~phonk .4, trap~emo rap .5
melodic rap~emo rap .7, melodic rap~pop rap .7, melodic rap~alternative rnb .6, melodic rap~cloud rap .7
melodic rap~contemporary rnb .5, melodic rap~southern hip-hop .4, conscious hip-hop~boom bap .75
conscious hip-hop~jazz rap .75, conscious hip-hop~alternative hip-hop .75, conscious hip-hop~old school hip-hop .5
boom bap~old school hip-hop .85, boom bap~jazz rap .75, boom bap~gangsta rap .5, boom bap~lo-fi .5
boom bap~alternative hip-hop .5, old school hip-hop~west coast hip-hop .6, old school hip-hop~gangsta rap .6
old school hip-hop~funk .3, west coast hip-hop~gangsta rap .8, west coast hip-hop~southern hip-hop .4
southern hip-hop~crunk .85, southern hip-hop~gangsta rap .55, jazz rap~neo soul .5, jazz rap~lo-fi .65
jazz rap~alternative hip-hop .7, alternative hip-hop~cloud rap .5, uk rap~grime .85, uk rap~drill .55
lo-fi~chillout .6, lo-fi~nu jazz .45, lo-fi~downtempo .6, lo-fi~ambient .35, lo-fi~piano .3
rnb~contemporary rnb 1, rnb~alternative rnb .9, rnb~90s rnb .95, rnb~neo soul .85, rnb~soul .7
rnb~slow jams .95, rnb~new jack swing .8, rnb~classic soul .55, rnb~funk .35, rnb~melodic rap .35
rnb~gospel .25, contemporary rnb~alternative rnb .8, contemporary rnb~90s rnb .75, contemporary rnb~slow jams .85
contemporary rnb~neo soul .65, contemporary rnb~pop .35, alternative rnb~neo soul .65, alternative rnb~slow jams .6
alternative rnb~downtempo .35, 90s rnb~new jack swing .8, 90s rnb~slow jams .8, 90s rnb~neo soul .6
90s rnb~contemporary rnb .75, neo soul~soul .75, neo soul~classic soul .55, neo soul~jazz .4, neo soul~nu jazz .5
soul~classic soul 1, soul~funk .6, soul~disco .4, soul~gospel .45, soul~blues .4, soul~vocal jazz .35
classic soul~funk .6, classic soul~disco .5, classic soul~90s rnb .4, slow jams~classic soul .5, funk~disco .8
funk~jazz funk .7, funk~new jack swing .4, funk~french house .4, disco~house .5, disco~french house .75
disco~classic house .6, disco~soul .45, disco~pop .4
rock~alternative rock 1, rock~indie rock .85, rock~classic rock 1, rock~hard rock .95, rock~pop rock .75
rock~soft rock .6, rock~punk .75, rock~pop punk .7, rock~metal .55, rock~metalcore .4, rock~dream pop .4
rock~shoegaze .5, rock~new wave .6, rock~folk rock .6, rock~country rock .35, rock~latin rock .5, rock~emo .7
rock~grunge 1, rock~post-grunge .95, rock~nu metal .7, rock~blues rock .9, rock~southern rock .85
rock~rock and roll .8, rock~k-rock .3, rock~j-rock .4, rock~christian rock .5, rock~indie folk .3
alternative rock~indie rock .8, alternative rock~pop rock .6, alternative rock~grunge .95
alternative rock~post-grunge .95, alternative rock~post-punk .65, alternative rock~pop punk .65
alternative rock~emo .8, alternative rock~hard rock .55, alternative rock~new wave .5, alternative rock~indie pop .4
alternative rock~dream pop .6, alternative rock~shoegaze .7, alternative rock~britpop .9
alternative rock~nu metal .75, alternative rock~rap rock .7, alternative rock~industrial rock .6
indie rock~garage rock .75, indie rock~post-punk .7, indie rock~dream pop .65, indie rock~shoegaze .6
indie rock~britpop .7, indie rock~indie folk .55, indie rock~psychedelic rock .5, indie rock~bedroom pop .5
indie rock~emo .4, grunge~post-grunge .75, grunge~hard rock .5, grunge~shoegaze .3, grunge~punk .35
grunge~nu metal .35, post-grunge~hard rock .7, post-grunge~nu metal .65, post-grunge~pop rock .45
nu metal~rap rock .85, nu metal~metalcore .6, nu metal~industrial rock .6, nu metal~heavy metal .5
pop punk~emo .85, pop punk~pop rock .55, pop punk~ska punk .5, emo~metalcore .4, emo~indie rock .4
punk~garage rock .6, punk~grunge .4, punk~hardcore punk .9, post-punk~new wave .75, post-punk~shoegaze .5
hard rock~classic rock .75, hard rock~heavy metal .7, hard rock~glam metal .85, hard rock~blues rock .65
hard rock~southern rock .55, classic rock~blues rock .75, classic rock~southern rock .75, classic rock~folk rock .65
classic rock~soft rock .65, classic rock~psychedelic rock .75, classic rock~progressive rock .7
classic rock~rock and roll .65, classic rock~glam metal .65, classic rock~country rock .55, classic rock~new wave .4
soft rock~folk rock .7, soft rock~pop rock .65, soft rock~country rock .35, pop rock~britpop .5, pop rock~new wave .5
folk rock~folk .7, folk rock~americana .65, folk rock~indie folk .6, folk rock~country folk .55
southern rock~country rock .8, southern rock~outlaw country .5, southern rock~blues rock .7
blues rock~blues .7, blues rock~electric blues .75, rock and roll~rock .8, dream pop~shoegaze .85
heavy metal~thrash metal .8, heavy metal~glam metal .6, heavy metal~doom metal .6, metalcore~death metal .5
electronic~dance pop .35, electronic~nu jazz .25, electronic~lo-fi .3, electronic~disco .3, electronic~phonk .3
electronic~hyperpop .4, edm~dance pop .5, edm~house .7, edm~future bass .85, edm~dubstep .7, edm~trance .7
edm~hardstyle .7, edm~eurodance .55, edm~drum and bass .55, edm~bass house .8, edm~deep house .45
edm~tech house .6, edm~afro house .4, edm~melodic house .55, edm~french house .55, edm~electro .6
edm~bass music .75, edm~techno .4, big room~electro house .85, big room~progressive house .7
big room~hardstyle .6, big room~future house .5, big room~trance .45, electro house~bass house .65
progressive house~trance .6, progressive house~melodic house .8, progressive house~future bass .5
progressive house~melodic techno .5, progressive house~tropical house .4, deep house~tropical house .55
deep house~melodic house .75, deep house~tech house .55, deep house~classic house .6, deep house~slap house .5
deep house~afro house .55, deep house~downtempo .4, tech house~bass house .75, tech house~techno .45
tech house~classic house .55, tropical house~dance pop .5, tropical house~chillout .4, slap house~future house .55
melodic house~melodic techno .8, melodic house~afro house .5, classic house~french house .65, classic house~eurodance .5
melodic dubstep~future bass .85, dubstep~bass music .85, dubstep~drum and bass .45, future bass~bass music .55
drum and bass~breakbeat .55, uk garage~house .55, uk garage~breakbeat .5, uk garage~drum and bass .45
downtempo~ambient .55, downtempo~trip hop .95, downtempo~chillout .95, chillout~deep house .4, chillout~ambient .6
ambient~new age .7, ambient~modern classical .6, ambient~idm .5, ambient~piano .5, synthwave~electronic .7
trance~melodic techno .4, phonk~bass music .3
country~folk .3, country~country folk .9, country~modern country 1, country~90s country 1, country~classic country .95
country~country pop .9, country~country rock .85, country~americana .7, country~bluegrass .7, country~country rap .5
country~alternative country .7, country~red dirt .9, country~southern rock .4, country~bro country .95
modern country~country pop .75, modern country~bro country .9, modern country~country rock .7
modern country~90s country .6, modern country~red dirt .65, modern country~country rap .5, modern country~outlaw country .5
modern country~alternative country .45, classic country~honky tonk .85, classic country~outlaw country .8
classic country~90s country .65, classic country~bluegrass .5, classic country~country folk .55
outlaw country~red dirt .7, outlaw country~alternative country .65, outlaw country~country rock .65
outlaw country~americana .6, outlaw country~honky tonk .75, 90s country~honky tonk .65, 90s country~country pop .55
country folk~americana .85, country folk~alternative country .75, country folk~bluegrass .65, country folk~indie folk .55
country folk~red dirt .6, americana~alternative country .85, americana~indie folk .6, americana~folk .65
americana~bluegrass .65, americana~red dirt .65, red dirt~alternative country .7, red dirt~country rock .75
country pop~pop .4, country pop~pop rock .35, bluegrass~folk .55, country rock~folk rock .4
indie folk~folk pop .8, indie folk~folk .95, folk pop~folk .9, folk~traditional folk 1, folk~celtic .6
latin~latin pop .95, latin~reggaeton .95, latin~regional mexican .65, latin~brazilian .4, latin~flamenco .5
latin~latin rock .55, latin~latin trap .75, latin~bachata .85, latin~salsa .9, latin~merengue .9, latin~cumbia .85
latin~latin ballad .75, latin~latin alternative .65, latin pop~reggaeton .55, latin pop~latin ballad .85
latin pop~bachata .4, latin pop~latin rock .4, latin pop~latin alternative .55, latin pop~brazilian pop .4
latin pop~dance pop .3, latin pop~vallenato .4, latin pop~merengue .35, latin pop~salsa .35, latin pop~cumbia .35
reggaeton~latin trap .8, reggaeton~dembow .8, reggaeton~dancehall .45, reggaeton~brazilian funk .35
latin trap~trap .5, latin trap~corridos tumbados .35, bachata~merengue .35, bachata~bolero .4, bachata~latin ballad .4
salsa~merengue .55, salsa~cumbia .5, salsa~latin jazz .5, merengue~dembow .35, merengue~cumbia .4
cumbia~vallenato .6, cumbia~tejano .5, latin ballad~bolero .8, corridos tumbados~corridos .85, banda~norteño .75
corridos~norteño .75, mariachi~banda .6, bossa nova~mpb .75, bossa nova~cool jazz .5, bossa nova~vocal jazz .5
mpb~samba .7, samba~pagode .9, bossa nova~samba .6
k-pop~k-pop dance 1, k-pop~k-pop ballads .8, k-pop~k-rnb .55, k-pop~k-hip-hop .45, k-pop~k-indie .4, k-pop~k-rock .5
k-pop dance~dance pop .3, k-pop ballads~k-indie .5, k-rnb~k-indie .55, k-rnb~k-hip-hop .65, k-rnb~alternative rnb .35
k-rnb~k-pop ballads .5, k-rock~k-indie .5, j-pop~anime .85, j-pop~city pop .7, j-pop~j-rock .7, anime~j-rock .75
city pop~disco .3, afrobeats~amapiano .65, afrobeats~dancehall .55, afrobeats~afro house .4, afrobeats~afrobeat .35
amapiano~afro house .65, amapiano~deep house .35, afrobeat~funk .4, afrobeat~highlife .7, african~afro house .3
reggae~dub .75, reggae~dancehall .55, reggae~ska .55, reggae~lovers rock .95, dancehall~soca .55
jazz~vocal jazz .95, jazz~bossa nova .4, jazz~swing .9, jazz~jazz rap .25, jazz~blues .3, vocal jazz~swing .8
vocal jazz~adult contemporary .35, smooth jazz~jazz funk .6, smooth jazz~chillout .35, smooth jazz~neo soul .35
bebop~cool jazz .8, cool jazz~vocal jazz .55, jazz fusion~jazz funk .75, jazz fusion~nu jazz .65, nu jazz~trip hop .4
blues~soul blues .95, blues~classic soul .3, piano~modern classical .85, piano~romantic era .7, piano~new age .6
modern classical~film score .7, modern classical~orchestral .7, orchestral~film score .7, orchestral~romantic era .85
orchestral~baroque .75, film score~ambient .35, christian~christian pop 1, gospel~worship .6, gospel~soul .4
worship~christian pop .75, christian pop~christian rock .6, christian hip-hop~hip-hop .5
musical theatre~disney .7, bollywood~indian indie .5, punjabi~bollywood .55, holiday~vocal jazz .15
"""

GENRE_ALIASES = {
    "rap": "hip-hop", "hip hop": "hip-hop", "hiphop": "hip-hop", "alternative": "alternative rock",
    "alt": "alternative rock", "indie": "indie rock", "acoustic": "acoustic pop", "k-pop girl groups": "k-pop",
    "k-pop boy groups": "k-pop", "urbano latino": "reggaeton", "garage": "uk garage", "emo rock": "emo",
    "punk rock": "punk", "traditional country": "classic country", "contemporary country": "modern country",
    "texas country": "red dirt", "afro pop": "afrobeats", "instrumental": "ambient", "r&b": "rnb",
}
BROAD = {
    "indie": ("indie rock", "indie pop", "bedroom pop", "indie folk", "dream pop"),
    "alternative": ("alternative rock", "indie rock", "dream pop", "post-punk", "indie pop"),
    "acoustic": ("acoustic pop", "indie folk", "singer-songwriter", "folk pop", "country folk"),
}


def _parse_tree() -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    parents: dict[str, list[str]] = {}
    for line in _TREE.strip().splitlines():
        parent, children = line.split(": ")
        parents.setdefault(parent, [])
        for child in children.split(", "):
            parents.setdefault(child.strip(), []).append(parent)
    return {g: tuple(p) for g, p in parents.items()}, tuple(parents)


PARENTS, GENRES = _parse_tree()
_INDEX = {g: i for i, g in enumerate(GENRES)}


def ancestors(genre: str) -> set[str]:
    found: set[str] = set()
    todo = list(PARENTS.get(genre, ()))
    while todo:
        g = todo.pop()
        if g not in found:
            found.add(g)
            todo.extend(PARENTS.get(g, ()))
    return found


def _similarity() -> list[list[float]]:
    """How well a song of genre [column] answers a request for genre [row]."""
    up = {g: ancestors(g) for g in GENRES}
    roots = {g: {a for a in up[g] | {g} if not PARENTS[a]} for g in GENRES}
    table = []
    for want in GENRES:
        row = []
        for have in GENRES:
            if want == have:
                value = 1.0
            elif want in up[have]:
                value = 0.9
            elif have in up[want]:
                value = 0.5
            elif set(PARENTS[want]) & set(PARENTS[have]) - {"other", "world"}:
                value = 0.3
            elif roots[want] & roots[have] - {"other", "world"}:
                value = 0.2
            else:
                value = 0.0
            row.append(value)
        table.append(row)
    for pair in _NEAR.replace("\n", ", ").split(", "):
        if not pair.strip():
            continue
        names, value = pair.strip().rsplit(" ", 1)
        a, b = names.split("~")
        i, j = _INDEX[a], _INDEX[b]
        table[i][j] = float(value)
        if a not in up[b]:
            table[j][i] = float(value)
    return table


SIMILARITY = _similarity()


def genre_label(tag: str) -> str | None:
    """Canonical genre for a parser or catalog tag, or None if it isn't one."""
    tag = " ".join(tag.lower().replace("_", " ").split())
    tag = GENRE_ALIASES.get(tag, tag)
    return tag if tag in _INDEX else None


def genre_index(genre: str) -> int:
    return _INDEX[genre]


_FUSIONS = """
jazz+hip-hop: jazz rap | jazz+electronic: nu jazz | jazz+house: jazz house | jazz+deep house: jazz house | jazz+funk: jazz funk
jazz+drum and bass: jazzy drum and bass | jazz+rock: jazz fusion | jazz+metal: jazz metal | jazz+latin: latin jazz | jazz+pop: jazz pop
jazz+blues: jazz blues | jazz+african: african jazz | jazz+gospel: gospel jazz | jazz+flamenco: flamenco jazz | jazz+samba: samba jazz
jazz+brazilian: bossa nova | jazz+lo-fi: lo-fi | jazz+classical: third stream
folk+rock: folk rock | folk+pop: folk pop | folk+country: country folk | folk+electronic: folktronica | folk+punk: folk punk
folk+metal: folk metal | celtic+punk: celtic punk | celtic+rock: celtic rock | celtic+metal: celtic metal | balkan+punk: gypsy punk
country+hip-hop: country rap | country+pop: country pop | country+rock: country rock | country+soul: country soul
country+punk: country punk | country+gospel: country gospel | country+rock and roll: rockabilly
blues+rock: blues rock | blues+punk: punk blues | blues+soul: soul blues | blues+gospel: gospel blues | blues+african: african blues
soul+hip-hop: hip hop soul | soul+electronic: electronic soul | soul+rock: soul rock | soul+gospel: gospel soul | soul+latin: latin soul
rnb+electronic: electronic soul | rnb+trap: trap soul | rnb+gospel: gospel r&b | funk+soul: funk soul | funk+rock: funk rock
funk+metal: funk metal | funk+punk: dance punk | funk+hip-hop: funk rap | funk+disco: disco funk | funk+latin: latin funk
funk+african: afro funk | funk+electronic: nu funk | disco+house: nu disco | disco+electronic: nu disco | disco+punk: dance punk
disco+pop: disco pop | disco+african: afro disco
rock+hip-hop: rap rock | rock+electronic: electronic rock | rock+pop: pop rock | rock+reggae: reggae rock | rock+latin: latin rock
rock+classical: symphonic rock | rock+orchestral: symphonic rock | rock+samba: samba rock | rock+christian: christian rock
indie rock+electronic: indietronica | indie+electronic: indietronica | indie pop+electronic: indietronica
metal+hip-hop: rap metal | metal+trap: trap metal | metal+electronic: industrial metal | metal+classical: symphonic metal
metal+orchestral: symphonic metal | metal+opera: symphonic metal | metal+punk: crossover thrash | metal+christian: christian metal
punk+pop: pop punk | punk+reggae: ska punk | punk+hip-hop: punk rap | punk+electronic: electropunk | punk+surf rock: surf punk
emo+hip-hop: emo rap | pop+hip-hop: pop rap | pop+electronic: electropop | pop+latin: latin pop | pop+african: afro pop
pop+reggae: reggae fusion | pop+classical: classical crossover | pop+opera: operatic pop | pop+christian: christian pop
pop+flamenco: flamenco pop | flamenco+rock: flamenco fusion
latin+hip-hop: latin hip hop | latin+trap: latin trap | latin+house: latin house | latin+electronic: latin house
tango+electronic: electrotango | cumbia+electronic: digital cumbia | bossa nova+electronic: bossa electronica
indian+electronic: asian underground | indian+hip-hop: desi hip hop | indian+rock: raga rock | arabic+trap: arabic trap
african+electronic: afro house | african+house: afro house | african folk+house: afro house | african folk+electronic: afro house
african folk+jazz: african jazz | african+soul: afro soul | african+trap: afro trap
reggae+electronic: dub | reggae+drum and bass: ragga jungle | swing+electronic: electro swing | swing+house: electro swing
hip-hop+house: hip house | hip-hop+christian: christian hip hop | hip-hop+gospel: gospel rap | house+gospel: gospel house
trap+edm: edm trap | electronic+ambient: ambient techno | electronic+classical: modern classical
"""
_ALIKE = {"edm": "electronic", "contemporary rnb": "rnb", "alternative rock": "rock", "heavy metal": "metal", "orchestral": "classical"}


@lru_cache(maxsize=1)
def _fusions() -> dict[frozenset[str], str]:
    pairs = (cell.strip().partition(": ") for cell in _FUSIONS.strip().replace("\n", " | ").split(" | "))
    return {frozenset(pair.split("+")): style for pair, _, style in pairs}


def fusion(one: str, other: str) -> str:
    """The style that is both of these sounds at once, if it has a name of its own."""
    known = _fusions()
    tries = ({one, other}, {_ALIKE.get(one, one), other}, {one, _ALIKE.get(other, other)},
             {_ALIKE.get(one, one), _ALIKE.get(other, other)})
    return next((known[frozenset(pair)] for pair in tries if frozenset(pair) in known), "")


FEELINGS = tuple("""gentle smooth dreamy sad dark angry happy hopeful playful romantic sexy nostalgic hype confident epic
fast party club workout driving night study sleep dinner morning summer cozy singalong family celebration""".split())


@dataclass(frozen=True)
class Cue:
    """What a requested mood or setting sounds like. The ranges, from 1 to 9, are preferences, not filters.

    `feel` says which of `FEELINGS` it asks for, and how much. `clean` prefers family-friendly songs.
    """

    energy: tuple[float, float] | None = None
    valence: tuple[float, float] | None = None
    dance: tuple[float, float] | None = None
    feel: dict[str, float] = field(default_factory=dict)
    clean: bool = False


def _cue(energy=None, valence=None, dance=None, feel="", clean=False) -> Cue:
    wanted = {}
    for name, _, weight in (part.strip().partition("=") for part in feel.split(",")):
        if name not in FEELINGS:
            raise ValueError(f"Unknown feeling: {name}")
        wanted[name] = float(weight or 1)
    return Cue(energy, valence, dance, wanted, clean)


CUES: dict[str, Cue] = {
    "chill": _cue((2, 5), (4, 8), None, "smooth, gentle=.6"),
    "mellow": _cue((2, 4.5), (3, 7), None, "smooth, gentle=.8"),
    "soft": _cue((1, 4), (3, 7), None, "gentle"),
    "smooth": _cue((2, 5.5), (4, 8), None, "smooth"),
    "sad": _cue((1, 5), (1, 3.5), None, "sad"),
    "melancholy": _cue((1, 5), (1, 4), None, "sad=.9, dreamy=.3"),
    "heartbreak": _cue((1, 6), (1, 4), None, "sad"),
    "moody": _cue((2, 5.5), (2, 5), None, "dark=.7, night=.6, smooth=.3"),
    "dark": _cue((3, 8), (1, 4), None, "dark"),
    "happy": _cue((5, 8), (7, 9), (5, 9), "happy"),
    "uplifting": _cue((5, 8), (6.5, 9), None, "hopeful, happy=.5"),
    "hopeful": _cue((3, 7), (5, 8.5), None, "hopeful"),
    "playful": _cue((5, 8), (6.5, 9), (5, 9), "playful"),
    "funny": _cue((4, 8), (6, 9), None, "playful"),
    "romantic": _cue((2, 5.5), (4.5, 8.5), None, "romantic"),
    "love": _cue((2, 7), (5, 9), None, "romantic"),
    "sensual": _cue((2, 6), (4, 7.5), None, "sexy"),
    "dreamy": _cue((1, 5), (3.5, 7.5), None, "dreamy"),
    "atmospheric": _cue((2, 6), (2, 7), None, "dreamy"),
    "nostalgic": _cue((2, 7), (3.5, 8), None, "nostalgic"),
    "bittersweet": _cue((2, 6.5), (3, 6), None, "nostalgic=.7, sad=.6"),
    "calm": _cue((1, 3.5), (4, 7.5), None, "gentle, smooth=.5"),
    "energetic": _cue((7, 9), (5, 9), (5, 9), "hype=.7, workout=.7"),
    "hype": _cue((7, 9), (4.5, 9), (5, 9), "hype"),
    "aggressive": _cue((7, 9), (1, 5.5), None, "angry, hype=.3"),
    "rebellious": _cue((6, 9), (3, 8), None, "angry=.6, confident=.6"),
    "intense": _cue((7, 9), (2, 7), None, "epic=.5, angry=.5, hype=.3"),
    "epic": _cue((6, 9), (4, 8.5), None, "epic"),
    "confident": _cue((5.5, 9), (5, 9), (5, 9), "confident"),
    "empowering": _cue((5, 9), (5, 9), None, "confident=.8, hopeful=.6"),
    "ballad": _cue((1.5, 4.5), None, (1, 4.5), "gentle=.7"),
    "lonely": _cue((1, 5), (1, 4), None, "sad=.8, night=.4"),
    "gritty": _cue((5, 9), (2, 6), None, "angry=.4, dark=.5, confident=.4"),
    "spiritual": _cue((2, 7), (4, 9), None, "hopeful=.8, gentle=.3"),
    "cozy": _cue((1.5, 4.5), (4.5, 8), None, "cozy"),
    "late night": _cue((2, 6), (2.5, 7), None, "night"),
    "night": _cue((2.5, 7), (3, 7.5), None, "night"),
    "morning": _cue((2.5, 6), (5.5, 9), None, "morning"),
    "sunday morning": _cue((1.5, 4.5), (5.5, 8.5), None, "morning, gentle=.4"),
    "afternoon": _cue((3, 6.5), (5, 8.5), None, "morning=.5, summer=.4, smooth=.4"),
    "sunset": _cue((3, 6), (5, 8.5), None, "summer=.5, smooth=.6, dreamy=.4"),
    "summer": _cue((5, 8.5), (6.5, 9), (5, 9), "summer"),
    "winter": _cue((1.5, 5.5), (3, 7), None, "cozy=.8"),
    "autumn": _cue((2, 5), (3, 7), None, "cozy=.8, nostalgic=.4"),
    "rainy": _cue((1.5, 4.5), (2.5, 6), None, "cozy"),
    "workout": _cue((7.5, 9), (4.5, 9), (5, 9), "workout"),
    "lifting": _cue((7.5, 9), (3, 8), (4, 9), "workout, hype=.6"),
    "running": _cue((7, 9), (5.5, 9), (6, 9), "workout"),
    "yoga": _cue((1, 3.5), (4.5, 8), None, "gentle=.8, sleep=.5"),
    "party": _cue((6.5, 9), (6, 9), (7, 9), "party"),
    "club": _cue((7, 9), (5, 9), (7.5, 9), "club"),
    "pregame": _cue((7, 9), (6, 9), (6.5, 9), "party=.7, hype=.8"),
    "danceable": _cue((6, 9), (5.5, 9), (7.5, 9), "club=.9, party=.5"),
    "driving": _cue((4.5, 8), (4.5, 8.5), None, "driving"),
    "road trip": _cue((5, 8), (5.5, 9), None, "driving, singalong=.4"),
    "night drive": _cue((3.5, 7), (3, 7), None, "driving=.7, night=.8"),
    "commute": _cue((4, 7.5), (5, 8.5), None, "driving=.6, morning=.4"),
    "travel": _cue((3, 6.5), (4.5, 8), None, "driving=.7, hopeful=.3"),
    "focus": _cue((2, 5), (4, 7.5), None, "study"),
    "study": _cue((1.5, 4.5), (3.5, 7.5), None, "study"),
    "work": _cue((3, 6.5), (5, 8.5), None, "study=.6, smooth=.4"),
    "sleep": _cue((1, 2.8), (3.5, 7.5), None, "sleep"),
    "relax": _cue((1.5, 4.5), (4.5, 8), None, "smooth=.6, gentle=.7"),
    "dinner": _cue((2, 4.8), (5, 8.5), None, "dinner", clean=True),
    "cooking": _cue((4, 7), (6, 9), None, "dinner=.6, happy=.6"),
    "cleaning": _cue((6, 8.5), (6.5, 9), (6, 9), "happy=.6, party=.5, singalong=.3"),
    "brunch": _cue((3, 6), (6, 9), None, "dinner=.6, morning=.6, happy=.3", clean=True),
    "coffee": _cue((2, 4.5), (4.5, 8), None, "morning=.8, cozy=.5"),
    "cookout": _cue((5, 8), (6.5, 9), (5.5, 9), "summer=.8, party=.5, family=.4"),
    "pool": _cue((5, 8), (6.5, 9), (6, 9), "summer, party=.4"),
    "beach": _cue((3.5, 7.5), (6, 9), None, "summer"),
    "rooftop": _cue((4, 7), (5, 8.5), (5.5, 9), "summer=.5, smooth=.6, night=.3"),
    "date night": _cue((2.5, 5.5), (5, 8.5), None, "romantic=.7, smooth=.4, sexy=.4"),
    "wedding": _cue((4, 8), (6.5, 9), None, "celebration=.8, romantic=.7", clean=True),
    "first dance": _cue((1.5, 4.5), (5.5, 9), None, "romantic, gentle=.5", clean=True),
    "breakup": _cue((1.5, 6.5), (1, 4.5), None, "sad=.8"),
    "moving on": _cue((4.5, 8.5), (4.5, 8.5), None, "hopeful=.5, confident=.7"),
    "singalong": _cue((5, 8.5), (5, 9), None, "singalong"),
    "campfire": _cue((2, 5), (4.5, 8), None, "cozy=.5, singalong=.6, gentle=.4"),
    "gaming": _cue((6.5, 9), (3, 8), None, "hype=.5, epic=.5, workout=.4"),
    "stadium": _cue((7, 9), (5.5, 9), None, "hype=.7, singalong=.7, epic=.4"),
    "celebration": _cue((6, 9), (7, 9), (5, 9), "celebration"),
    "girls night": _cue((6, 9), (6, 9), (6.5, 9), "party=.7, confident=.5, singalong=.5"),
    "family": _cue((3, 7), (6, 9), None, "family", clean=True),
    "church": _cue((2, 7), (5, 9), None, "hopeful=.8, gentle=.3", clean=True),
    "holiday": _cue((2, 8), (5, 9), None, "family=.6, celebration=.6, cozy=.4", clean=True),
    "line dance": _cue((5.5, 8.5), (6, 9), (6.5, 9), "party=.6, club=.4"),
    "tailgate": _cue((6, 8.5), (6, 9), (5, 9), "party=.7, singalong=.5"),
    "stargazing": _cue((1, 4), (3.5, 7.5), None, "dreamy, gentle=.5"),
    "bath": _cue((1.5, 4), (4.5, 8), None, "gentle=.8, smooth=.6"),
    "shower": _cue((5.5, 8), (6.5, 9), (5, 9), "singalong=.7, happy=.5"),
}
DESCRIPTIVE = frozenset(list(CUES)[:list(CUES).index("late night")])


def opposite(one: str, other: str) -> bool:
    """Whether two moods pull apart: "sad" and "happy" do, "sad" and "calm" don't."""
    if one not in DESCRIPTIVE or other not in DESCRIPTIVE:
        return False
    a, b = CUES[one], CUES[other]
    ranges = (a.energy, b.energy), (a.valence, b.valence)
    return any(x and y and (x[0] > y[1] or y[0] > x[1]) for x, y in ranges)


def _topics(text: str) -> dict[str, dict[str, float]]:
    out = {}
    for line in text.strip().splitlines():
        cue, _, rest = line.partition(": ")
        if cue not in CUES:
            raise ValueError(f"Unknown cue: {cue}")
        out[cue] = {name: float(w or 1) for name, _, w in (p.strip().partition("=") for p in rest.split(","))}
    return out


CUE_TOPICS = _topics("""
heartbreak: breakup
breakup: breakup
moving on: moving on, self-love=.6
lonely: loneliness, long distance=.5
love: love
romantic: love
wedding: marriage, love
first dance: marriage, love
date night: love=.8, sex=.5
sensual: sex, love=.4
empowering: self-love, resilience=.8, independence=.6
confident: self-love=.7, money=.4, success=.4
hopeful: hope
uplifting: hope=.6, joy=.6, resilience=.6
happy: joy=.6
nostalgic: memories, growing up=.8
bittersweet: memories=.6, leaving=.6
spiritual: faith
church: faith
summer: summer=.8
winter: winter
autumn: autumn
rainy: rain=.8
beach: summer=.8, the ocean=.7
pool: summer=.8
road trip: travel=.7, driving=.7, freedom=.5
driving: driving=.6, travel=.4
night drive: driving=.5, night=.6
late night: night=.4
night: night=.6
morning: morning=.8, hope=.5
sunday morning: morning=.6, comfort=.4
party: partying=.5, dancing=.4
pregame: partying=.6, dancing=.4
club: dancing=.4, partying=.4
danceable: dancing=.4
celebration: celebration=.8, success=.4
family: family=.4, community=.3
travel: travel
stargazing: space=.8, night=.4
girls night: friendship=.4, independence=.5, partying=.4
cookout: summer=.4, celebration=.4, country life=.2
tailgate: country life=.4, partying=.4, drinking=.3
line dance: dancing=.5, country life=.4
work: work=.3
cozy: comfort=.5, love=.2
rebellious: rebellion
workout: resilience=.3, fighting=.3, self-love=.2
lifting: fighting=.4, resilience=.3
running: resilience=.4, freedom=.3
stadium: fighting=.5, celebration=.4, success=.4
""")
CUE_ALIASES = {
    "vibey": "chill", "date": "date night", "melancholic": "melancholy", "heartbroken": "heartbreak", "gym": "workout",
    "reading": "coffee", "dance": "danceable", "victory": "celebration", "road": "road trip", "bbq": "cookout",
}


def cue_label(tag: str) -> str | None:
    tag = " ".join(tag.lower().split())
    tag = CUE_ALIASES.get(tag, tag)
    return tag if tag in CUES else None
