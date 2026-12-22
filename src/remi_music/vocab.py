"""One vocabulary for prompts and songs: genres, moods, scenes and how they relate.

The parser turns words into these labels, the atlas (`atlas.py`) describes songs with
them, and matching compares the two. Labels are plain English so a wrong song label can
be fixed by editing one line of `resources/atlas.tsv`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

# Titles of songs and records nobody wants outside the holidays.
SEASONAL = re.compile(r"\b(?:christmas|xmas|navidad|santa|jingle|winter wonderland|silent night|mistletoe|sleigh|rudolph|no[eë]l|"
                      r"yule\w*|weihnacht\w*|natale?|hanukkah|halloween|advent|holidays?)\b", re.I)

# ---- genres ----------------------------------------------------------------
# "parent: child, child". A request for a parent accepts every descendant.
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

# Neighbors the tree misses. A song in one is a partial answer to a request for the other.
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

# Everyday spellings -> label. Labels themselves always work. `None` parents stay broad.
GENRE_ALIASES = {
    "rap": "hip-hop", "hip hop": "hip-hop", "hiphop": "hip-hop", "alternative": "alternative rock",
    "alt": "alternative rock", "indie": "indie rock", "acoustic": "acoustic pop", "k-pop girl groups": "k-pop",
    "k-pop boy groups": "k-pop", "urbano latino": "reggaeton", "garage": "uk garage", "emo rock": "emo",
    "punk rock": "punk", "traditional country": "classic country", "contemporary country": "modern country",
    "texas country": "red dirt", "afro pop": "afrobeats", "instrumental": "ambient", "r&b": "rnb",
}
# Asking for "indie" means a scene, not one sound. The first label is the strongest.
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
                value = 0.5  # the song's label is broader than the request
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
        # An explicit parent-child value says how typical the child is of the parent.
        # The reverse direction keeps "the label is broader than the request".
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


# What two sounds make when a request mixes them ("jazz meets hip-hop"), by top-level family.
_FUSIONS = """
jazz+hip-hop: jazz rap | country+hip-hop: country rap | rock+hip-hop: rap rock, nu metal | metal+hip-hop: nu metal, rap rock
jazz+electronic: nu jazz | jazz+funk: jazz funk, jazz fusion | jazz+rock: jazz fusion | jazz+latin: latin jazz, bossa nova
jazz+soul: neo soul, vocal jazz | jazz+rnb: neo soul, nu jazz | jazz+lo-fi: lo-fi, jazz rap | jazz+brazilian: bossa nova
folk+rock: folk rock | folk+pop: folk pop, indie folk | folk+country: country folk, americana | folk+electronic: indie folk, downtempo
country+pop: country pop | country+rock: country rock, southern rock | country+soul: southern soul, americana
blues+rock: blues rock | soul+hip-hop: neo soul, jazz rap | rnb+hip-hop: melodic rap, contemporary rnb | rnb+pop: contemporary rnb
rnb+electronic: alternative rnb, future bass | punk+pop: pop punk | punk+reggae: ska punk | rock+reggae: ska punk, reggae
latin+hip-hop: latin trap, reggaeton | latin+rock: latin rock | latin+pop: latin pop | punk+hip-hop: rap rock, emo rap
funk+electronic: french house, electro | rock+electronic: industrial rock, synthpop, new wave | emo+hip-hop: emo rap
metal+punk: metalcore, hardcore punk | metal+electronic: industrial rock, nu metal | classical+electronic: modern classical, downtempo
classical+rock: progressive rock | classical+metal: heavy metal, progressive rock | christian+hip-hop: christian hip-hop
christian+rock: christian rock | christian+pop: christian pop | k-pop+rnb: k-rnb | k-pop+hip-hop: k-hip-hop | k-pop+rock: k-rock
african+electronic: afro house, amapiano | african+pop: afrobeats | african+jazz: afrobeat | reggae+electronic: dub
swing+electronic: electro swing | punk+funk: post-punk
"""


@lru_cache(maxsize=1)
def _fusions() -> dict[frozenset[str], tuple[str, ...]]:
    cells = [c.strip().partition(": ") for c in _FUSIONS.replace("\n", " | ").split("|") if c.strip()]
    return {frozenset(pair.split("+")): tuple(x for x in labels.split(", ") if x in _INDEX) for pair, _, labels in cells}


def fusion(one: str, other: str) -> tuple[str, ...]:
    """Labels for music that is both sounds at once, closest families first. Empty if there is no such style."""
    for a in (one, *sorted(ancestors(one))):
        for b in (other, *sorted(ancestors(other))):
            if a != b and (hit := _fusions().get(frozenset((a, b)))):
                return hit
    return ()


# ---- songs: moods and scenes -------------------------------------------------
MOODS = tuple("""happy uplifting playful confident hype aggressive rebellious epic romantic sensual tender dreamy
calm melancholic sad heartbroken longing bitter dark moody nostalgic hopeful empowering smooth intense funny
spiritual lonely gritty""".split())
SCENES = tuple(s.strip() for s in """workout, running, party, club, pregame, dance practice, driving, road trip,
night drive, late night, morning, study, work, sleep, relax, dinner, cooking, cleaning, brunch, beach, summer, pool,
cookout, rainy day, winter, autumn, wedding, first dance, date night, breakup, singalong, campfire, gaming, yoga,
commute, sunset, stargazing, stadium, celebration, girls night, family, church, holiday, travel, line dance, tailgate,
coffee shop""".replace("\n", " ").split(","))


@dataclass(frozen=True)
class Cue:
    """What a requested mood or scene sounds like, on 1-9 scales. Ranges are preferences, not filters."""

    energy: tuple[float, float] | None = None
    valence: tuple[float, float] | None = None
    dance: tuple[float, float] | None = None
    moods: dict[str, float] = field(default_factory=dict)
    scenes: dict[str, float] = field(default_factory=dict)
    avoid: frozenset[str] = frozenset()
    acoustic: float = 0.0  # >0 prefers acoustic recordings
    clean: bool = False  # prefer family-friendly songs


def _cue(energy=None, valence=None, dance=None, moods="", scenes="", avoid="", **kw) -> Cue:
    def weighted(text: str) -> dict[str, float]:
        out = {}
        for part in filter(None, (p.strip() for p in text.split(","))):
            name, _, weight = part.partition("=")
            out[name] = float(weight or 1)
        return out

    m, s = weighted(moods), weighted(scenes)
    skip = frozenset(p.strip() for p in avoid.split(",") if p.strip())
    unknown = (set(m) | skip) - set(MOODS) - set(SCENES) | set(s) - set(SCENES)
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}")
    return Cue(energy, valence, dance, m, s, skip, **kw)


_LOW = "aggressive, hype, party, club, workout"
_DOWN = "sad, heartbroken, lonely, melancholic, bitter"
CUES: dict[str, Cue] = {
    # moods
    "chill": _cue((2, 5), (4, 8), None, "calm, smooth, dreamy=.6, tender=.4", "relax, sunset=.5, coffee shop=.5",
                  _LOW + ", heartbroken"),
    "mellow": _cue((2, 4.5), (3, 7), None, "calm, smooth, tender=.7, dreamy=.6, melancholic=.3",
                   "relax, coffee shop=.6, dinner=.4", _LOW),
    "soft": _cue((1, 4), (3, 7), None, "tender, calm, dreamy=.7, romantic=.4", "relax, sleep=.6, coffee shop=.5", _LOW),
    "smooth": _cue((2, 5.5), (4, 8), None, "smooth, sensual=.6, romantic=.6, calm=.5", "dinner=.7, date night=.6, relax=.6",
                   "aggressive, hype, gritty, workout"),
    "sad": _cue((1, 5), (1, 3.5), None, "sad, heartbroken, melancholic=.8, lonely=.8, longing=.6", "breakup=.7, rainy day=.4",
                "happy, hype, party, celebration, playful, club"),
    "melancholy": _cue((1, 5), (1, 4), None, "melancholic, sad=.8, lonely=.7, longing=.7, moody=.5", "rainy day=.7",
                       "happy, hype, party, playful, club"),
    "heartbreak": _cue((1, 6), (1, 4), None, "heartbroken, sad=.9, longing=.7, bitter=.6, lonely=.7", "breakup",
                       "happy, hype, party, celebration, club, wedding"),
    "moody": _cue((2, 5.5), (2, 5), None, "moody, dark=.6, melancholic=.6, sensual=.4, lonely=.4",
                  "late night=.7, night drive=.7", "happy, playful, party, singalong"),
    "dark": _cue((3, 8), (1, 4), None, "dark, moody=.8, intense=.7, gritty=.6, aggressive=.4", "late night=.5",
                 "happy, playful, tender, wedding"),
    "happy": _cue((5, 8), (7, 9), (5, 9), "happy, uplifting=.8, playful=.7", "summer=.5, singalong=.4", _DOWN + ", dark"),
    "uplifting": _cue((5, 8), (6.5, 9), None, "uplifting, hopeful=.9, happy=.7, empowering=.8", "morning=.4", _DOWN + ", dark"),
    "hopeful": _cue((3, 7), (5, 8.5), None, "hopeful, uplifting=.9, tender=.4, spiritual=.3", "morning=.4", "bitter, dark, aggressive"),
    "playful": _cue((5, 8), (6.5, 9), (5, 9), "playful, happy=.8, funny=.7", "party=.4, girls night=.4", _DOWN + ", dark"),
    "funny": _cue((4, 8), (6, 9), None, "funny, playful=.9", "", _DOWN),
    "romantic": _cue((2, 5.5), (4.5, 8.5), None, "romantic, tender=.8, sensual=.5", "date night, wedding=.5, first dance=.5",
                     "heartbroken, bitter, aggressive, hype, dark, lonely, breakup"),
    "love": _cue((2, 7), (5, 9), None, "romantic, tender=.7, happy=.4", "date night=.7, wedding=.7",
                 "heartbroken, bitter, aggressive, dark, breakup"),
    "sensual": _cue((2, 6), (4, 7.5), None, "sensual, romantic=.7, smooth=.7", "date night, late night=.8",
                    "aggressive, funny, sad, workout"),
    "dreamy": _cue((1, 5), (3.5, 7.5), None, "dreamy, calm=.6, tender=.4, moody=.3", "stargazing=.9, sleep=.5, sunset=.5, night drive=.4",
                   _LOW + ", gritty"),
    "atmospheric": _cue((2, 6), (2, 7), None, "dreamy, moody=.7, dark=.4, calm=.4", "night drive=.6, late night=.6", "funny, playful"),
    "nostalgic": _cue((2, 7), (3.5, 8), None, "nostalgic, tender=.5, longing=.5, hopeful=.3", "road trip=.4, singalong=.4", "aggressive, dark"),
    "bittersweet": _cue((2, 6.5), (3, 6), None, "nostalgic, melancholic=.9, longing=.8, hopeful=.5, tender=.5", "", "aggressive, funny, party"),
    "calm": _cue((1, 3.5), (4, 7.5), None, "calm, tender=.6, dreamy=.6", "relax, yoga=.6, sleep=.5", _LOW + ", intense, dark"),
    "energetic": _cue((7, 9), (5, 9), (5, 9), "hype=.7, happy=.6, uplifting=.6, confident=.4", "workout=.6, party=.6, running=.6",
                      "calm, sad, heartbroken, sleep, melancholic, tender"),
    "hype": _cue((7, 9), (4.5, 9), (5, 9), "hype, confident=.8, aggressive=.4, epic=.4", "pregame, workout=.8, party=.7, stadium=.6",
                 "calm, sad, tender, sleep, melancholic, heartbroken, romantic"),
    "aggressive": _cue((7, 9), (1, 5.5), None, "aggressive, intense=.8, gritty=.7, rebellious=.8, bitter=.6, dark=.4", "workout=.4",
                       "calm, tender, romantic, happy, sleep, playful, relax, dreamy"),
    "rebellious": _cue((6, 9), (3, 8), None, "rebellious, aggressive=.6, confident=.6, gritty=.6", "", "calm, tender, sleep"),
    "intense": _cue((7, 9), (2, 7), None, "intense, epic=.7, aggressive=.6, dark=.4", "workout=.6", "calm, tender, sleep, playful"),
    "epic": _cue((6, 9), (4, 8.5), None, "epic, intense=.6, uplifting=.6", "stadium, celebration=.6", "calm, funny, sleep"),
    "confident": _cue((5.5, 9), (5, 9), (5, 9), "confident, empowering=.9, hype=.6, playful=.4", "girls night=.6, pregame=.6, workout=.4",
                      _DOWN + ", tender, longing"),
    "empowering": _cue((5, 9), (5, 9), None, "empowering, confident=.9, uplifting=.7, hopeful=.5", "girls night=.5, workout=.4",
                       "heartbroken, lonely, sad, longing"),
    "ballad": _cue((1.5, 4.5), None, (1, 4.5), "tender, romantic=.8, longing=.7, sad=.5, dreamy=.4", "first dance=.4, relax=.3",
                   _LOW + ", funny"),
    "lonely": _cue((1, 5), (1, 4), None, "lonely, sad=.8, longing=.8, melancholic=.8", "late night=.5, rainy day=.4", "happy, party, hype"),
    "gritty": _cue((5, 9), (2, 6), None, "gritty, dark=.6, aggressive=.6, rebellious=.5", "", "tender, dreamy, playful"),
    "spiritual": _cue((2, 7), (4, 9), None, "spiritual, hopeful=.7, uplifting=.7", "church, morning=.3", "aggressive, sensual, dark"),
    "cozy": _cue((1.5, 4.5), (4.5, 8), None, "calm, tender=.8, smooth=.5, nostalgic=.4", "coffee shop, rainy day=.7, winter=.6, relax=.8",
                 _LOW, acoustic=.5),
    # time and weather
    "late night": _cue((2, 6), (2.5, 7), None, "moody, sensual=.7, smooth=.7, dreamy=.6, dark=.3", "late night, night drive=.8",
                       "happy, singalong, morning, family, funny"),
    "night": _cue((2.5, 7), (3, 7.5), None, "moody=.7, smooth=.6, sensual=.5, dreamy=.5", "late night, night drive=.8", "morning, family"),
    "morning": _cue((2.5, 6), (5.5, 9), None, "hopeful, happy=.8, calm=.7, uplifting=.8, tender=.5", "morning, coffee shop=.6, brunch=.6",
                    "dark, aggressive, late night, club, heartbroken, party"),
    "sunday morning": _cue((1.5, 4.5), (5.5, 8.5), None, "calm, tender=.8, hopeful=.7, smooth=.6, happy=.5",
                           "morning, coffee shop=.8, brunch=.7, relax=.8", _LOW + ", dark, heartbroken", acoustic=.4),
    "afternoon": _cue((3, 6.5), (5, 8.5), None, "calm=.6, happy=.7, smooth=.5, playful=.4", "relax=.5, summer=.5", "dark, aggressive, late night"),
    "sunset": _cue((3, 6), (5, 8.5), None, "dreamy, smooth=.8, calm=.7, hopeful=.5, nostalgic=.5, romantic=.4", "sunset, beach=.6, relax=.5",
                   "aggressive, dark, workout"),
    "summer": _cue((5, 8.5), (6.5, 9), (5, 9), "happy, playful=.7, uplifting=.6", "summer, beach=.9, pool=.9, party=.4, road trip=.4",
                   _DOWN + ", winter, rainy day, dark, holiday"),
    "winter": _cue((1.5, 5.5), (3, 7), None, "calm=.7, tender=.6, melancholic=.6, dreamy=.6, nostalgic=.5", "winter, coffee shop=.5", "summer, beach, pool"),
    "autumn": _cue((2, 5), (3, 7), None, "nostalgic, calm=.6, melancholic=.7, tender=.7", "autumn, coffee shop=.7, rainy day=.5",
                   "summer, beach, pool, club, hype", acoustic=.4),
    "rainy": _cue((1.5, 4.5), (2.5, 6), None, "melancholic, calm=.8, dreamy=.7, moody=.7, tender=.6, lonely=.4", "rainy day, coffee shop=.5",
                  _LOW + ", summer, beach, pool"),
    # activities
    "workout": _cue((7.5, 9), (4.5, 9), (5, 9), "hype, confident=.7, aggressive=.5, empowering=.6, intense=.6, epic=.5", "workout, running=.7, stadium=.3",
                    "calm, sad, tender, sleep, romantic, heartbroken, melancholic, dreamy, dinner, relax, lonely, longing"),
    "lifting": _cue((7.5, 9), (3, 8), (4, 9), "hype, aggressive=.8, confident=.8, intense=.8, gritty=.5", "workout, stadium=.3",
                    "calm, sad, tender, sleep, romantic, heartbroken, melancholic, dreamy, dinner, relax, longing"),
    "running": _cue((7, 9), (5.5, 9), (6, 9), "uplifting, hype=.8, happy=.6, empowering=.7, confident=.6, epic=.5", "running, workout=.8",
                    "calm, sad, tender, sleep, heartbroken, melancholic, dreamy, dinner, relax, lonely"),
    "yoga": _cue((1, 3.5), (4.5, 8), None, "calm, dreamy=.7, spiritual=.6, tender=.4", "yoga, relax=.8, sleep=.4", _LOW + ", bitter, heartbroken"),
    "party": _cue((6.5, 9), (6, 9), (7, 9), "hype, playful=.8, happy=.8, confident=.7", "party, club=.8, pregame=.7, celebration=.7",
                  "calm, sad, tender, sleep, heartbroken, melancholic, lonely, dreamy, study, longing"),
    "club": _cue((7, 9), (5, 9), (7.5, 9), "hype, sensual=.5, confident=.7", "club, party=.8, pregame=.6",
                 "calm, sad, tender, sleep, heartbroken, melancholic, lonely, study, singalong"),
    "pregame": _cue((7, 9), (6, 9), (6.5, 9), "hype, confident=.9, playful=.6", "pregame, party=.9, club=.6, girls night=.5",
                    "calm, sad, tender, sleep, heartbroken, melancholic, lonely, romantic"),
    "danceable": _cue((6, 9), (5.5, 9), (7.5, 9), "hype=.6, happy=.6, playful=.6, confident=.5", "dance practice, party=.8, club=.8",
                      "calm, sleep, sad, melancholic, study, heartbroken"),
    "driving": _cue((4.5, 8), (4.5, 8.5), None, "uplifting=.5, nostalgic=.5, confident=.4, hopeful=.4, epic=.4", "driving, road trip, night drive=.4, singalong=.4",
                    "sleep, study, heartbroken, church"),
    "road trip": _cue((5, 8), (5.5, 9), None, "uplifting, happy=.7, nostalgic=.7, rebellious=.3", "road trip, driving=.9, singalong=.7, summer=.4",
                      "sleep, study, heartbroken, lonely, dark"),
    "night drive": _cue((3.5, 7), (3, 7), None, "moody, dreamy=.8, smooth=.7, nostalgic=.4, sensual=.4", "night drive, late night=.8, driving=.6",
                        "funny, morning, family, singalong"),
    "commute": _cue((4, 7.5), (5, 8.5), None, "uplifting=.7, confident=.5, hopeful=.5, happy=.5", "commute, driving=.8, morning=.4", "sleep, club, heartbroken"),
    "travel": _cue((3, 6.5), (4.5, 8), None, "dreamy=.7, hopeful=.7, uplifting=.5, nostalgic=.5, calm=.4", "travel, road trip=.6, commute=.4, stargazing=.3",
                   "aggressive, club, bitter"),
    "focus": _cue((2, 5), (4, 7.5), None, "calm, smooth=.7, dreamy=.6", "study, work=.9, coffee shop=.6, relax=.3",
                  "party, aggressive, hype, singalong, funny, heartbroken, club, intense"),
    "study": _cue((1.5, 4.5), (3.5, 7.5), None, "calm, dreamy=.7, smooth=.7, tender=.3", "study, work=.8, coffee shop=.7, relax=.4",
                  "party, aggressive, hype, singalong, funny, club, intense, bitter"),
    "work": _cue((3, 6.5), (5, 8.5), None, "smooth=.7, calm=.6, happy=.5, uplifting=.5", "work, study=.5, coffee shop=.6", "party, aggressive, dark, club, heartbroken"),
    "sleep": _cue((1, 2.8), (3.5, 7.5), None, "calm, dreamy=.9, tender=.8", "sleep, relax=.6, stargazing=.4",
                  _LOW + ", intense, dark, bitter, funny, singalong, epic, driving", acoustic=.3),
    "relax": _cue((1.5, 4.5), (4.5, 8), None, "calm, smooth=.8, tender=.6, dreamy=.6, hopeful=.3", "relax, coffee shop=.5, sunset=.5",
                  _LOW + ", bitter, dark, heartbroken, intense"),
    "dinner": _cue((2, 4.8), (5, 8.5), None, "smooth, romantic=.7, tender=.7, calm=.7, nostalgic=.3", "dinner, date night=.6, coffee shop=.5, relax=.4, cooking=.5",
                   _LOW + ", bitter, dark, heartbroken, gritty, sad", clean=True),
    "cooking": _cue((4, 7), (6, 9), None, "happy, smooth=.8, playful=.7, uplifting=.5", "cooking, dinner=.5, brunch=.6, cleaning=.4", "dark, heartbroken, aggressive, sleep"),
    "cleaning": _cue((6, 8.5), (6.5, 9), (6, 9), "happy, playful=.8, uplifting=.8, empowering=.6, confident=.6", "cleaning, singalong=.7, party=.5",
                     "sleep, sad, dark, melancholic, calm, lonely"),
    "brunch": _cue((3, 6), (6, 9), None, "happy=.8, smooth, playful=.6, calm=.4, uplifting=.5", "brunch, morning=.6, coffee shop=.6, cooking=.5",
                   "dark, aggressive, sleep, heartbroken, sad", clean=True),
    "coffee": _cue((2, 4.5), (4.5, 8), None, "calm, tender=.7, smooth=.7, hopeful=.4", "coffee shop, morning=.6, study=.4, brunch=.4", _LOW, acoustic=.5),
    "cookout": _cue((5, 8), (6.5, 9), (5.5, 9), "happy, playful=.8, smooth=.5, nostalgic=.5", "cookout, summer=.8, party=.6, family=.5, pool=.5, tailgate=.4",
                    _DOWN + ", dark, sleep, aggressive"),
    "pool": _cue((5, 8), (6.5, 9), (6, 9), "happy, playful=.8, sensual=.4, smooth=.4", "pool, summer, beach=.9, party=.5", _DOWN + ", dark, sleep, winter"),
    "beach": _cue((3.5, 7.5), (6, 9), None, "happy, smooth=.7, playful=.6, calm=.4, dreamy=.4", "beach, summer=.9, pool=.7, sunset=.5",
                  _DOWN + ", dark, aggressive, winter"),
    "rooftop": _cue((4, 7), (5, 8.5), (5.5, 9), "smooth, sensual=.6, confident=.5, dreamy=.4", "sunset=.8, late night=.5, party=.5, date night=.4", "sad, sleep, aggressive"),
    "date night": _cue((2.5, 5.5), (5, 8.5), None, "romantic, sensual=.8, smooth=.8, tender=.5", "date night, dinner=.6, late night=.4",
                       "heartbroken, bitter, aggressive, hype, dark, lonely, breakup, sad"),
    "wedding": _cue((4, 8), (6.5, 9), None, "romantic, happy=.9, uplifting=.7, tender=.5", "wedding, first dance=.6, celebration=.6, party=.4, singalong=.4",
                    "heartbroken, bitter, aggressive, dark, sad, breakup, lonely", clean=True),
    "first dance": _cue((1.5, 4.5), (5.5, 9), None, "romantic, tender=.9", "first dance, wedding=.9, date night=.4",
                        "heartbroken, bitter, aggressive, dark, sad, breakup, hype, lonely, longing", clean=True),
    "breakup": _cue((1.5, 6.5), (1, 4.5), None, "heartbroken, sad=.8, longing=.7, bitter=.7, lonely=.6", "breakup", "happy, wedding, party, celebration, first dance, romantic"),
    "moving on": _cue((4.5, 8.5), (4.5, 8.5), None, "empowering, confident=.8, bitter=.5, hopeful=.7, uplifting=.6", "breakup=.8, girls night=.4",
                      "romantic, longing, wedding"),
    "singalong": _cue((5, 8.5), (5, 9), None, "uplifting=.6, nostalgic=.6, happy=.6, epic=.5", "singalong, party=.4, stadium=.4, road trip=.4", "sleep, study"),
    "campfire": _cue((2, 5), (4.5, 8), None, "nostalgic, tender=.8, calm=.7, hopeful=.5", "campfire, singalong=.5, stargazing=.4", _LOW, acoustic=.9),
    "gaming": _cue((6.5, 9), (3, 8), None, "hype, intense=.8, epic=.7, aggressive=.5, dark=.3", "gaming, workout=.4", "tender, sad, sleep, romantic, wedding"),
    "stadium": _cue((7, 9), (5.5, 9), None, "epic, hype=.9, confident=.7, uplifting=.5", "stadium, celebration=.7, workout=.4, singalong=.5",
                    "sad, tender, sleep, calm, heartbroken, melancholic"),
    "celebration": _cue((6, 9), (7, 9), (5, 9), "happy, uplifting=.9, epic=.6, confident=.6, playful=.6", "celebration, party=.8, stadium=.5, singalong=.4",
                        _DOWN + ", dark, sleep, calm"),
    "girls night": _cue((6, 9), (6, 9), (6.5, 9), "playful, confident=.9, empowering=.8, hype=.6, happy=.6", "girls night, pregame=.7, party=.7, singalong=.6",
                        "sad, sleep, dark, melancholic, lonely"),
    "family": _cue((3, 7), (6, 9), None, "happy, nostalgic=.6, tender=.6, uplifting=.6", "family, cookout=.5, singalong=.5, dinner=.4",
                   "sensual, aggressive, dark, club, bitter", clean=True),
    "church": _cue((2, 7), (5, 9), None, "spiritual, hopeful=.8, uplifting=.7", "church", "sensual, aggressive, dark, party", clean=True),
    "holiday": _cue((2, 8), (5, 9), None, "happy=.7, nostalgic=.7, tender=.4", "holiday, winter=.4, family=.5", "summer, beach, dark", clean=True),
    "line dance": _cue((5.5, 8.5), (6, 9), (6.5, 9), "playful, happy=.8, confident=.4", "line dance, party=.7, tailgate=.5, wedding=.3", _DOWN + ", sleep, calm"),
    "tailgate": _cue((6, 8.5), (6, 9), (5, 9), "playful, happy=.8, hype=.7, rebellious=.5, confident=.5", "tailgate, party=.8, cookout=.7, stadium=.6, summer=.4",
                     _DOWN + ", sleep, calm, tender"),
    "stargazing": _cue((1, 4), (3.5, 7.5), None, "dreamy, calm=.8, tender=.5, romantic=.4, longing=.3", "stargazing, late night=.6, sleep=.4", _LOW + ", gritty, funny"),
    "bath": _cue((1.5, 4), (4.5, 8), None, "calm, sensual=.6, smooth=.8, dreamy=.6, tender=.5", "relax, late night=.4, date night=.3", _LOW + ", intense, dark"),
    "shower": _cue((5.5, 8), (6.5, 9), (5, 9), "happy, confident=.8, playful=.8, empowering=.6", "singalong, morning=.5, cleaning=.5", "sad, sleep, dark, melancholic"),
}
# Cues that describe how music feels. The rest are times, places and activities.
DESCRIPTIVE = frozenset(list(CUES)[:list(CUES).index("late night")])


def _topics(text: str) -> dict[str, dict[str, float]]:
    out = {}
    for line in text.strip().splitlines():
        cue, _, rest = line.partition(": ")
        if cue not in CUES:
            raise ValueError(f"Unknown cue: {cue}")
        out[cue] = {name: float(w or 1) for name, _, w in (p.strip().partition("=") for p in rest.split(","))}
    return out


# What songs for a cue tend to be about, as topics from resources/topics.tsv. Most cues only describe a sound.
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
_HAPPY_OFF = "grief, breakup=.8, mental health=.8, loneliness=.6, toxic love=.7, drugs=.5"
_LOVE_OFF = "breakup, cheating, revenge, grief, moving on, loneliness=.8, toxic love, unrequited love=.7, street life, anger"
_CLEAN_OFF = "sex, drugs, weed, street life, cheating, drinking=.8, toxic love=.7, horror=.6, partying=.4"
_QUIET_OFF = "street life, anger, horror=.8, sex=.5, partying=.6, rapping=.7"
# Subjects that spoil a cue even when the song sounds right.
CUE_OFF_TOPICS = _topics(f"""
love: {_LOVE_OFF}
romantic: {_LOVE_OFF}
wedding: {_LOVE_OFF}, sex=.5
first dance: {_LOVE_OFF}, sex=.6
date night: {_LOVE_OFF}
sensual: breakup=.8, grief, cheating=.6, anger
happy: {_HAPPY_OFF}
uplifting: {_HAPPY_OFF}
hopeful: anger=.6, cheating, revenge, street life=.7, sex=.5
morning: {_HAPPY_OFF}, street life=.8, partying=.5
sunday morning: {_HAPPY_OFF}, street life, partying=.6, sex=.4
summer: {_HAPPY_OFF}
beach: {_HAPPY_OFF}, street life=.6
pool: {_HAPPY_OFF}
cookout: {_HAPPY_OFF}, street life=.6
party: grief, mental health=.8, loneliness=.6, breakup=.4
pregame: grief, mental health=.8, loneliness=.6, breakup=.5
club: grief, mental health=.8, loneliness=.5
danceable: grief=.8, mental health=.6
celebration: {_HAPPY_OFF}
line dance: grief, breakup=.6
tailgate: grief, breakup=.7, mental health
road trip: grief, mental health=.7, breakup=.5
family: {_CLEAN_OFF}, grief=.7
church: {_CLEAN_OFF}, breakup=.7
dinner: {_CLEAN_OFF}, breakup=.6, grief=.8
brunch: grief, breakup=.6, street life, anger
cooking: grief, street life=.7, mental health=.6
cleaning: grief, mental health=.7
sleep: {_QUIET_OFF}, cheating=.6
calm: {_QUIET_OFF}
relax: {_QUIET_OFF}, breakup=.4
chill: anger, grief=.5
cozy: {_QUIET_OFF}, breakup=.5
yoga: {_QUIET_OFF}, breakup=.7, cheating
study: {_QUIET_OFF}
focus: {_QUIET_OFF}
coffee: {_QUIET_OFF}, breakup=.4
work: street life=.7, anger=.7, grief=.7, sex=.4
workout: grief, breakup=.6, loneliness=.8, sex=.3
running: grief, breakup=.6, loneliness=.8
lifting: grief, breakup=.7, love=.4, loneliness=.8
stadium: grief, breakup=.7, loneliness, sex=.4
empowering: grief, unrequited love, toxic love=.6, breakup=.5
confident: grief, unrequited love, breakup=.6, loneliness
moving on: unrequited love, love=.4
girls night: grief, loneliness, mental health=.7
bath: anger, street life, grief=.6
shower: grief, mental health
""")
# Labels used by earlier versions of the parser and in saved playlists.
CUE_ALIASES = {
    "vibey": "chill", "date": "date night", "melancholic": "melancholy", "heartbroken": "heartbreak", "gym": "workout",
    "reading": "coffee", "dance": "danceable", "victory": "celebration", "road": "road trip", "bbq": "cookout",
}


def cue_label(tag: str) -> str | None:
    tag = " ".join(tag.lower().split())
    tag = CUE_ALIASES.get(tag, tag)
    return tag if tag in CUES else None
