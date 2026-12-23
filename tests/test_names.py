"""Which words of a request name an artist or a song, however they're typed."""

from functools import lru_cache

import pytest

from remi_music.atlas import Atlas
from remi_music.match import Matcher

from .sample import artist, song


@lru_cache(maxsize=1)
def matcher():
    rows = []
    for key, (name, fans, options, titles) in enumerate([
        ("Queen", 12_900_000, {"common": "w"}, [("Bohemian Rhapsody", 1975), ("Dreamers Ball", 1978)]),
        ("The Weeknd", 14_900_000, {"aka": "Weeknd|~The Weekend"}, [("Blinding Lights", 2020)]),
        ("Taylor Swift", 12_800_000, {"aka": "Taylor|~Swift"}, [("Lover", 2019)]),
        ("The Rolling Stones", 7_100_000, {"aka": "~Stones"}, [("Angie", 1973)]),
        ("Arctic Monkeys", 5_000_000, {}, [("505", 2007)]),
        ("Coldplay", 18_500_000, {}, [("Yellow", 2000), ("Clocks", 2002), ("Paradise", 2011),
                                      ("Hymn for the Weekend", 2015), ("Higher Power", 2021)]),
        ("Kanye West", 4_500_000, {"aka": "Kanye"}, [("Stronger", 2007),
        ("Through The Wire (Live)", 2004, ("marks", "V3")),
                                                      ("Through The Wire", 2004)]),
        ("Ramones", 900_000, {}, [("Blitzkrieg Bop", 1976)]),
        ("Eagles", 1_400_000, {"common": "w"}, [("Hotel California", 1976), ("Good Times", 1974)]),
        ("The Beatles", 8_000_000, {"aka": "Beatles"}, [("Something", 1969)]),
        ("Billie Eilish", 9_000_000, {"aka": "Billie"}, [("bad guy", 2019)]),
        ("Michael Jackson", 9_500_000, {}, [("Billie Jean", 1982)]),
        ("Prince", 1_390_000, {"common": "w"}, [("Kiss", 1986), ("Kiss (Live)", 1987)]),
        ("Train", 1_020_000, {"common": "w"}, [("Hey, Soul Sister", 2009)]),
        ("Ella Fitzgerald", 1_260_000, {"aka": "Ella"}, [("Summertime", 1958)]),
        ("Three Doors Down", 900_000, {}, [("Kryptonite", 2000)]),
        ("The Drums", 80_000, {"common": "wt"}, [("Money", 2011)]),
        ("The 1975", 610_000, {"common": "t"}, [("Chocolate", 2013)]),
        ("Ben E. King", 142_000, {}, [("Stand By Me", 1961, ("pop", 90))]),
        ("Oasis", 5_000_000, {}, [("Stand by Me", 1997, ("pop", 77)), ("Wonderwall", 1995)]),
        ("Dolly Parton", 460_000, {}, [("Jolene", 1973), ("I Will Always Love You", 1974, ("pop", 60))]),
        ("Whitney Houston", 3_900_000, {}, [("I Will Always Love You", 1992, ("pop", 90), ("marks", "V3"))]),
        ("Cigarettes After Sex", 3_000_000, {}, [("Falling in Love", 2019)]),
        ("HIM", 210_000, {"common": "w"}, [("Join Me", 1999)]),
        ("Six", 7_000, {"common": "w"}, [("Promise You", 2002)]),
        ("Bruce Springsteen", 3_000_000, {}, [("Born in the U.S.A.", 1984), ("Dancing In the Dark", 1984)]),
        ("The Cure", 2_000_000, {"common": "wt"}, [("Lovesong", 1989)]),
        ("College", 18_000, {"common": "sw"}, [("Teenage Color", 2009)]),
        ("Ghost", 620_000, {"common": "sw"}, [("Square Hammer", 2016), ("No Doubt", 2017)]),
        ("No Doubt", 860_000, {}, [("Spiderwebs", 1995)]),
        ("Boyce Avenue", 1_500_000, {}, [("Fix You (Cover)", 2011), ("Someone (Cover)", 2012),
                                           ("Tonight", 2010)]),
        ("Drake", 24_000_000, {}, [("One Dance", 2016)]),
        ("Green Day", 5_200_000, {"common": "w"}, [("Basket Case", 1994)]),
        ("Lana Del Rey", 6_000_000, {"aka": "Lana"}, [("Video Games", 2012)]),
        ("Bob Dylan", 1_100_000, {}, [("Hurricane", 1976)]),
        ("Bryan Adams", 1_700_000, {}, [("Heaven", 1984)]),
        ("Ryan Adams", 61_000, {}, [("Wonderwall", 2003)]),
        ("Bob Marley", 6_000_000, {}, [("Jamming", 1977)]),
        ("Britney Spears", 7_000_000, {}, [("Toxic", 2003)]),
        ("The Stone Roses", 260_000, {}, [("Waterfall", 1989)]),
        ("The Cranberries", 3_000_000, {}, [("Zombie", 1994)]),
        ("Fleetwood Mac", 3_000_000, {}, [("Dreams", 1977)]),
        ("Phoebe Bridgers", 210_000, {}, [("Kyoto", 2020)]),
        ("Morgan Wallen", 700_000, {}, [("Last Night", 2023)]),
    ], 1):
        rows.append(artist(key, name, fans, **options))
        rows += [song(100 * key + n, title, year, **{"pop": 90, **dict(more)})
                 for n, (title, year, *more) in enumerate(titles)]
    return Matcher(Atlas(rows))


def played(prompt):
    intent = matcher().read(prompt)
    return intent.seed_artists


def test_a_nickname_belongs_to_whoever_is_far_better_known():
    def named(fans):
        rows = [artist(1, "Slim", fans=fans), song(1, "One"),
                artist(2, "Eminem", fans=9_000_000, aka="Slim"), song(2, "Two")]
        return Matcher(Atlas(rows)).read("songs by Slim").seed_artists
    assert named(20_000) == ["Eminem"] and named(5_000_000) == ["Slim"]


@pytest.mark.parametrize(("prompt", "name"), [
    ("arctic monkey songs", "Arctic Monkeys"), ("artic monkeys", "Arctic Monkeys"), ("cold play", "Coldplay"),
    ("colplay for a drive", "Coldplay"), ("Tayler Swift songs", "Taylor Swift"),
    ("3 doors down", "Three Doors Down"), ("the rolling stone songs", "The Rolling Stones"),
    ("greenday", "Green Day"), ("fleet wood mac", "Fleetwood Mac"), ("drkae vibes", "Drake"),
    ("lana del ray", "Lana Del Rey"), ("bob dillan", "Bob Dylan"), ("brittany spears", "Britney Spears"),
    ("the cranberrys", "The Cranberries"), ("pheobe bridgers", "Phoebe Bridgers"),
    ("morgan wallan", "Morgan Wallen"), ("songs by brian adams", "Bryan Adams"),
    ("songs by ryan adams", "Ryan Adams"),
])
def test_names_are_known_by_other_spellings(prompt, name):
    assert played(prompt) == [name]


@pytest.mark.parametrize("prompt", [
    "gas station roses", "block party", "green days", "cold plays", "darker songs", "lana lubany",
])
def test_other_words_are_no_misspelled_names(prompt):
    assert played(prompt) == []


@pytest.mark.parametrize(("prompt", "name"), [
    ("queen", "Queen"), ("queen for the gym", "Queen"), ("i love queen", "Queen"), ("play prince", "Prince"),
    ("sad prince songs", "Prince"), ("coldplay and queen", "Queen"), ("play train", "Train"),
    ("the band train", "Train"), ("some stones", "The Rolling Stones"),
    ("songs by the ramones", "Ramones"), ("the ramones for a run", "Ramones"),
    ("harmonies like the eagles", "Eagles"),
    ("the weekend type beats", "The Weeknd"), ("songs from queen please", "Queen"),
])
def test_everyday_words_are_names_where_a_request_puts_names(prompt, name):
    assert name in played(prompt)


@pytest.mark.parametrize("prompt", [
    "drag queen party", "feel like a queen", "songs for the weekend", "train songs", "songs for a train ride",
    "swift workout", "six songs for a run", "my prince charming", "skipping stones by the lake",
    "no drums, please", "songs from the train ride",
    "build up by the end", "the eagles flying over the lake",
])
def test_everyday_words_stay_words(prompt):
    intent = matcher().read(prompt)
    assert not intent.seed_artists and not intent.exclude_artists


@pytest.mark.parametrize(("prompt", "names"), [
    ("lullabies for my daughter ella", []), ("for taylor's birthday", []), ("songs for my friend taylor", []),
    ("my taylor playlist", ["Taylor Swift"]), ("ella for dinner", ["Ella Fitzgerald"]),
])
def test_people_the_listener_knows_are_not_artists(prompt, names):
    assert played(prompt) == names


@pytest.mark.parametrize(("prompt", "like"), [
    ("coldplay-inspired songs", True), ("kanye type beats", True), ("coldplay style ballads", True),
    ("if coldplay and queen had a baby", True), ("coldplay for a run", False), ("coldplay vibes", False),
    ("songs with a prince feel", True), ("coldplayesque pop", True), ("coldplay and ella vibes", True),
    ("coldplay and billie eilish type darkness", True), ("coldplay meets queen", True),
    ("coldplay and queen", False), ("songs that go well with coldplay", True),
    ("what to play after coldplay", True),
])
def test_what_sounds_like_an_artist_is_not_by_them(prompt, like):
    intent = matcher().read(prompt)
    assert intent.seed_artists and intent.facets.like == (intent.seed_artists if like else [])


@pytest.mark.parametrize(("prompt", "titles"), [
    ("bohemian rhapsody", ["Bohemian Rhapsody"]), ("blinding lights vibes", ["Blinding Lights"]),
    ("songs like yellow by coldplay", ["Yellow"]), ("yellow", ["Yellow"]), ("paradise", []),
    ("a bass line like billie jean", ["Billie Jean"]),
    ("something to mix out of hotel california", ["Hotel California"]),
    ("songs like good times", ["Good Times"]), ("good times", []),
    ("songs like Through The Wire", ["Through The Wire"]),
    ("through the wire by kanye west", ["Through The Wire"]),
])
def test_a_famous_title_alone_is_the_song(prompt, titles):
    assert [t.name for t in matcher().read(prompt).reference_tracks] == titles


@pytest.mark.parametrize(("prompt", "singer"), [
    ("songs like stand by me", "Ben E. King"), ("stand by me for a first dance", "Ben E. King"),
    ("billie jean but slower", "Michael Jackson"), ("bohemian rhapsody and similar songs", "Queen"),
    ("good times for a party", None),
    ("songs that feel like bohemian rhapsody", "Queen"),
    ("songs that feel like falling in love", None),
    ("stand by me by oasis", "Oasis"), ("songs like jolene", "Dolly Parton"),
    ("songs like i will always love you", "Whitney Houston"),
    ("songs like kiss", "Prince"), ("music like kiss", None),
])
def test_a_title_is_its_best_known_recording(prompt, singer):
    assert [t.artist for t in matcher().read(prompt).reference_tracks] == ([singer] if singer else [])


@pytest.mark.parametrize(("prompt", "names"), [
    ("songs from 1975", []), ("songs by him", []), ("songs by HIM", ["HIM"]),
    ("songs by the 1975", ["The 1975"]), ("the 1975", ["The 1975"]),
])
def test_a_year_or_a_pronoun_is_not_the_band(prompt, names):
    assert played(prompt) == names


def test_the_same_artist_can_be_wanted_and_refused():
    intent = matcher().read("old kanye not new kanye")
    assert intent.seed_artists == ["Kanye West"] and not intent.exclude_artists


@pytest.mark.parametrize(("prompt", "names", "titles"), [
    ("coldplay but not yellow", ["Coldplay"], ["Yellow"]),
    ("coldplay without clocks or yellow", ["Coldplay"], ["Clocks", "Yellow"]),
    ("rock ballads, no bohemian rhapsody", [], ["Bohemian Rhapsody"]),
    ('skip "Blinding Lights"', [], ["Blinding Lights"]),
    ("no yellow", [], ["Yellow"]), ("no money worries", [], []), ("no party songs", [], []),
    ("no yellow, coldplay", ["Coldplay"], ["Yellow"]),
    ("stop playing blinding lights", [], ["Blinding Lights"]),
    ("bruce springsteen no born in the usa", ["Bruce Springsteen"], ["Born in the U.S.A."]),
    ("no dancing in the dark", [], ["Dancing In the Dark"]),
    ("coldplay → no clocks", ["Coldplay"], ["Clocks"]),
])
def test_one_song_can_be_left_out(prompt, names, titles):
    intent = matcher().read(prompt)
    left_out = [title for title, _ in intent.facets.avoid_songs]
    assert (intent.seed_artists, left_out, intent.exclude_artists) == (names, titles, [])


@pytest.mark.parametrize(("prompt", "names"), [
    ("coldplay covers", ["Coldplay"]), ("piano covers of coldplay", ["Coldplay"]),
    ("jazz versions of queen songs", ["Queen"]), ("covers of coldplay and queen", ["Coldplay", "Queen"]),
    ("coldplay songs by other artists", ["Coldplay"]),
    ("live versions of coldplay songs", []), ("clean versions of kanye songs", []),
    ("coldplay covers of other songs", []), ("prince covers", ["Prince"]),
    ("queen covers for the gym", ["Queen"]),
    ("songs by coldplay sung by others", ["Coldplay"]),
    ("boyce avenue covers", []),
])
def test_covers_of_an_artist_are_not_by_them(prompt, names):
    intent = matcher().read(prompt)
    assert intent.facets.covers == names and bool(intent.seed_artists) == (not names)


@pytest.mark.parametrize(("prompt", "years"), [
    ("early coldplay", (2000, 2006)), ("old coldplay songs", (2000, 2006)), ("coldplay", None),
    ("early 2010s coldplay", (2010, 2014)), ("coldplay but only the early stuff", (2000, 2006)),
    ("older songs by coldplay for a rainy day", (2000, 2006)), ("coldplay → early stuff only", (2000, 2006)),
    ("new and old coldplay", None), ("early and late coldplay", None), ("the late prince", None),
    ("my first coldplay concert is tomorrow", None), ("my old coldplay records", None),
    ("new coldplay fan", None),
    ("old coldplay and queen", (2000, 2006)),
    ("old queen", None),
])
def test_old_and_new_are_measured_by_the_artists_own_years(prompt, years):
    assert matcher().read(prompt).facets.era == years


def test_late_years_run_until_now_and_can_be_refused():
    assert matcher().read("newer coldplay").facets.era[0] == 2013
    intent = matcher().read("coldplay but no new coldplay")
    assert intent.seed_artists == ["Coldplay"] and not intent.exclude_artists
    assert intent.facets.avoid_eras[0][0] == 2013


@pytest.mark.parametrize(("prompt", "name"), [
    ("queen workout", "Queen"), ("queen road trip", "Queen"), ("80s queen", "Queen"), ("queen live", "Queen"),
    ("put on queen", "Queen"), ("lots of queen", "Queen"), ("my dad loves queen", "Queen"),
    ("best queen songs", "Queen"),
    ("funky prince songs", "Prince"), ("early 80s prince", "Prince"),
    ("prince coldplay taylor swift", "Prince"),
    ("the cure for a night drive", "The Cure"),
    ("snow queen songs", ""), ("drag queen workout", ""), ("disney prince songs", ""),
    ("little prince songs", ""),
    ("swift running songs", ""), ("the cure for boredom", ""), ("college", ""), ("ghost", ""),
    ("play ghost", "Ghost"),
    ("No Doubt", "No Doubt"), ("my son loves drums", ""),
])
def test_an_everyday_name_needs_its_place_in_the_request(prompt, name):
    assert (played(prompt) or [""])[0] == name


@pytest.mark.parametrize(("prompt", "names"), [
    ("i hate queen", ["Queen"]), ("sick of queen", ["Queen"]), ("anything but queen", ["Queen"]),
    ("enough queen", ["Queen"]), ("no prince at all", ["Prince"]),
    ("no queen no prince", ["Queen", "Prince"]),
    ("no drag queens", []),
])
def test_everyday_names_can_be_refused(prompt, names):
    intent = matcher().read(prompt)
    assert intent.exclude_artists == names and not intent.seed_artists


@pytest.mark.parametrize(("prompt", "like"), [
    ("ballads not as sad as coldplay", ["Coldplay"]), ("who's the new taylor swift", ["Taylor Swift"]),
    ("the new taylor swift", []),
])
def test_an_artist_can_be_the_measure(prompt, like):
    assert matcher().read(prompt).facets.like == like


@pytest.mark.parametrize(("prompt", "names"), [
    ("90s House Classics", []), ("80s Synth Pop with Female Vocals", []), ("New Jack Swing Party", []),
    ("80s Synth Pop by Garage Heroes", ["Garage Heroes"]),
])
def test_capitals_everywhere_name_nobody(prompt, names):
    asked = []
    matcher().read(prompt, lambda name, doubtful: asked.append(name))
    assert asked == names


@pytest.mark.parametrize(("prompt", "names"), [
    ("My niece's birthday party", []), ("birthday party by The Birthday Party", ["The Birthday Party"]),
    ("play Red Velvet", ["Red Velvet"]), ("baking a red velvet cake", []),
    ("I know every song by heart", []), ("ballads by Heart", ["Heart"]),
    ("we went to Spain by train, pop", []),
    ("songs by Train", ["Train"]), ("Yes: indie folk", []), ("songs by Yes", ["Yes"]),
])
def test_everyday_words_that_are_also_a_band(prompt, names):
    assert everyday_matcher().read(prompt).seed_artists == names


@pytest.mark.parametrize(("prompt", "names"), [
    ("We have a puppy, his name is Ozzy, something calm", []), ("play Ozzy", ["Ozzy Osbourne"]),
    ("my greyhound named Billie", []), ("Hi, I'm Billie, jazz please", []),
    ("songs by Billie", ["Billie Eilish"]),
    ("Me and Billie are driving to Montana", []), ("me and my sister like Billie", ["Billie Eilish"]),
    ("my son is 6 and likes pop", []), ("a singer named Billie", ["Billie Eilish"]),
])
def test_people_and_pets_are_not_artists(prompt, names):
    assert everyday_matcher().read(prompt).seed_artists == names


@lru_cache(maxsize=1)
def everyday_matcher():
    rows = []
    for key, (name, fans, options) in enumerate([
        ("The Birthday Party", 900, {}), ("Red Velvet", 900_000, {}), ("Heart", 1_100_000, {"common": "w"}),
        ("Train", 1_020_000, {"common": "w"}), ("Yes", 600_000, {"common": "w"}),
        ("Six", 7_000, {"common": "w"}),
        ("TEN", 20_000, {"common": "w"}), ("Thunder", 60_000, {"common": "w"}),
        ("Youth Group", 60_000, {}), ("Rock", 90_000, {"common": "w"}), ("Hello", 90_000, {"common": "w"}),
        ("Ozzy Osbourne", 3_000_000, {"aka": "Ozzy"}), ("Billie Eilish", 9_000_000, {"aka": "Billie"}),
    ], 1):
        rows += [artist(key, name, fans, **options), song(100 * key, f"Song {key}")]
    return Matcher(Atlas(rows))


@pytest.mark.parametrize(("prompt", "names"), [
    ("Rock for dinner", []), ("Rock for the garage where I work", []),
    ("Hello, I'm the DJ, play something", []),
    ("Heart for dinner", ["Heart"]), ("a mix for my church youth group", []),
    ("play Youth Group", ["Youth Group"]),
    ("give me 10 songs for a run", []), ("the same 10 songs all year", []),
    ("my cat is scared by thunder", []), ("songs by Thunder", ["Thunder"]),
])
def test_greetings_numbers_and_other_everyday_words_are_no_artists(prompt, names):
    assert everyday_matcher().read(prompt).seed_artists == names


@pytest.mark.parametrize(("prompt", "name", "title"), [
    ("queen bohemian rhapsody", "Queen", "Bohemian Rhapsody"),
    ("eagles hotel california", "Eagles", "Hotel California"),
    ("hotel california eagles", "Eagles", "Hotel California"), ("Coldplay - Yellow", "Coldplay", "Yellow"),
    ("songs like coldplay higher power", "Coldplay", "Higher Power"),
])
def test_an_artist_beside_one_of_their_songs(prompt, name, title):
    i = matcher().read(prompt)
    assert i.seed_artists == [name] and [t.name for t in i.reference_tracks] == [title]


@pytest.mark.parametrize("prompt", ["coldplay live", "taylor swift lover songs", "queen for a kiss"])
def test_an_artist_beside_an_everyday_word(prompt):
    assert not matcher().read(prompt).reference_tracks


@pytest.mark.parametrize(("prompt", "names"), [
    ("he's into queen", ["Queen"]), ("I'm into Queen", ["Queen"]), ("big fan of queen", ["Queen"]),
    ("queen radio", ["Queen"]),
    ("getting into the zone", []), ("i'm into train rides", []), ("radio for a train ride", []),
])
def test_everyday_names_after_words_of_liking(prompt, names):
    assert played(prompt) == names


def test_a_dislike_with_a_word_after_the_name():
    assert matcher().read("i don't like the eagles man").exclude_artists == ["Eagles"]


def test_a_song_can_be_the_measure_without_its_artist():
    for prompt in ("songs like bohemian rhapsody but not queen", "songs like bohemian rhapsody → no queen"):
        i = matcher().read(prompt)
        assert [t.name for t in i.reference_tracks] == ["Bohemian Rhapsody"]
        assert i.exclude_artists == ["Queen"]


@lru_cache(maxsize=1)
def recordings():
    rows = []
    for key, (name, fans, options, titles) in enumerate([
        ("Elton John", 3_000_000, {}, [("Rocket Man (I Think It's Going To Be A Long Time)", {"pop": 86})]),
        ("Taron Egerton", 16_000, {}, [("Rocket Man", {"pop": 49, "marks": "V3"})]),
        ("Mariah Carey", 3_400_000, {}, [("Shake It Off", {"pop": 61})]),
        ("Taylor Swift", 12_800_000, {}, [("Shake It Off (Taylor's Version)", {"pop": 70, "marks": "V3"})]),
        ("Lionel Richie", 1_300_000, {}, [("Hello", {"pop": 77})]),
        ("Adele", 15_500_000, {}, [("Hello", {"pop": 70})]),
        ("Hello", 3_000, {"common": "sw"}, []), ("LoveJoy", 700_000, {}, []),
        ("ABBA", 6_500_000, {}, [("Dancing Queen", {"pop": 91}), ("Summer Night City", {"pop": 60})]),
        ("Eagles", 3_900_000, {}, [("Hotel California", {"pop": 98}), ("Take on Me", {"pop": 90})]),
        ("Kylie", 3_000_000, {}, [("Something New", {"pop": 95}), ("Summer Nights", {"pop": 90}),
                                  ("The Beach", {"pop": 90}), ("Lonely Day", {"pop": 79}),
                                  ("I Feel Like Dancing", {"pop": 55}),
                                  ("Get the Party Started", {"pop": 60}), ("Losing Sleep", {"pop": 90}),
                                  ("Under Pressure", {"pop": 70, "marks": "N3"}), ("Snow", {"pop": 90}),
                                  ("Getting Older", {"pop": 60}), ("I'm Not Okay", {"pop": 80})]),
        ("Journey", 700_000, {"common": "w"}, []), ("The Features", 3_400, {"common": "w"}, []),
        ("Please", 300, {"common": "w"}, []), ("Paris", 900, {"common": "w"}, []),
        ("Joy Division", 800_000, {}, []),
        ("FINNEAS", 250_000, {}, [("The 90s", {"pop": 60})]),
        ("New Star", 9_000_000, {}, [("Landslide", {"pop": 80})]),
        ("Old Band", 2_000_000, {}, [("Landslide", {"pop": 75, "marks": "T3"})]),
    ], 1):
        rows.append(artist(key, name, fans, **options))
        rows += [song(100 * key + n, title, **more) for n, (title, more) in enumerate(titles)]
    return Matcher(Atlas(rows))


@pytest.mark.parametrize(("prompt", "singer"), [
    ("songs like Rocket Man", "Elton John"), ("songs like Shake It Off", "Taylor Swift"),
    ("adele songs like hello", "Adele"), ("songs like Hello", "Lionel Richie"),
    ("songs like Landslide", "Old Band"), ("songs like Landslide by New Star", "New Star"),
])
def test_the_recording_a_title_means(prompt, singer):
    assert [t.artist for t in recordings().read(prompt).reference_tracks] == [singer]


def test_a_decade_is_no_title():
    i = recordings().read("songs that sound like the 90s")
    assert not i.reference_tracks and i.facets.era == (1990, 1999)


def test_a_name_in_full_comes_before_one_put_together():
    assert recordings().read("I love Joy Division").seed_artists == ["Joy Division"]
    assert recordings().read("songs by love joy").seed_artists == ["LoveJoy"]


@pytest.mark.parametrize(("prompt", "title"), [
    ("dancing queen", "Dancing Queen"), ("Hotel California!", "Hotel California"),
    ("take on me", "Take on Me"),
    ("get the party started", "Get the Party Started"),
    ("something new", None), ("summer nights", None), ("the beach", None), ("lonely day", None),
    ("i feel like dancing", None), ("under pressure", "Under Pressure"),
    ("songs like under pressure", "Under Pressure"),
    ("snow", None), ("songs like snow", None), ("im not okay", None),
    ("songs like something new", "Something New"),
    ("getting older", None), ("songs like the beach", "The Beach"), ("music for the beach", None),
])
def test_a_well_known_title_can_be_all_a_request_says(prompt, title):
    assert [t.name for t in recordings().read(prompt).reference_tracks] == ([title] if title else [])


@pytest.mark.parametrize(("prompt", "wanted"), [
    ("no features, abba", ["ABBA"]), ("no features please, abba", ["ABBA"]),
    ("songs by the features", ["The Features"]),
    ("journey but not the new singer", ["Journey"]), ("paris but not touristy", []),
])
def test_a_word_about_songs_is_no_band(prompt, wanted):
    i = recordings().read(prompt)
    assert (i.seed_artists, i.exclude_artists) == (wanted, [])


@lru_cache(maxsize=1)
def namesakes():
    """Artists and songs that are called like a sound."""
    rows = []
    for key, (name, fans, options, titles) in enumerate([
        ("Rock", 30_000, {"common": "w"}, ["Stein"]), ("B.A.P", 400_000, {"aka": "BAP"}, ["One Shot"]),
        ("Psy", 1_500_000, {}, ["Gentleman"]), ("Poppy", 500_000, {"common": "w"}, ["Scary Mask"]),
        ("Led Zeppelin", 5_000_000, {}, ["Rock and Roll"]), ("Hans Zimmer", 2_000_000, {}, ["Time"]),
        ("Walker Hayes", 300_000, {}, ["90's Country"]), ("Nu", 9_000, {}, ["Man O To"]),
    ], 1):
        rows.append(artist(key, name, fans, **options))
        rows += [song(100 * key + n, title, pop=80) for n, title in enumerate(titles)]
    return Matcher(Atlas(rows))


@pytest.mark.parametrize(("prompt", "names", "titles"), [
    ("country that sounds like rock", [], []), ("songs like nu-metal", [], []), ("90s boom-bap", [], []),
    ("sounds like psy-trance", [], []), ("new country that sounds like 90s country", [], []),
    ("songs like rock and roll", [], []),
    ("songs like Rock and Roll", ["Led Zeppelin"], ["Rock and Roll"]),
    ("songs like rock and roll by led zeppelin", ["Led Zeppelin"], ["Rock and Roll"]),
    ("k-pop like bap", ["B.A.P"], []), ("songs like psy", ["Psy"], []), ("songs like poppy", ["Poppy"], []),
    ("something like hans zimmer style", ["Hans Zimmer"], []),
])
def test_a_sound_is_not_an_artist_or_a_song_of_that_name(prompt, names, titles):
    intent = namesakes().read(prompt)
    assert (intent.seed_artists, [t.name for t in intent.reference_tracks]) == (names, titles)
