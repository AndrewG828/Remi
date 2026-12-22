"""How requests are read: what they ask for, what they leave out, and which artists and songs they name."""

import pytest

from remi_music import vocab
from remi_music.facets import explained
from remi_music.models import Facets
from remi_music.names import guesses

from .sample import sample_matcher


def read(prompt, find_artist=None):
    return sample_matcher().read(prompt, find_artist)


def kinds(genres):
    """Genres and the broader ones they belong to, because a name may stand for several narrower styles."""
    return {*genres, *(broad for g in genres for broad in vocab.ancestors(g))}


@pytest.mark.parametrize(("prompt", "genres", "cues", "energy"), [
    ("metal for the gym", {"metal"}, {"workout"}, "high"),
    ("house party with house music", {"house"}, {"party"}, "high"),
    ("salsa dancing", {"salsa"}, {"danceable"}, "high"),
    ("sad indie folk for a rainy night", {"indie folk"}, {"sad", "rainy"}, "low"),
    ("jazz, soul and funk for a dinner party", {"jazz", "soul", "funk"}, {"dinner"}, "low"),
    ("instrumental jazz for studying", {"jazz"}, {"study"}, "low"),
    ("music to fall asleep to", set(), {"sleep"}, "low"),
    ("something slower", set(), set(), "low"),
    ("something faster", set(), set(), "high"),
])
def test_sounds_settings_and_energy(prompt, genres, cues, energy):
    intent = read(prompt)
    facets = intent.facets
    assert genres <= kinds(facets.genres) and cues <= set(facets.cues)
    assert bool(facets.asks) == bool(genres)
    assert ("low" if sum(facets.energy) / 2 < 5 else "high") == energy  # which half of the 1-9 scale
    assert intent.energy in (energy, None)


@pytest.mark.parametrize(("prompt", "sounds"), [
    ("hip hop, jazz and soul", 3), ("hip hop/r&b", 2), ("70s disco and modern house", 2), ("pop rock", 1),
    ("downtempo electronic", 1), ("metal with piano", 1), ("piano music", 1), ("a house party", 0),
    ("songs for cleaning the house", 0), ("music for rock climbing", 0), ("our garage sale", 0),
    ("soap opera night", 0), ("metal detecting on the beach", 0), ("stuck in a funk", 0), ("winter blues", 0),
    ("a trip across the country", 0), ("fire drill", 0), ("pop quiz", 0),
])
def test_sounds_count_once_and_look_alikes_never(prompt, sounds):
    intent = read(prompt)
    assert len(intent.genres) == len(intent.facets.asks) == sounds


@pytest.mark.parametrize(("prompt", "inside", "outside"), [
    ("80s synthpop", [1980, 1989], [1979, 1990]),
    ("music from the 60s", [1960, 1969], [1959, 1970]),
    ("90s and 2000s r&b", [1990, 2009], [1989, 2010]),
    ("late 90s hip hop", [1997, 1999], [1992, 2003]),
    ("2010-2015 pop", [2010, 2015], [2009, 2016]),
    ("nothing after 1990", [1960, 1990], [1991]),
    ("music from before 1980", [1960, 1979], [1980]),
    ("songs since 2015", [2015, 2024], [2014]),
    ("the 2000s but nothing after 2005", [2000, 2005], [1999, 2006]),
    ("90s rock but nothing from the 80s", [1990, 1999], [1985, 2005]),
    ("Y2K party", [1999, 2003], [1989, 2015]),
    ("oldies", [1955, 1965], [1995]),
    ("I'm in my 40s and like 90s rock", [1990, 1999], [1945, 2005]),
])
def test_years(prompt, inside, outside):
    first, last = read(prompt).facets.era
    assert all(first <= year <= last for year in inside)
    assert not any(first <= year <= last for year in outside)


def test_years_stay_with_their_sound():
    disco, house = read("70s disco and modern house").facets.asks
    assert disco.era == (1970, 1979) and house.era[0] > 2000
    assert read("music for people in their 40s").facets.era is None  # an age, not a decade


@pytest.mark.parametrize(("prompt", "wanted", "refused"), [
    ("songs in Spanish", ["es"], []), ("korean songs", ["ko"], []), ("French rap", ["fr"], []),
    ("bollywood dance party", ["hi"], []), ("music sung in Portuguese", ["pt"], []),
    ("no english songs", [], ["en"]), ("nothing in English", [], ["en"]), ("non-English pop", [], ["en"]),
    ("studying for my spanish exam", [], []), ("dinner at an Italian restaurant", [], []),
])
def test_languages(prompt, wanted, refused):
    facets = read(prompt).facets
    assert (facets.languages, facets.avoid_languages) == (wanted, refused)


@pytest.mark.parametrize(("field", "value", "prompts"), [
    ("vocals", "i", ["instrumental hip hop", "jazz with no vocals", "coding music, no lyrics"]),
    ("vocals", "f", ["female rappers", "songs by women", "girl groups"]),
    ("vocals", "m", ["male vocalists", "boy bands"]),
    ("vocals", None, ["dinner with my girlfriend", "songs with great lyrics"]),
    ("clean", True, ["party music with clean lyrics", "rap with no swearing", "a kid-friendly road trip"]),
    ("clean", False, ["songs for cleaning the house", "rap for the gym"]),
    ("take", "cover", ["acoustic covers", "covers of 80s pop"]),
    ("take", "live", ["live versions of classic rock"]),
    ("take", None, ["curled up under the covers", "live in the moment", "rock, no remixes"]),
    ("popularity", 1, ["the biggest hits of the 90s", "crowd pleasers for a wedding"]),
    ("popularity", -1, ["deep cuts from the 70s", "hidden gems", "indie rock, nothing too mainstream"]),
    ("popularity", 0, ["classic rock", "classical music"]),
    ("arc", "build", ["start slow and build", "a run that starts slow then gets faster"]),
    ("arc", "fade", ["start upbeat and wind down", "party mix that starts loud and ends quiet"]),
    ("arc", None, ["music to wind down after work", "slow songs"]),
    ("minutes", 45, ["45 minute run", "a 45 min workout mix"]),
    ("minutes", 90, ["music for an hour and a half", "90 minutes of jazz"]),
    ("seconds", (0, 180), ["songs under 3 minutes", "songs shorter than 3 minutes for a 30 minute run"]),
    ("seconds", None, ["a 45 minute run"]),
])
def test_voices_lyrics_fame_shape_and_length(field, value, prompts):
    assert {p: getattr(read(p).facets, field) for p in prompts} == dict.fromkeys(prompts, value)


@pytest.mark.parametrize(("prompt", "fewest", "most"), [
    ("20 songs", 20, 20), ("give me 15 tracks for a party", 15, 15), ("a 30 minute run", 6, 12),
    ("200 songs", 50, 100), ("2 songs", 2, 10),  # kept to a sensible size
])
def test_number_of_songs(prompt, fewest, most):
    assert fewest <= read(prompt).length <= most


@pytest.mark.parametrize(("prompt", "subjects", "refused"), [
    ("songs about moving away", {"leaving"}, set()), ("country songs about my dad", {"fathers"}, set()),
    ("something about summer", {"summer"}, set()), ("no songs about love", set(), {"love"}),
    ("songs about love but not about heartbreak", {"love"}, {"breakup"}),
    ("songs about being broke", {"broke"}, set()),  # not a topic of its own, so the word is kept
])
def test_what_songs_are_about(prompt, subjects, refused):
    facets = read(prompt).facets
    assert subjects <= {*facets.topics, *facets.about}
    assert set(facets.avoid_topics) == refused and refused.isdisjoint(facets.topics)


@pytest.mark.parametrize(("prompt", "asked", "left_out"), [
    ("no country", set(), {"country"}),
    ("road trip mix, no country, lots of 90s rock", {"rock", "road trip"}, {"country"}),
    ("without rap or metal, just soft pop", {"soft"}, {"hip-hop", "metal"}),
    ("no rap/country/metal please, jazz", {"jazz"}, {"hip-hop", "country", "metal"}),
    ("less rap more r&b", {"rnb"}, {"hip-hop"}),
    ("not country but folk", {"folk"}, {"country"}),
    ("not only pop but also rock", {"pop", "rock"}, set()),
    ("breakup songs, not too sad", {"breakup"}, {"sad"}),
    ("k-pop workout but no ballads", {"k-pop", "workout"}, {"ballad"}),
    ("don't play anything sad", set(), {"sad"}),
    ("nothing but bangers", set(), set()),
    ("nothing but love songs", {"love"}, set()),
    ("not ready for summer to end", {"summer"}, set()),
])
def test_what_to_leave_out_ends_with_its_clause(prompt, asked, left_out):
    facets = read(prompt).facets
    wanted, avoided = {*kinds(facets.genres), *facets.cues}, {*facets.avoid_genres, *facets.avoid_cues}
    assert asked <= wanted and left_out <= avoided
    assert asked.isdisjoint(avoided) and left_out.isdisjoint(wanted) and bool(avoided) == bool(left_out)


@pytest.mark.parametrize(("prompt", "played", "compared", "excluded"), [
    ("Drake for the gym", ["Drake"], [], []),
    ("Drake, Future and SZA", ["Drake", "Future", "SZA"], [], []),
    ("Drake's best songs", ["Drake"], [], []),
    ("QUEEN AND THE BEATLES", ["Queen", "The Beatles"], [], []),
    ("Tiesto and frederic chopin", ["Tiësto", "Frédéric Chopin"], [], []),
    ("queen songs, earth wind & fire and music by future", ["Queen", "Earth, Wind & Fire", "Future"], [], []),
    ("something like Drake", ["Drake"], ["Drake"], []),
    ("like Drake, Future and SZA", ["Drake", "Future", "SZA"], ["Drake", "Future", "SZA"], []),
    ("rap for the gym, no Drake", [], [], ["Drake"]),
    ("rock without Queen", [], [], ["Queen"]),
    ("less Drake, more SZA", ["SZA"], [], ["Drake"]),
])
def test_artists_are_played_compared_or_left_out(prompt, played, compared, excluded):
    intent = read(prompt)
    assert (intent.seed_artists, intent.facets.like, intent.exclude_artists) == (played, compared, excluded)
    assert not intent.reference_tracks


@pytest.mark.parametrize("prompt", [
    "music for the future", "the future is now", "MUSIC FOR THE FUTURE", "future bass", "queen energy",
    "songs for my queen", "drag queen party", "a september evening", "Songs For September", "Queen Latifah",
    "Future Islands", "queensland road trip", "mandrake root", "Adelaide by night",
])
def test_everyday_words_and_longer_names_are_not_the_artist(prompt):
    intent = read(prompt)
    assert not intent.seed_artists and not intent.reference_tracks


@pytest.mark.parametrize(("prompt", "songs"), [
    ("songs like Under Pressure", {"Under Pressure": "Queen"}),
    ("songs like Come Together", {"Come Together": "The Beatles"}),  # "(Remastered 2009)" in the table
    ("songs like Take Me Home, Country Roads", {"Take Me Home, Country Roads": "John Denver"}),
    ("songs like Pink + White", {"Pink + White": "Frank Ocean"}),
    ("songs like September", {"September": "Earth, Wind & Fire"}),
    ("songs like Don’t Stop Me Now", {"Don't Stop Me Now": "Queen"}),
    ('songs like "passionfruit"', {"Passionfruit": "Drake"}),
    ("“Hotline Bling” on repeat", {"Hotline Bling": "Drake"}),
    ("Adele's Easy On Me", {"Easy On Me": "Adele"}),
    ("bohemian rhapsody by queen", {"Bohemian Rhapsody": "Queen"}),
    ("like Nights by Frank Ocean", {"Nights": "Frank Ocean"}),
    ("Rolling in the Deep by Adele", {"Rolling in the Deep": "Adele"}),  # not in the table
    ("songs like Skyfall and Hurt", {"Skyfall": "Adele", "Hurt": "Johnny Cash"}),
])
def test_song_titles(prompt, songs):
    intent = read(prompt)
    tracks = intent.reference_tracks
    assert [t.artist for t in tracks] == intent.seed_artists == list(songs.values())
    assert all(t.name.startswith(title) for t, title in zip(tracks, songs, strict=True))
    # Words in a title aren't requests, and the song is compared rather than its artist.
    assert not intent.facets.genres and not intent.facets.cues and not intent.facets.like


@pytest.mark.parametrize("start", ["like Drake", "songs like Hotline Bling", 'like "Nights" by Frank Ocean'])
@pytest.mark.parametrize(("change", "quality", "direction"), [
    ("sadder", 1, -1), ("darker", 1, -1), ("happier", 1, 1), ("slower", 0, -1), ("a bit faster", 0, 1),
    ("heavier", 0, 1), ("more upbeat", 0, 1), ("more danceable", 2, 1),
])
def test_a_change_moves_away_from_the_music_compared_to(start, change, quality, direction):
    facets = read(f"{start} but {change}").facets
    assert facets.shift[quality] * direction > 0  # energy, positivity, danceability
    assert facets.energy is None and read(f"something {change}").facets.shift is None


@pytest.mark.parametrize("prompt", ["", "   ", "\n\t", "?!...", "🔥🔥🔥", "\x00", "a playlist please"])
def test_a_request_without_content_asks_for_nothing(prompt):
    intent = read(prompt, pytest.fail)
    assert intent.facets == Facets() and not intent.seed_artists


@pytest.mark.parametrize("prompt", [
    "like", "songs by", "no", '"', "((((", "no Drake like Drake", "80s but not 80s", "from 1990 to 1980",
    "SAD SONGS FOR A RAINY NIGHT", "9999999999 songs, 9999999999 hours", "🎉 party 🎉", "أغاني هادئة للنوم",
    "canciones tristes para llorar, sin reggaetón", "비 오는 날 듣기 좋은 노래", "夜のドライブに合う曲",
    pytest.param("x" * 5000, id="one long word"), pytest.param("no country " * 450, id="one long refusal"),
    pytest.param("sad songs like Drake, " * 230, id="one long list"),
])
def test_odd_input_is_read_without_failing(prompt):
    intent = read(prompt, lambda name: None)
    assert intent.raw_prompt == prompt and 5 <= intent.length <= 100
    assert read(prompt, lambda name: None) == intent


def test_unknown_names_are_offered_best_evidence_first():
    matcher, asked = sample_matcher(), []
    prompt = 'Drake, Glass Animals, songs like "Magdalena Bay" and Wet Leg, a bit by Orville Peck'
    names = [g.name for g in guesses(prompt, matcher.names.scan(prompt), matcher.words, explained)]
    assert names == ["Orville Peck", "Magdalena Bay", "Glass Animals", "Wet Leg"]
    assert read(prompt, asked.append).seed_artists == ["Drake"]  # the catalog knew none of them
    assert asked == names[:3]


def test_unknown_names_are_compared_or_left_out_like_known_ones():
    intent = read("something like Orville Peck but no Wet Leg", str.upper)
    assert intent.seed_artists == intent.facets.like == ["ORVILLE PECK"]
    assert intent.exclude_artists == ["WET LEG"]


@pytest.mark.parametrize("prompt", [
    "Chill music for studying", "Sad Songs for a Rainy Sunday", "Upbeat Pop for the Gym", "I like jazz",
    "songs like this", "songs by the pool", "feel like dancing", "Monday morning", "Drake and SZA",
])
def test_ordinary_words_and_known_artists_are_not_looked_up(prompt):
    read(prompt, pytest.fail)
