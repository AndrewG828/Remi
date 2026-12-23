"""Songs looked up to fill what the song facts can't: limits, outages and the Discovery split."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from remi_music.deezer import DeezerTrack
from remi_music.embed import HashingEmbedder
from remi_music.history import TasteProfile
from remi_music.models import Track
from remi_music.web.engine import Ranking

from .fakes import FakeCatalog, fake_catalog
from .sample import sample_matcher


class Charts(FakeCatalog):
    """A catalog where every chart holds the same songs."""

    def __init__(self, *songs):
        self.songs = songs

    def tag_top_tracks(self, tag, limit=50):
        return list(self.songs[:limit])

    def similar_artists(self, artist, limit=30):
        return []

    def artist_top_tracks(self, artist, limit=15):
        return []


class Down(FakeCatalog):
    """A catalog that can't be reached."""

    def fail(self, *_, **__):
        raise httpx.ConnectError("offline")

    artist_exists = similar_artists = artist_top_tracks = tag_top_tracks = track_tags = artist_tags = fail


def found(title, artist="Someone", **facts):
    """A song the table doesn't have, with what a Deezer row says about it."""
    return DeezerTrack(title, artist, **{"explicit": False, "seconds": 200, **facts})


def mix(prompt, catalog, length=25, discovery=1.0, history=(), matcher=sample_matcher, taste=None, **options):
    taste = taste or TasteProfile()
    for t in history:
        taste.add(t, 1.0)
    intent = sample_matcher().read(prompt, {"Wizkid": "Wizkid"}.get)
    intent = replace(intent, length=length, discovery=discovery)
    ranking = Ranking(Path("unused"), matcher)
    return ranking.playlist(catalog, HashingEmbedder(), taste, intent, **options)


def looked_up(rows):
    return [c.track.name for c in rows if not c.sources & {"atlas", "catalog"}]


LIMITS = [
    ("hip-hop, no explicit", [found("Fine"), found("Clean", "Future")],
     [found("Rude", explicit=True), found("Unmarked", explicit=None), Track("Mask Off", "Future")]),
    ("trap for my kids", [found("Fine")], [found("Rude", explicit=True)]),  # the table has none of these
    ("hip-hop for church", [found("Fine", "Future")], [found("Rude", "Future", explicit=True)]),
    ("trap songs under 4 minutes", [found("Short")],
     [found("Long", seconds=400), found("Unmeasured", seconds=None), Track("Nights", "Frank Ocean")]),
    ("trap songs under 1 minute", [found("Skit", seconds=50)], [found("Song"), Track("2.0", "BTS")]),
    ("trap with money in the title", [found("Money Talks")], [found("Moneymaker"), Track("2.0", "BTS")]),
    ("songs in Korean", [found("Ours", "IU")], [found("Theirs", "Adele"), found("Whose")]),
    ("k-pop, no English", [found("Ours", "IU")], [found("Theirs", "Adele"), Track("Dynamite", "BTS")]),
    ("instrumental piano", [found("Ballade", "Frédéric Chopin"), found("Typical")], [found("Sung", "Adele")]),
    ("instrumental reggae", [], [found("Whose")]),  # the table has no reggae to tell what's typical
    ("country songs by women", [found("Hers", "Kacey Musgraves")], [found("His", "Johnny Cash")]),
    # No lookup says when a song came out, so only the parts without years can be filled.
    ("trap songs from the 2020s", [], [found("Whenever"), found("New", "Future"), Track("2.0", "BTS")]),
    ("2010s trap and 2020s jazz", [], [found("Whenever"), Track("2.0", "BTS")]),
    ("trap and 2020s jazz", [found("New", "Future")], [found("Later work", "Miles Davis")]),
    ("sad songs from the 1950s", [], [found("Later work", "Miles Davis")]),  # known for his early ones
    ("trap songs, no Drake", [found("Mine"), found("Drakensberg")],
     [found("One (feat. Drake)"), found("Two ft. Drake"), found("Three - with Drake"),
      found("Ours", "Drake & Co"), found("Quiet guest", credits=("Someone", "Drake")),
      found("Four", full_title="Four (feat. Drake)"), found("Drake Type Beat"),
      Track("Life Is Good (feat. Drake)", "Future")]),
    ("trap songs, no BTS", [found("BTS Fever")], [found("Duet (feat. BTS)"), Track("2.0", "BTS")]),
    ("trap songs, no tiesto", [found("Mine")], [found("Duet (with TIËSTO)")]),
    ("pop rap, no Wizkid", [found("Mine")], [Track("One Dance", "Drake")]),  # only the table names the guest
    ("trap songs, no remixes", [found("Mine")], [found("Hit", full_title="Hit (Someone Remix)")]),
    ("remixes of trap songs", [found("Hit", full_title="Hit (feat. X) [Someone Remix]")], [found("Mine")]),
    ("trap duets", [found("Two", full_title="Two (with Someone)")], [found("One")]),
    # Whatever else they sing, and a playlist about holidays may be for the beach.
    ("christmas songs", [found("Silent Night", "Adele"), found("Last Christmas")], [found("Holiday")]),
    # Nothing is ruled out here, but it still has to be trap, not a carol and not a song the mix passed over.
    ("trap songs", [found("Anything"), found("New", "Future")],
     [Track("2.0", "BTS"), Track("Easy On Me", "Adele"), found("New ballad", "Adele"),
      Track("O Holy Night", "Mariah Carey"), found("Trap Christmas")]),
    # One of the four songs by BTS is trap, and one of the six by Drake is house.
    ("trap songs", [], [found("More", "BTS")]),
    ("house songs", [found("New", "Fred again..")], [found("More", "Drake")]),
]


@pytest.mark.parametrize("owner", ["", "me"])  # without and with a cached pool
@pytest.mark.parametrize("prompt, kept, dropped", LIMITS)
def test_looked_up_songs_keep_to_the_limits_of_the_request(prompt, kept, dropped, owner):
    facts = mix(prompt, Charts())
    rows = mix(prompt, Charts(*dropped, *kept), pool_key=owner)
    assert [c.track for c in rows[:len(facts)]] == [c.track for c in facts]
    known = {c.track.name for c in facts}  # the table's own answers don't need looking up
    assert sorted(looked_up(rows)) == sorted(t.name for t in kept if t.name not in known)


def test_left_out_artists_stay_out_when_there_are_no_song_facts():
    charts = Charts(found("Duet (feat. Drake)"), found("Hit", "Drake"), found("Mine"))
    assert looked_up(mix("trap songs, no Drake", charts, matcher=None)) == ["Mine"]


def test_clean_requests_get_no_explicit_songs_from_the_charts():
    rows, table = mix("clean hip-hop for my kids", fake_catalog(), 10), sample_matcher().atlas
    assert rows and not any(table.explicit[i] for c in rows if (i := table.find(c.track)) is not None)


@pytest.mark.parametrize("owner", ["", "me"])
def test_history_is_not_a_reason_to_break_a_limit(owner):
    rude = [Track("Nights", "Frank Ocean"), found("Rude", explicit=True)]
    rows = mix("reggae, no explicit", Charts(found("Fine")), discovery=0.5, history=rude, pool_key=owner)
    assert looked_up(rows) == ["Fine"]


def test_history_and_spotify_hits_keep_to_the_limits_too():
    songs = Track("Theirs (feat. Drake)", "Someone"), Track("Ours", "Someone"), Track("Nights", "Frank Ocean")
    for options in ({"history": songs}, {"seed_tracks": songs}):
        rows = mix("trap songs, no Drake", Charts(found("New")), discovery=0.5, pool_key="me", **options)
        assert {*looked_up(rows)} == {"Ours", "New"}


def test_more_songs_by_artists_in_the_mix_keep_to_the_limits_too():
    catalog = Charts(found("Fine"))
    rude = [found(f"Rude {i}", explicit=True) for i in range(9)]
    catalog.cached_artist_tracks = lambda artist: [*rude, found("Also fine")]
    assert {*looked_up(mix("trap songs, no explicit", catalog, pool_key="me"))} == {"Fine", "Also fine"}


@pytest.mark.parametrize("owner", ["", "me"])
def test_an_outage_leaves_the_songs_already_found(owner):
    facts, rest = (mix("instrumental piano", catalog, 10, pool_key=owner) for catalog in (Charts(), Down()))
    assert 0 < len(facts) < 10 and [c.track for c in rest] == [c.track for c in facts]
    with pytest.raises(httpx.ConnectError):  # nothing to fall back on
        mix("reggae", Down(), 10, pool_key=owner)


def test_an_outage_halfway_leaves_the_first_lookups():
    songs = [found(f"Song {i}", f"Band {i}") for i in range(60)]

    def failing():  # the second round takes more songs from the same chart, and looks up who made them
        catalog = Charts(*songs)
        catalog.artist_tags = Mock(side_effect=[[]] * 40 + [httpx.ConnectError("offline")])
        return catalog

    first = looked_up(mix("reggae", failing(), 50, pool_key="me"))
    assert sorted(first) == sorted(t.name for t in songs[:40])
    with pytest.raises(httpx.ConnectError):  # nothing to fall back on
        mix("reggae", failing(), 50, pool_key="me", pinned=tuple(songs[:40]))


@pytest.mark.parametrize("prompt, discovery", [
    ("trap songs from the 2020s", 1), ("instrumental reggae", 1), ("reggae", 0), ("trap songs", 0),
])
def test_nothing_is_looked_up_when_no_song_could_qualify(prompt, discovery):
    catalog = Mock(wraps=Charts(found("Whose")))
    mix(prompt, catalog, discovery=discovery, history=[Track("Mask Off", "Future")], pool_key="me")
    assert not catalog.method_calls


def test_a_familiar_mix_can_have_songs_that_are_not_among_the_best_matches(monkeypatch):
    monkeypatch.setattr("remi_music.mix._TOP", 1)
    ours = [Track("Mask Off", "Future"), Track("Dynamite", "BTS"), Track("Easy On Me", "Adele"),
            Track("Nights", "Frank Ocean"), found("Ours"), found("Ours, but rude", explicit=True)]
    rows = mix("happy songs, no explicit", Charts(*ours, found("New")), discovery=0, history=ours)
    assert {c.track.name for c in rows} == {"Dynamite", "Easy On Me", "Ours"}


def test_songs_that_are_ruled_out_cost_no_lookups_and_hide_no_others():
    rude = [found(f"Rude {i}", f"Rapper {i}", explicit=True) for i in range(60)]
    fine = [found(f"Fine {i}", f"Singer {i}") for i in range(5)]
    catalog = Mock(wraps=Charts(*rude, *fine))
    rows = mix("reggae, no explicit", catalog, 5, pool_key="me")
    assert sorted(looked_up(rows)) == [t.name for t in fine]
    assert {c.args[0] for c in catalog.artist_tags.call_args_list} == {t.artist for t in fine}


def test_favorite_artists_only_fill_a_gap_with_what_was_asked_for():
    class Lists(Charts):
        def artist_top_tracks(self, artist, limit=15):  # their best known songs are explicit
            return [found(f"{artist} {i}", artist, explicit=i < 10) for i in range(limit)]

    catalog, taste = Mock(wraps=Lists()), TasteProfile(spotify_derived=True)
    for artist in ("Adele", "Future"):
        taste.add_artist(artist, 1.0)
    rows = mix("trap songs, no explicit", catalog, 8, taste=taste, pool_key="me")
    assert sorted(looked_up(rows)) == [f"Future {i}" for i in range(10, 17)]  # next to "2.0" by BTS
    assert [c.args[0] for c in catalog.artist_tags.call_args_list] == ["Future"]


@pytest.mark.parametrize("synced", [True, False])
def test_unknown_artists_have_to_be_on_the_playlists_of_the_genre_asked_for(synced):
    class ByTag(Charts):
        def tag_top_tracks(self, tag, limit=50):
            return [found("Schlager", "Stranger")] if tag == "party" else [found("Trap tune", "Newcomer")]

    taste = TasteProfile(spotify_derived=synced)
    ours = [Track("Older tune", "Newcomer"), Track("Older schlager", "Stranger")]
    options = {"discovery": 0.5, "history": ours, "taste": taste}
    assert {*looked_up(mix("trap for a party", ByTag(), **options))} == {"Trap tune", "Older tune"}
    assert "Schlager" in looked_up(mix("party songs", ByTag(), 200))  # any kind of music will do


def test_artists_close_to_one_the_request_names_do_not():
    class Near(Charts):
        def similar_artists(self, artist, limit=30):
            return [("Neighbor", 0.9)]

        def artist_top_tracks(self, artist, limit=15):
            return [found("Close", artist)] if artist == "Neighbor" else []

    assert looked_up(mix("trap like Future", Near(found("Hit")), 100)) == ["Close"]


def test_lookups_are_not_reused_for_other_limits():
    ranking = Ranking(Path("unused"), sample_matcher)
    charts = Charts(found("Rude", explicit=True), found("Fine"))
    loose = replace(sample_matcher().read("trap songs"), length=25, discovery=1.0)
    clean = replace(loose, facets=replace(loose.facets, clean=True))
    for intent, names in ((clean, ["Fine"]), (loose, ["Fine", "Rude"])):
        rows = ranking.playlist(charts, HashingEmbedder(), TasteProfile(), intent, pool_key="me")
        assert sorted(looked_up(rows)) == names


def test_a_gap_is_asked_for_what_the_split_still_misses():
    ours = [Track("Mask Off", "Future"), *(found(f"Ours {i}", f"Friend {i}") for i in range(8))]
    new = [found(f"New {i}", f"Stranger {i}") for i in range(12)]
    known = {t.key for t in ours}
    for discovery, familiar in ((0.5, 6), (0.75, 3)):
        rows = mix("trap songs", Charts(*new, *ours), 12, discovery, ours)
        assert len(rows) == 12 and sum(c.track.key in known for c in rows) == familiar


@pytest.mark.parametrize("history", [[], [Track("Easy On Me", "Adele"), Track("Oh My God", "Adele")]])
def test_a_gap_holds_no_places_for_familiar_songs_that_are_not_there(history):
    hits = [found(f"Hit {i}", "Famous", listeners=900_000) for i in range(12)]
    others = [found(f"Song {i}", f"Stranger {i}") for i in range(12)]
    rows = mix("trap songs", Charts(*hits, *others), 12, 0.5, history)
    assert len(rows) == 12 and sum(c.track.artist == "Famous" for c in rows) <= 2  # or variety goes first


def test_songs_already_in_the_mix_take_no_place_in_the_gap():
    facts = [c.track for c in mix("trap songs", Charts())]
    new = [found(f"New {i}", f"Stranger {i}") for i in range(12)]
    for discovery in (0.2, 0.75):
        rows = mix("trap songs", Charts(*new, *facts), 12, discovery, facts)  # they know what the table has
        assert len(rows) == 12 and len({c.track.key for c in rows}) == 12


def test_one_side_of_the_split_fills_in_for_the_other():
    facts = [c.track for c in mix("trap songs", Charts())]
    ours = [found(f"Ours {i}", f"Friend {i}") for i in range(8)]
    new = [found(f"New {i}", f"Stranger {i}") for i in range(12)]
    assert len(mix("trap songs", Charts(*new[:2], *ours), 12, 0.5, [*facts, *ours])) == 12
    rows = mix("trap songs", Charts(*new, *ours[:2]), 12, 0.2, ours[:2])
    assert len(rows) == 12 and {"Ours 0", "Ours 1"} < {*looked_up(rows)}
    assert len(mix("trap songs", Charts(*new, *ours), 12, 0.2, ours)) == 12
