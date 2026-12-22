"""Song matching against a fake Spotify search. Every request is counted, because they are scarce."""

import time

import httpx
import pytest

from remi_music.cache import Cache
from remi_music.spotify.client import SpotifyClient
from remi_music.spotify.matching import EXACT, NO, OTHER_TAKE, SAME, Memory, Recording, best, fit
from remi_music.spotify.usage import SpotifyRateLimit


def song(name, artist="Drake", uri=None, *others):
    return {"name": name, "artists": [{"name": a} for a in (artist, *others)],
            "uri": uri or f"spotify:track:{name.replace(' ', '')}"}


class FakeSearch:
    """Answers `track:"T" artist:"A"` and `artist:"A"` from a list of songs, ten at a time."""

    def __init__(self, songs, limit_after=None):
        self.songs, self.queries, self.limit_after = songs, [], limit_after

    def __call__(self, request):
        if self.limit_after is not None and len(self.queries) >= self.limit_after:
            return httpx.Response(429, headers={"Retry-After": "600"})
        query, offset = request.url.params["q"], int(request.url.params.get("offset", 0))
        self.queries.append(query)
        assert request.url.params["limit"] == "10"
        parts = [p.split('"')[1].casefold() for p in query.split(':')[1:]]
        artist, title = parts[-1], parts[0] if len(parts) == 2 else ""
        rows = [s for s in self.songs if artist in [a["name"].casefold() for a in s["artists"]]
                and s["name"].casefold().startswith(title)]
        return httpx.Response(200, json={"tracks": {"items": [None, *rows[offset:offset + 10]]}})


def client(search, cache=None):
    return SpotifyClient(lambda: "token", cache, httpx.MockTransport(search))


@pytest.mark.parametrize(("name", "title", "grade"), [
    ("Marvins Room", "Marvin's Room", EXACT),
    ("Halo", "Halo (feat. Someone)", SAME),
    ("Money - 2011 Remaster", "Money", SAME),
    ("Halo - Live", "Halo", OTHER_TAKE),
    ("Halo", "Halo (Acoustic)", OTHER_TAKE),
    ("Pressure Live", "Pressure", OTHER_TAKE),
    ("Don't Stop Believin'", "Don't Stop Believing", SAME),
    ("Homesick", "Home", NO),
    ("Halo (Karaoke Version)", "Halo", NO),
])
def test_grades_how_well_a_recording_matches(name, title, grade):
    assert fit(Recording("spotify:track:1", name, ["Drake"]), title, "Drake") == grade
    assert fit(Recording("spotify:track:1", name, ["Someone"]), title, "Drake") == NO


def test_accents_and_scripts_do_not_mix_up_artists():
    assert fit(Recording("u", "Halo", ["Beyoncé"]), "Halo", "Beyonce") == EXACT
    assert fit(Recording("u", "Halo", ["A東京"]), "Halo", "A京都") == NO
    assert fit(Recording("u", "夜に駆ける", ["YOASOBI"]), "夜に駆ける", "YOASOBI") == EXACT
    assert fit(Recording("u", "群青", ["YOASOBI"]), "夜に駆ける", "YOASOBI") == NO


def test_prefers_the_studio_take_and_the_artists_own_release():
    rows = [Recording("live", "Halo - Live", ["Drake"]), Recording("guest", "Halo", ["Someone", "Drake"]),
            Recording("own", "Halo", ["Drake"])]
    assert best(rows, "Halo", "Drake")[0].uri == "own"
    assert best(rows[:2], "Halo", "Drake")[0].uri == "guest"
    assert best(rows[:1], "Halo", "Drake") == (rows[0], OTHER_TAKE)
    assert best([], "Halo", "Drake") == (None, NO)


def test_every_result_is_remembered_across_restarts(tmp_path):
    search = FakeSearch([song("Halo"), song("Halo Again"), song("Other", "Someone", None, "Drake")])
    assert client(search, Cache(tmp_path / "c")).find_track("Halo", "Drake") == "spotify:track:Halo"
    assert len(search.queries) == 1
    later = client(search, Cache(tmp_path / "c"))
    assert later.find_track("Halo Again", "drake") == "spotify:track:HaloAgain"
    songs = [("Halo", "Drake"), ("Halo Again", "Drake"), ("New", "Drake"), ("New", "Drake")]
    assert later.searches_needed(songs) == 1
    assert len(search.queries) == 1


def test_one_artist_is_searched_once_for_several_songs():
    songs = [song(f"Song {n}") for n in "abcdefghijklm"]
    search = FakeSearch(songs)
    wanted = [(s["name"], "Drake") for s in songs[:12]] + [("Lost", "Drake"), ("Song a", "Drake")]
    found = list(client(search).find_tracks(wanted))
    assert found == [s["uri"] for s in songs[:12]] + [None, songs[0]["uri"]]
    # Ten answers from the first request. Two stragglers and one missing song are left for a second page.
    assert search.queries == ['artist:"Drake"', 'artist:"Drake"', 'track:"Lost" artist:"Drake"']


def test_two_songs_are_not_worth_an_artist_search():
    search = FakeSearch([song("One"), song("Two")])
    list(client(search).find_tracks([("One", "Drake"), ("Two", "Drake")]))
    assert search.queries == ['track:"One" artist:"Drake"', 'track:"Two" artist:"Drake"']


def test_a_miss_is_asked_again_after_a_week_and_a_match_kept_for_months(monkeypatch):
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    search = FakeSearch([song("Halo")])
    sp = client(search)
    assert sp.find_track("Halo", "Drake") and sp.find_track("Lost", "Drake") is None
    assert sp.find_track("Lost", "Drake") is None and len(search.queries) == 2
    now += 8 * 86400
    search.songs.append(song("Lost"))
    assert sp.find_track("Halo", "Drake") and len(search.queries) == 2
    assert sp.find_track("Lost", "Drake") == "spotify:track:Lost" and len(search.queries) == 3
    now += 100 * 86400
    assert sp.find_track("Halo", "Drake") and len(search.queries) == 4


def test_a_rate_limit_keeps_the_answers_so_far():
    cache = Cache()
    search = FakeSearch([song(x, x) for x in "ABC"], limit_after=2)
    songs = [(x, x) for x in "ABC"]
    found = client(search, cache).find_tracks(songs)
    assert [next(found), next(found)] == ["spotify:track:A", "spotify:track:B"]
    with pytest.raises(SpotifyRateLimit):
        next(found)
    search.limit_after = None
    assert list(client(search, cache).find_tracks(songs)) == [f"spotify:track:{x}" for x in "ABC"]
    assert len(search.queries) == 3


def test_another_take_is_a_last_resort_and_is_looked_for_again_later(monkeypatch):
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    search = FakeSearch([song("Halo - Live", uri="spotify:track:live")])
    sp = client(search)
    assert sp.find_track("Halo", "Drake") == "spotify:track:live"
    assert sp.find_track("Halo", "Drake") == "spotify:track:live" and len(search.queries) == 1
    assert sp.cover_art("Halo", "Drake") is None
    search.songs.append(song("Halo"))
    now += 8 * 86400
    assert sp.find_track("Halo", "Drake") == "spotify:track:Halo" and len(search.queries) == 2


def test_memory_holds_no_account_details_and_stays_small():
    memory = Memory(Cache())
    memory.learn(Recording(f"spotify:track:{n}", f"Song {n}", ["Drake"]) for n in range(500))
    assert len(memory.by("DRAKE")) == 200
    assert set(vars(memory.by("Drake")[0])) == {"uri", "name", "artists", "cover", "seen"}


def test_malformed_results_are_skipped():
    items = [{"name": "Halo", "uri": "spotify:track:1", "artists": []},
             {"name": "Halo", "artists": [{"name": "Drake"}]},
             {"artists": [{"name": "Drake"}], "uri": "spotify:track:2"}, song("Halo", uri="spotify:track:3")]
    sp = client(lambda _: httpx.Response(200, json={"tracks": {"items": items}}))
    assert sp.find_track("Halo", "Drake") == "spotify:track:3"
    assert client(lambda _: httpx.Response(200, json={})).find_track("Halo", "Drake") is None
