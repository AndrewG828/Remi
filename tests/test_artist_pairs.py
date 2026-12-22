import httpx
import pytest

from remi_music.intent import HeuristicIntentParser
from remi_music.models import Track
from remi_music.web.language import interpret


class Catalog:
    def __init__(self):
        self.names = {name.lower(): name for name in ("Amber and Jade", "Amber", "Jade")}
        self.tracks = [Track("Duet", "Amber and Jade")]
        self.related = []
        self.calls = []

    def artist_top_tracks(self, name, limit):
        self.calls.append(("tracks", name, limit))
        return self.tracks

    def similar_artists(self, name, limit):
        self.calls.append(("related", name, limit))
        return self.related

    def artist_exists(self, name):
        self.calls.append(("artist", name))
        return self.names.get(name.lower())


def resolve(catalog, prompt="mix some Amber and Jade"):
    parser = HeuristicIntentParser(catalog.names.get)
    return interpret(prompt, catalog, lambda text: (parser.parse(text), []))[0].seed_artists


def test_sparse_duet_needs_two_verified_artists():
    catalog = Catalog()
    assert resolve(catalog) == ["Amber", "Jade"]
    assert catalog.calls == [
        ("tracks", "Amber and Jade", 8), ("related", "Amber and Jade", 15),
        ("artist", "Amber"), ("artist", "Jade"),
    ]


@pytest.mark.parametrize("case", ["band", "related", "missing", "wrong", "offline"])
def test_preserve_compound_artist(case):
    catalog = Catalog()
    if case == "band":
        catalog.tracks.append(Track("Encore", "Amber and Jade"))
    if case == "related":
        catalog.related = [("Peer", 1)]
    if case == "missing":
        del catalog.names["jade"]
    if case == "wrong":
        catalog.names["jade"] = "Jade Coast"
    if case == "offline":
        def unavailable(*args, **kwargs):
            raise httpx.ReadTimeout("offline")

        catalog.artist_top_tracks = unavailable
    assert resolve(catalog) == ["Amber and Jade"]
    if case in ("band", "related"):
        assert not any(call[0] == "artist" for call in catalog.calls)


@pytest.mark.parametrize("prompt", ['mix some "Amber and Jade"', "Amber and Jade without Jade"])
def test_explicit_name_or_excluded_half_never_split(prompt):
    catalog = Catalog()
    assert resolve(catalog, prompt) == ["Amber and Jade"]
    assert not catalog.calls


def test_song_credit_keeps_the_duet():
    catalog = Catalog()
    catalog.search = lambda query, limit: (catalog.tracks, [])
    assert resolve(catalog, "like Duet by Amber and Jade") == ["Amber and Jade"]
    assert not catalog.calls


def test_multiple_seeds_do_not_trigger_pair_probes():
    catalog = Catalog()
    catalog.names["echo"] = "Echo"
    assert resolve(catalog, "Amber and Jade, Echo") == ["Amber and Jade", "Echo"]
    assert not catalog.calls
