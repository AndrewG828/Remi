"""Albums named in a request."""

from importlib.resources import files

import pytest

from remi_music import songsets
from remi_music.atlas import Atlas
from remi_music.match import Matcher
from remi_music.mix import build

from .sample import artist, song

ALBUMS = {
    "Rumours": ("Fleetwood Mac", 1977, "Dreams; The Chain; Songbird; Never Going Back"),
    "Tusk": ("Fleetwood Mac", 1979, "Tusk; Sara; Think About Me; Storms"),
    "Abbey Road": ("The Beatles", 1969, "Something; Come Together; Oh! Darling; Because"),
    "1989": ("Taylor Swift", 2014, "Style; Clean; Out Of The Woods; Blank Space"),
    "folklore": ("Taylor Swift", 2020, "cardigan; mirrorball; seven; august"),
    "Thriller": ("Michael Jackson", 1982, "Thriller; Beat It; Billie Jean; Human Nature"),
    "Graduation": ("Kanye West", 2007, "Stronger; Homecoming; Good Morning; I Wonder"),
    "good kid, m.A.A.d city|good kid maad city|gkmc": (
        "Kendrick Lamar", 2012, "Swimming Pools; Money Trees; Real; Poetic Justice"),
    "Red": ("Taylor Swift", 2012, "All Too Well; Holy Ground; Treacherous; Begin Again"),
    "Fleetwood": ("Fleetwood Mac", 1975, "Landslide; Rhiannon; Say You Love Me; Over My Head"),
    "Rock Salt": ("The Beatles", 1966, "Girl; Wait; Michelle; Misery"),
}


@pytest.fixture(scope="module")
def matcher(tmp_path_factory):
    home = tmp_path_factory.mktemp("albums")
    tables = (songsets.song_sets, songsets.albums, songsets.by_name, songsets._table)
    (home / "resources").mkdir()
    lines = [f"{names}\t{by}\t{songs}" for names, (by, _, songs) in ALBUMS.items()]
    (home / "resources" / "albums.tsv").write_text("\n".join(lines), encoding="utf-8")
    rows, key = [], 100
    for k, name in enumerate(dict.fromkeys(by for by, *_ in ALBUMS.values()), 1):
        rows.append(artist(k, name, 9_000_000, genres="rock" if k < 3 else "pop"))
        for by, year, songs in ALBUMS.values():
            for title in songs.split("; ") if by == name else ():
                rows.append(song(key := key + 1, title, year, "rock 9" if k < 3 else "pop 9", pop=70))
    for k in range(20, 60):
        rows += [artist(k, f"Band {k}", genres="rock"), song(k + 1000, f"Tune {k}", 1978, "rock 9")]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(songsets, "files", lambda package: home)
        for table in tables:
            table.cache_clear()
        yield Matcher(Atlas(rows))
    for table in tables:
        table.cache_clear()


@pytest.mark.parametrize(("prompt", "named"), [
    ("songs from Abbey Road", ["Abbey Road by The Beatles"]),
    ("play Rumours", ["Rumours by Fleetwood Mac"]),
    ("Fleetwood Mac's Rumours", ["Rumours by Fleetwood Mac"]),
    ("Rumours and Tusk by Fleetwood Mac", ["Rumours by Fleetwood Mac", "Tusk by Fleetwood Mac"]),
    ("folklore era Taylor Swift", ["folklore by Taylor Swift"]),
    ("1989 by Taylor Swift", ["1989 by Taylor Swift"]),
    ("the album 1989", ["1989 by Taylor Swift"]),
    ("songs from the album Thriller", ["Thriller by Michael Jackson"]),
    ("Kanye West's Graduation", ["Graduation by Kanye West"]),
    ("songs from good kid maad city", ["good kid, m.A.A.d city by Kendrick Lamar"]),
    ("songs off gkmc", ["good kid, m.A.A.d city by Kendrick Lamar"]),
])
def test_an_album_is_its_songs(matcher, prompt, named):
    facets = matcher.read(prompt).facets
    assert facets.sets == named and not facets.like_sets and not facets.words
    wanted = {title.lower() for name in named for title, _ in songsets.by_name()[name].songs}
    mix = build(matcher, matcher.request(matcher.read(prompt)), 4)
    assert len(mix) == 4 and {c.track.name.lower() for c in mix} <= wanted


@pytest.mark.parametrize("prompt", [
    "something like Rumours", "Rumours vibes", "songs similar to the album Rumours",
])
def test_music_like_an_album_is_more_than_the_album(matcher, prompt):
    facets = matcher.read(prompt).facets
    assert facets.like_sets == ["Rumours by Fleetwood Mac"] and not facets.sets
    mix = build(matcher, matcher.request(matcher.read(prompt)), 10)
    assert len(mix) == 10 and any(c.track.artist != "Fleetwood Mac" for c in mix)


@pytest.mark.parametrize("prompt", [
    "songs from 1989", "a graduation party", "songs from graduation", "thriller", "songs about rumours",
    "red wine and pop", "thriller by michael jackson", "something red", "I feel like graduation",
    "Fleetwood Mac", "songs like fleetwood mac", "rock salt",
])
def test_ordinary_words_years_and_songs_are_no_album(matcher, prompt):
    facets = matcher.read(prompt).facets
    assert not facets.sets and not facets.like_sets


def test_every_shipped_album_has_songs_and_an_artist_of_the_table():
    resources = files("remi_music") / "resources"
    lines = {name: (resources / f"{name}.tsv").read_text(encoding="utf-8").splitlines()
             for name in ("atlas", "albums")}
    known = {line.split("\t")[1] for line in lines["atlas"] if line[0] == "@"}
    rows = [line.split("\t") for line in lines["albums"] if line[0] != "#"]
    assert len(rows) > 1000 and all(len(row) == 3 for row in rows)
    assert all(names and by in known and songs.count("; ") >= 2 for names, by, songs in rows)
