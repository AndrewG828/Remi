"""A small copy of the song table (28 artists) and made-up rows, so tests don't need all of it."""

from functools import lru_cache
from pathlib import Path

from remi_music import vocab
from remi_music.atlas import Atlas
from remi_music.match import Matcher


@lru_cache(maxsize=1)
def sample_matcher() -> Matcher:
    text = Path(__file__).with_name("sample_atlas.tsv").read_text(encoding="utf-8")
    return Matcher(Atlas(text.splitlines()))


def artist(key, name, fans=9000, language="en", genres="pop", related="", aka="", common=""):
    return "\t".join(map(str, (f"@{key}", name, fans, language, "m", genres, related, aka, common)))


def song(key, title, year=2020, genres="pop 9", sound="555", feel="", about="love", marks="3", guests="",
         album=9, pop=50, tempo="", suits=""):
    """`feel` lists what the song is rated 9 for. Everything else is a 4."""
    digits = "".join("9" if name in feel.split(",") else "4" for name in vocab.FEELINGS)
    row = (key, title, year, pop, genres, sound, digits, about, marks, 200, album, guests, suits, tempo)
    return "\t".join(map(str, row))
