"""A small copy of the song table (28 artists), so matching can be tested without loading all of it."""

from functools import lru_cache
from pathlib import Path

from remi_music.atlas import Atlas
from remi_music.match import Matcher


@lru_cache(maxsize=1)
def sample_matcher() -> Matcher:
    text = Path(__file__).with_name("sample_atlas.tsv").read_text(encoding="utf-8")
    return Matcher(Atlas(text.splitlines()))
