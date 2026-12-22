import pytest

from remi_music.models import Track
from remi_music.web import search
from remi_music.web.library import Library


def reference_score(term, words):
    if term in words:
        return 4
    if any(word.startswith(term) for word in words):
        return 3
    if len(term) >= 3 and any(term in word for word in words):
        return 2
    if len(term) >= 4 and any(search.one_edit_apart(term, word) for word in words):
        return 1
    return 0


def reference_lookup(index, query):
    phrase = search.fold(query)
    results = {}
    for group, entries in index.items():
        matches = []
        for title, words, value in entries:
            scores = [reference_score(term, words) for term in phrase.split()]
            if scores and all(scores):
                rank = (title == phrase, title.startswith(phrase), sum(scores), f" {title} " in f" {phrase} ")
                matches.append((rank, value))
        matches.sort(key=lambda match: match[0], reverse=True)
        results[group] = [value for _, value in matches[:search.LIMIT]]
    return results


@pytest.fixture(scope="module")
def index():
    titles = ["Héllo", "Hello World", "Say Hello", "Helol", "Helo", "Helllo", "Hella", "Helloing",
              "Helol Othello", "Othello Helloing", "Helloing Hello", "L’été", "Straße", "東京の夜"]
    tracks = [Track(title, "Beyoncé") for title in titles]
    tracks.extend(Track(f"Play Hello {n}", "東京") for n in range(30))
    library = Library([], set(), set(), "", {}, tracks)
    playlists = [{"id": n, "title": title, "saved": True, "tracks": []} for n, title in enumerate(titles)]
    return search.build_index("guest", None, library, playlists)


@pytest.mark.parametrize("query", [
    "", "---", "h", "el", "ell", "helo", "hello", "HELLO hello", "beyonce hello", "hello missing",
    "Beynoce", "l'ete", "STRASSE", "東京", "東京 hello", "hello 東京",
])
def test_lookup_matches_stable_reference(index, query):
    assert search.lookup(index, query) == reference_lookup(index, query)
