from datetime import UTC, datetime, timedelta

import pytest

from remi_music.history import TasteProfile, build_from_spotify
from remi_music.models import Track
from remi_music.sync import quick_sync

NOW = datetime.now(UTC).replace(microsecond=0)


class Spotify:
    """Only expose the two permitted reads. Count pages when actually fetched."""

    def __init__(self, recent, pages):
        self.recent = recent
        self.pages = pages
        self.reads = []

    def recently_played(self):
        self.reads.append("plays")
        return self.recent

    def saved_pages(self):
        for page in self.pages:
            self.reads.append("saves")
            if isinstance(page, Exception):
                raise page
            yield page


def run(sp, existing):
    updates = []
    result = quick_sync(sp, existing, lambda n, message: updates.append(n))
    assert updates and updates == sorted(updates) and 0 <= updates[0] <= updates[-1] <= 1
    return result


def test_quick_retains_top_export_owner_and_single_counts_overlaps(tmp_path):
    ranked = Track("Ranked", "Artist", "spotify:track:a")
    song = Track("Song", "Artist", "spotify:track:b")
    old = NOW.isoformat()
    play = (song, old)
    full = build_from_spotify({"short_term": [ranked]}, {"short_term": ["Top"]},
                              [play, play], [song, song], NOW)
    full.spotify_owner = "spotify:listener"
    full.add(Track("Imported", "Export"), 2.5)
    assert full.track_weights[song.key] == 0.8
    path = tmp_path / "history.json"
    full.save(path)
    before = TasteProfile.load(path)
    assert before == full

    repeat = (song, (NOW + timedelta(seconds=1)).isoformat())
    overlap = (song, old.replace("+00:00", "Z"))
    sp = Spotify([repeat, repeat, overlap], [[ranked, ranked, song], AssertionError("extra read")])
    updated = run(sp, before)
    assert sp.reads == ["plays", "saves"]
    assert before == full  # no mutation of the old snapshot
    assert updated.artist_weights["Top"] == 3
    assert updated.artist_weights["Export"] == 2.5
    assert updated.track_weights[ranked.key] == 3.3  # new save of an existing top track
    assert updated.track_weights[song.key] == pytest.approx(1.3, abs=0.001)
    assert updated.spotify_owner == full.spotify_owner
    updated.save(path)
    assert run(sp, TasteProfile.load(path)) == updated


def test_first_quick_on_legacy_profile_seeds_only_one_page(tmp_path):
    known = Track("Old", "Artist")
    old = TasteProfile()
    old.add(known, 7)
    legacy_json = old.to_json()
    del legacy_json["sync_state"], legacy_json["spotify_owner"]
    legacy = TasteProfile.from_json(legacy_json)
    fresh = Track("Fresh", "Artist")
    saved = Track("New save", "Artist")
    plays = [(known, NOW.isoformat()), (fresh, NOW.isoformat())]
    sp = Spotify(plays, [[saved, known], AssertionError("no legacy backfill")])
    first = run(sp, legacy)
    assert sp.reads == ["plays", "saves"]
    assert first.track_weights[known.key] == 7
    assert first.track_weights[saved.key] == 0.3
    assert first.track_weights[fresh.key] == pytest.approx(0.5, abs=0.001)
    path = tmp_path / "history.json"
    first.save(path)
    assert run(sp, TasteProfile.load(path)) == first
    later = (known, (NOW + timedelta(minutes=1)).isoformat())
    assert run(Spotify([later], []), first).track_weights[known.key] == pytest.approx(7.5, abs=0.001)


def test_new_saves_cross_pages_and_duplicates_in_same_run_are_not_markers():
    known = Track("Old", "Artist")
    previous = build_from_spotify({}, {}, [], [known])
    songs = [Track(str(n), "Artist") for n in range(51)]
    sp = Spotify([], [[], [known, *songs[:49]], [songs[48]], [*songs[49:], known],
                      AssertionError("fetched beyond overlap")])
    result = run(sp, previous)
    assert sp.reads == ["plays"] + ["saves"] * 4
    assert result.track_weights == {t.key: 0.3 for t in [known, *songs]}


def test_stale_play_windows_do_not_recount_evicted_events():
    song = Track("Song", "Artist")
    plays = [(song, (NOW - timedelta(minutes=n)).isoformat()) for n in range(100)]
    old = build_from_spotify({}, {}, plays[50:], [])
    updated = run(Spotify(plays[:50], []), old)
    assert updated.track_weights[song.key] > old.track_weights[song.key]
    assert len(updated.sync_state.plays) == 50
    assert run(Spotify([], []), updated) == updated
    assert run(Spotify(plays[50:], []), updated) == updated


def test_paging_failure_does_not_advance_checkpoint():
    previous = build_from_spotify({}, {}, [], [Track("Saved", "Artist")])
    before = TasteProfile.from_json(previous.to_json())
    new = Track("New", "Artist")
    sp = Spotify([(new, NOW.isoformat())], [[new], RuntimeError("rate limited")])
    with pytest.raises(RuntimeError, match="rate limited"):
        run(sp, previous)
    assert previous == before
