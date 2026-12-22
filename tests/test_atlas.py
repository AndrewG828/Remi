"""Song facts: reading the tables, finding songs and artists, fit to a request, and the data that ships."""

import json
import re
from dataclasses import asdict
from importlib.resources import files

import numpy as np
import pytest

from remi_music import atlas, vocab
from remi_music.atlas import Atlas, load_atlas
from remi_music.facets import phrases, read, schools, styles, topics
from remi_music.models import Track

from .sample import sample_matcher


def artist(key, name, fans=1000, language="en", genres="pop", related="", aka="", common=""):
    return "\t".join(map(str, (f"@{key}", name, fans, language, "m", genres, related, aka, common)))


def song(key, title, year=2020, genres="pop", sound="555", moods="happy", scenes="party", about="love",
         marks="3", *credits):
    row = (key, title, year, 50, genres, sound, moods, scenes, about, marks, 200, 9, *credits)
    return "\t".join(map(str, row))


@pytest.fixture(scope="module")
def sample():
    return sample_matcher().atlas


@pytest.fixture(scope="module")
def full():
    return load_atlas()


def test_rows_are_read_in_full():
    table = Atlas(line + "\n" for line in [
        "# a note", "", artist(1, "Nova", 900, "ko", "k-pop,dance pop", "3,404,2", "NV|Nova Girl", "w"),
        song(11, "Glow", 2021, "k-pop,synthpop", "789", "happy", "party", "love,summer", "E2:en", "Rio|Ana"),
        song(12, "밤", "", scenes="", about=""),
        "", "# another note", artist(2, "Rio"), song(21, "Sea"),
    ])
    nova = table.artists[0]
    assert (nova.id, nova.name, nova.fans, nova.language, nova.common) == (1, "Nova", 900, "ko", "w")
    assert (nova.genres, nova.related, nova.aka) == (("k-pop", "dance pop"), (3, 404, 2), ("NV", "Nova Girl"))
    assert table.titles == ["Glow", "밤", "Sea"] and table.credits == [("Rio", "Ana"), (), ()]
    assert [table.artists[j].name for j in table.owner] == ["Nova", "Nova", "Rio"]
    assert table.sound[0].tolist() == [7, 8, 9] and table.years.tolist() == [2021, 0, 2020]  # 0 is unknown
    assert table.genre_names(0) == ["k-pop", "synthpop"] and table.about[0] == ("love", "summer")
    assert table.languages == ["en", "ko", "en"]  # the song's own, or else its artist's
    assert table.about[1] == () and table.tags(1) == ["pop", "happy"]


@pytest.mark.parametrize(("marks", "kinds", "sure", "language"), [
    ("3", set(), 3, "en"), ("E1", {"explicit"}, 1, "en"), ("2:pcm", set(), 2, "pcm"),
    ("HKV2:es", {"holiday", "kids", "alternate"}, 2, "es"), ("IA3", {"instrumental", "acoustic"}, 3, "en"),
])
def test_marks_say_what_kind_of_recording_it_is(marks, kinds, sure, language):
    table = Atlas([artist(1, "A"), song(2, "B", marks=marks)])
    every = "instrumental", "acoustic", "holiday", "kids", "alternate", "explicit"
    assert {kind for kind in every if getattr(table, kind)[0]} == kinds
    assert (table.sure[0], table.language[0]) == (sure, language)


@pytest.mark.parametrize("typo", [{"genres": "pop,hip hop"}, {"moods": "hapy"}, {"scenes": "party,gym"}])
def test_a_misspelled_label_is_an_error_that_names_it(typo):
    with pytest.raises((KeyError, ValueError), match=next(iter(typo.values())).split(",")[-1]):
        Atlas([artist(1, "A"), song(2, "B", **typo)])


@pytest.mark.parametrize(("name", "by", "deezer_id", "found"), [
    ("Renamed since", "Someone", 533609232, "God's Plan"),  # the catalog id is enough
    ("GODS PLAN", "drake", 1, "God's Plan"),  # an id it doesn't have falls back to the name
    ("Life Is Good", "Future", None, "Life Is Good (feat. Drake)"),
    ("Life Is Good (feat. Drake)", "Future", None, "Life Is Good (feat. Drake)"),
    ("God’s Plan [ft. Someone]", "Drake", None, "God's Plan"),
    ("Boogie Wonderland", "Earth, Wind & Fire", None, "Boogie Wonderland (with The Emotions)"),
    ("Hey Jude - Remastered 2015", "The Beatles", None, "Hey Jude (Remastered 2015)"),
    ("Titi Me Pregunto", "Bad Bunny", None, "Tití Me Preguntó"),
    ("Raindrop Pr\u00e9lude", "Frederic Chopin", None, "Raindrop Pre\u0301lude"),  # two ways to write é
    ("Hurt", "Nine Inch Nails", None, None),  # someone else's song with a title the table has
    ("Life", "Future", None, None), ("", "", None, None), ("🔥" * 500, "🔥", None, None),
])
def test_find_recognizes_a_song_however_it_is_credited(sample, name, by, deezer_id, found):
    i = sample.find(Track(name, by, deezer_id=deezer_id))
    assert (None if i is None else sample.titles[i]) == found


def test_titles_in_other_scripts_stay_apart():
    table = Atlas([artist(1, "東京"), song(11, "夜に駆ける"), song(12, "群青"),
                   artist(2, "京都"), song(21, "群青")])
    assert table.find(Track("夜に駆ける (feat. Rio)", "東京")) == 0
    assert [table.find(Track("群青", name)) for name in ("東京", "京都", "大阪")] == [1, 2, None]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_a_shared_name_means_the_better_known_artist(order):
    rows = [artist(1, "Eve", 70_000), song(11, "Fight")], [artist(2, "EVE", 160_000), song(21, "Tambourine")]
    table = Atlas(line for k in order for line in rows[k])
    best = table.artist("eve")
    assert table.artists[best].id == 2 and table.artist_index()["eve"] == best
    assert [table.titles[i] for i in table.artist_songs(best)] == ["Tambourine"]
    assert table.titles[table.find(Track("Fight", "Eve"))] == "Fight"  # the other one's songs are still here


def test_artist_names_ignore_case_and_accents_but_not_missing_words(sample):
    for query, name in (("TIESTO", "Tiësto"), ("frederic chopin", "Frédéric Chopin"), ("bts", "BTS")):
        j = sample.artist(query)
        assert sample.artists[j].name == name and (sample.owner[sample.artist_songs(j)] == j).all()
    assert [sample.artist(x) for x in ("Bad", "Bad Bunny Tribute", "", "🎉")] == [None] * 4


def test_related_artists_keep_their_order_and_skip_unknown_ones():
    table = Atlas([artist(1, "A", related="3,404,2"), song(11, "a"), artist(2, "B"), song(21, "b"),
                   artist(3, "C", related="404"), song(31, "c")])
    assert [[table.artists[k].name for k in table.related(j)] for j in range(3)] == [["C", "B"], [], []]


def test_a_song_becomes_a_track_the_rest_of_the_app_can_use(sample):
    labels = {*vocab.GENRES, *vocab.MOODS, *vocab.SCENES}
    for i in range(len(sample)):
        track = sample.track(i)
        assert track.key == sample.key(i) and sample.find(Track(track.name, track.artist)) == i
        assert set(track.tags) <= labels and track.tags[0] == sample.genre_names(i)[0]
        assert track.image_url.startswith("https://") and str(sample.albums[i]) in track.image_url
        assert json.loads(json.dumps(asdict(track)))["deezer_id"] == sample.ids[i]  # plain enough for JSON


@pytest.mark.parametrize(("fit", "better", "worse"), [
    (lambda a: a.genre_fit(["trap"]), "Mask Off", "Skyfall"),
    (lambda a: a.genre_fit(["country"]), "Take Me Home, Country Roads", "One Dance"),  # it's country folk
    (lambda a: a.genre_fit(["thrash metal", "indie pop"]), "Fight Fire With Fire (Remastered)", "Dumb"),
    (lambda a: a.genre_fit(["thrash metal", "indie pop"]), "Juna", "Dumb"),  # either sound will do
    (lambda a: a.mood_fit({"sad": 1.0}), "Easy On Me", "September"),
    (lambda a: a.scene_fit({"workout": 1.0}), "Enter Sandman", "Nocturne Op.9 - No.2"),
    (lambda a: a.scene_fit({"sleep": 1.0, "relax": 0.6}), "Nocturne Op.9 - No.2", "Enter Sandman"),
    (lambda a: a.range_fit(0, (1, 3)), "O Holy Night", "Heart-Shaped Box"),  # energy
    (lambda a: a.range_fit(1, (7, 9)), "Here Comes The Sun (Remastered 2009)", "Victory Lap"),  # valence
    (lambda a: a.range_fit(2, (8, 9)), "One Dance", "Don't Stop Me Now"),  # danceability
    (lambda a: a.subject_fit(np.array([s == "christmas" for s in a.subjects])), "O Holy Night", "Mask Off"),
])
def test_fits_prefer_the_obvious_song(sample, fit, better, worse):
    scores = fit(sample)
    assert scores.shape == (len(sample),) and scores.min() >= 0 and scores.max() <= 1
    assert scores[sample.titles.index(better)] > scores[sample.titles.index(worse)]


def test_fits_stay_in_bounds_however_much_or_little_is_asked(sample):
    n = len(sample.subjects)
    a_lot = [sample.genre_fit(vocab.GENRES), sample.artist_fit(vocab.GENRES), sample.subject_fit(np.ones(n)),
             sample.mood_fit(dict.fromkeys(vocab.MOODS, 1.6)),  # what a request avoids can weigh over 1
             sample.scene_fit(dict.fromkeys(vocab.SCENES, 1.6)),
             *(sample.range_fit(column, span) for column in range(3) for span in ((9, 9), (1, 1), (40, 50)))]
    nothing = [sample.genre_fit([]), sample.artist_fit([]), sample.subject_fit(np.zeros(n)),
               sample.mood_fit({}), sample.scene_fit({}), sample.crowd_fit({"party": 1.0})]
    assert all(x.min() >= 0 and x.max() <= 1 + 1e-6 for x in a_lot)
    assert not any(x.any() for x in nothing)  # no request, or no playlist table, is no evidence
    assert (sample.range_fit(0, None) == 1).all()  # but no range rules nothing out


def test_main_labels_count_most_and_a_second_match_confirms():
    table = Atlas([
        artist(1, "Trio", genres="jazz"),
        song(11, "both", genres="jazz,pop", moods="tender,lonely", scenes="study,sleep", about="rain,home"),
        artist(2, "Singer"),
        song(21, "one", genres="pop,jazz", moods="hype,tender", scenes="party,study", about="home,rain"),
        artist(3, "Band", genres="metal"),
        song(31, "neither", genres="metal", moods="hype", scenes="gaming", about=""), song(32, "nor this"),
    ])
    rain = np.array([subject == "rain" for subject in table.subjects])
    moods, scenes = table.mood_fit({"tender": 0.6}), table.scene_fit({"study": 0.6})
    artists = table.artist_fit(["jazz"])
    for scores in (table.genre_fit(["jazz"]), table.subject_fit(rain), moods, scenes, artists):
        assert scores[0] > scores[1] > scores[2]
    assert table.mood_fit({"tender": 0.6, "lonely": 0.6})[0] > moods[0] and len(artists) == 3
    assert table.scene_fit({"study": 0.6, "sleep": 0.6})[0] > scenes[0]


def test_range_fit_is_full_inside_and_falls_with_distance():
    table = Atlas([artist(1, "A"), *(song(k, f"energy {k}", sound=f"{k}55") for k in range(1, 10))])
    scores = table.range_fit(0, (3, 5))
    assert (scores[2:5] == 1).all() and (np.diff(scores[:3]) > 0).all() and (np.diff(scores[4:]) < 0).all()


def test_playlists_say_when_a_song_is_played_and_who_it_is_played_with():
    rows = [artist(1, "A"), song(11, "Lift"), song(12, "Lull"), artist(2, "B"), song(21, "Unheard")]
    table = Atlas(rows, ["# note\n", "cues\tworkout,sleep\n", "@1\t404=9,2=6\n", "@404\t1=9\n",
                         "11\t90\n", "12\t18\n", "404\t99\n"])
    lift, lull, unheard = table.crowd_fit({"workout": 1.0})
    assert 1 >= lift > lull > unheard == 0
    assert table.crowd_fit({"sleep": 0.5, "a cue it never saw": 1.0}).argmax() == 1
    others, closeness = table.together[0]
    assert others.tolist() == [1] and 0 < closeness[0] <= 1 and list(table.together) == [0]


def test_a_build_without_the_tables_still_works(tmp_path, monkeypatch):
    monkeypatch.setattr(atlas, "files", lambda package: tmp_path)
    load = load_atlas.__wrapped__  # not the cached one, which other tests share
    assert load() is None
    table = tmp_path / "resources" / "atlas.tsv"
    table.parent.mkdir()
    table.write_text(f"{artist(1, 'A')}\n{song(11, '밤')}\n", encoding="utf-8")
    assert load().titles == ["밤"]  # without the playlist table
    assert not Atlas(["# no rows"]) and not len(Atlas([]).genre_fit(["pop"]))


def test_shipped_songs_are_many_distinct_and_labelled(full):
    assert len(full) >= 40_000
    assert len(set(full.ids.tolist())) == len(full) and len({a.id for a in full.artists}) == len(full.artists)
    assert len({full.key(i) for i in range(len(full))}) == len(full)  # or one of a pair could never be found
    assert full.sound.min() >= 1 and full.sound.max() <= 9 and set(full.vocal.tolist()) <= set("fmxi")
    assert {g for a in full.artists for g in a.genres} <= set(vocab.GENRES)  # loading checks the song labels
    assert all(full.genre_names(i) for i in range(len(full)))
    assert all(len(full.artist_songs(j)) for j in full.artist_index().values())  # every known name has music
    assert full.cues and set(full.cues) <= set(vocab.CUES) and full.listening.max() <= 9
    assert full.listening.any(axis=1).mean() > 0.5  # rows the loader can't place are skipped without an error


def test_shipped_rows_have_known_marks_and_no_spotify_data():
    rows = {table.name: [line.split("\t") for line in table.read_text(encoding="utf-8").split("\n")
                         if not line.startswith("#")]
            for table in (files("remi_music") / "resources").iterdir() if table.name.endswith(".tsv")}
    marks = {row[9] for row in rows["atlas.tsv"] if row[0].lstrip("-").isdigit()}
    assert marks and all(re.fullmatch(r"[IAHKVE]*[123](:[a-z]{2,3})?", x) for x in marks)  # or it's ignored
    named = {row[0] for table in rows.values() for row in table if "spotify" in " ".join(row).lower()}
    # Three live sessions whose Deezer titles say where they were recorded.
    assert named <= {"2133594107", "3660942772", "1989607017"}


def test_shipped_styles_and_schools_use_known_genres():
    assert all(style.labels and set(style.labels) <= set(vocab.GENRES) for style in styles().values())
    assert {style.school for style in styles().values()} - {""} <= set(schools())
    for name, school in schools().items():
        assert school.name in schools() and set(school.labels) <= set(vocab.GENRES), name
        assert school.years is None or 1900 <= school.years[0] <= school.years[1] < 2100, name
        assert len(school.artists) > 1 and all(x and x == x.strip() for x in school.artists), name


def test_shipped_phrases_and_topics_use_known_labels(full):
    for words, phrase in phrases().items():
        assert phrase.cues and set(phrase.cues) <= set(vocab.CUES), words
        assert set(phrase.topics) <= set(topics()), words
        assert phrase.energy is None or 1 <= phrase.energy[0] <= phrase.energy[1] <= 9, words
    for cues in (vocab.CUE_TOPICS, vocab.CUE_OFF_TOPICS):
        assert {topic for about in cues.values() for topic in about} <= set(topics())
    for name, subjects in topics().items():
        assert all(0 < weight <= 1 for weight in subjects.values()), name
        fit = full.subject_fit(np.array([subjects.get(s, 0) for s in full.subjects]))
        assert (fit >= 0.5).sum() >= 10, name  # there are songs to answer "songs about ..."


def test_every_label_can_be_asked_for_by_name():
    unread = {genre for genre in vocab.GENRES if genre not in read(f"{genre} playlist")[0].genres}
    # Two are left out until they are fixed: Indian "indi-pop" and 70s "afrobeat" share their stems and win.
    assert unread <= {"other", "indie pop", "afrobeats"}
    for cue in vocab.CUES:
        facets = read(f"{cue} playlist")[0]
        assert cue in facets.cues or facets.genres, cue  # "holiday" is a genre too
    assert all(topic in read(f"songs about {topic}")[0].topics for topic in topics())


def test_similarity_is_mutual_unless_one_genre_is_a_kind_of_the_other():
    score = np.array(vocab.SIMILARITY)
    above = [vocab.ancestors(genre) for genre in vocab.GENRES]
    assert score.min() >= 0 and score.max() <= 1 and (score.diagonal() == 1).all()
    for i, j in np.argwhere(score != score.T):
        assert vocab.GENRES[i] in above[j] or vocab.GENRES[j] in above[i]
    assert all(score[vocab.genre_index(g), j] > 0 for j, broader in enumerate(above) for g in broader)
