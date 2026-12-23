"""Song facts: reading the tables, finding songs and artists, fit to a request, and the data that ships."""

import json
import re
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from remi_music import atlas, vocab
from remi_music.atlas import Atlas, load_atlas
from remi_music.facets import read
from remi_music.models import Track
from remi_music.wording import phrases, schools, styles, topics

from .sample import artist, sample_matcher, song


@pytest.fixture(scope="module")
def sample():
    return sample_matcher().atlas


@pytest.fixture(scope="module")
def full():
    return load_atlas()


def test_rows_are_read_in_full():
    table = Atlas(line + "\n" for line in [
        "# a note", "", artist(1, "Nova", 900, "ko", "k-pop,dance pop", "3,404,2", "NV|Nova Girl", "w"),
        song(11, "Glow", 2021, "k-pop 9,synthpop 6", "789", "happy", "love,summer", "E2:en", "Rio|Ana"),
        song(12, "밤", "", feel="party,happy", about=""),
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
    assert table.about[1] == () and table.tags(1) == ["pop", "happy", "party"]
    assert table.rated("happy").tolist() == [9, 9, 4] and table.rated("party").tolist() == [4, 9, 4]
    assert (table.strength[0] > 0).tolist() == [True, True, False, False, False]


def test_rows_may_lack_their_empty_last_cells(sample):
    text = Path(__file__).with_name("sample_atlas.tsv").read_text(encoding="utf-8")
    table = Atlas(line.rstrip() for line in text.splitlines())
    assert (table.artists, table.titles, table.credits) == (sample.artists, sample.titles, sample.credits)
    assert not all(sample.credits) and not all(a.common for a in sample.artists)  # there were some to trim


@pytest.mark.parametrize(("marks", "kinds", "sure", "language"), [
    ("3", set(), 3, "en"), ("E1", {"explicit"}, 1, "en"), ("2:pcm", set(), 2, "pcm"),
    ("HKV2:es", {"holiday", "kids", "alternate"}, 2, "es"), ("IA3", {"instrumental", "acoustic"}, 3, "en"),
])
def test_marks_say_what_kind_of_recording_it_is(marks, kinds, sure, language):
    table = Atlas([artist(1, "A"), song(2, "B", marks=marks)])
    every = "instrumental", "acoustic", "holiday", "kids", "alternate", "explicit"
    assert {kind for kind in every if getattr(table, kind)[0]} == kinds
    assert (table.sure[0], table.language[0]) == (sure, language)


@pytest.mark.parametrize(("genres", "wrong"), [("pop 9,hip hop 5", "hip hop 5"), ("pop", "pop"), ("", "")])
def test_a_misspelled_genre_is_an_error_that_names_it(genres, wrong):
    with pytest.raises(ValueError, match=f"'B' .*, not '{wrong}'"):
        Atlas([artist(1, "A"), song(2, "B", genres=genres)])


def test_a_song_with_ratings_missing_is_an_error_that_names_it():
    with pytest.raises(ValueError, match="'B' needs 30 digits"):
        Atlas([artist(1, "A"), song(2, "B").replace("4" * 30, "4" * 29)])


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


def test_a_guest_is_no_part_of_the_title_with_or_without_brackets():
    table = Atlas([artist(1, "Nova"), song(11, "Glow Feat. Rio"), song(12, "Sea ft Rio"), song(13, "Sea"),
                   song(14, "Feat. of Strength"), song(15, "Aftermath featuring Ana (Live)"),
                   song(16, "Triumph (feat. Ana, Rio"), song(17, "Syrup (feat. Ana (UGK) & Rio)")])
    for title, i in (("Glow", 0), ("Glow (feat. Rio)", 0), ("Glow Feat. Rio", 0), ("Glow ft. Someone", 0),
                     ("Sea", 2), ("Sea (feat. Rio)", 2), ("Sea ft Rio", 1), ("Sea feat. Ana", 2),
                     ("Feat. of Strength", 3), ("Aftermath", 4), ("After", None), ("", None),
                     ("Triumph", 5), ("Triumph (feat. Rio)", 5), ("Glow (feat. Ana, Ri", 0), ("Syrup", 6)):
        assert table.find(Track(title, "Nova")) == i, title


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


def test_related_artists_keep_their_order_and_skip_those_without_songs():
    table = Atlas([artist(1, "A", related="3,404,2"), song(11, "a"), artist(2, "B"), song(21, "b"),
                   artist(3, "C", related="404,4,1"), song(31, "c"), artist(4, "A")])  # the last has no songs
    names = [[table.artists[k].name for k in table.related(j)] for j in range(4)]
    assert names == [["C", "B"], [], ["A"], []]


def test_a_song_becomes_a_track_the_rest_of_the_app_can_use(sample):
    labels = {*vocab.GENRES, *vocab.FEELINGS}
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
    (lambda a: a.feel_fit({"sad": 1.0}), "Easy On Me", "September"),
    (lambda a: a.feel_fit({"workout": 1.0}), "Enter Sandman", "Nocturne Op.9 - No.2"),
    (lambda a: a.feel_fit({"sleep": 1.0, "smooth": 0.6}), "Nocturne Op.9 - No.2", "Enter Sandman"),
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
             sample.feel_fit(dict.fromkeys(vocab.FEELINGS, 1.6)),
             *(sample.range_fit(column, span) for column in range(3) for span in ((9, 9), (1, 1), (40, 50)))]
    nothing = [sample.genre_fit([]), sample.artist_fit([]), sample.subject_fit(np.zeros(n)),
               sample.feel_fit({})]
    assert all(x.min() >= 0 and x.max() <= 1 + 1e-6 for x in a_lot)
    assert not any(x.any() for x in nothing)  # no request is no evidence
    assert (sample.range_fit(0, None) == 1).all()  # but no range rules nothing out


def test_a_song_fits_as_much_as_it_is_rated_for_what_is_asked():
    table = Atlas([
        artist(1, "Trio", genres="jazz"),
        song(11, "both", genres="jazz 9,pop 3", feel="gentle,sleep", about="rain,home"),
        artist(2, "Singer"),
        song(21, "one", genres="pop 8,jazz 6", feel="gentle,party", about="home,rain"),
        artist(3, "Band", genres="metal"),
        song(31, "neither", genres="metal 9", feel="hype", about=""), song(32, "nor this"),
    ])
    rain = np.array([subject == "rain" for subject in table.subjects])
    lullaby = table.feel_fit({"gentle": 0.6, "sleep": 0.6})
    for scores in (table.genre_fit(["jazz"]), table.subject_fit(rain), lullaby, table.artist_fit(["jazz"])):
        assert scores[0] > scores[1] > scores[2]
    assert table.feel_fit({"gentle": 0.3}).tolist() == table.feel_fit({"gentle": 1.0}).tolist()
    assert table.feel_fit({"gentle": 1.0}, 0) == 1 and len(table.artist_fit(["jazz"])) == 3


def test_a_crossover_is_of_a_genre_but_a_tinge_of_it_is_not():
    table = Atlas([artist(1, "A"), *(song(k, f"rated {k}", genres=f"pop 9,jazz {k}") for k in range(1, 10))])
    assert table.has_genre("jazz").tolist() == [k >= 4 for k in range(1, 10)]
    assert table.has_genre("pop").all() and not table.has_genre("metal").any()
    fit = table.genre_fit(["jazz"])
    assert (np.diff(fit) > 0).all() and fit[-1] == 1


def test_range_fit_is_full_inside_and_falls_with_distance():
    table = Atlas([artist(1, "A"), *(song(k, f"energy {k}", sound=f"{k}55") for k in range(1, 10))])
    scores = table.range_fit(0, (3, 5))
    assert (scores[2:5] == 1).all() and (np.diff(scores[:3]) > 0).all() and (np.diff(scores[4:]) < 0).all()


def test_playlists_say_who_an_artist_is_played_with():
    rows = [artist(1, "A"), song(11, "Lift"), artist(2, "B"), song(21, "Lull"), artist(3, "Alone")]
    table = Atlas(rows, ["# note\n", "1\t404=9,2=6\n", "2\t404=9\n", "404\t1=9\n"])
    others, closeness = table.together[0]
    assert others.tolist() == [1] and 0 < closeness[0] <= 1
    assert list(table.together) == [0]  # artists without songs here are left out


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
    assert len(full.together) > 0.5 * len(full.artists)  # unknown artists are skipped without an error


def test_shipped_rows_have_known_marks_and_no_spotify_data():
    rows = {table.name: [line.split("\t") for line in table.read_text(encoding="utf-8").split("\n")
                         if not line.startswith(("#", "@"))]  # "@" is for names listeners give a collection
            for table in (files("remi_music") / "resources").iterdir() if table.name.endswith(".tsv")}
    marks = {row[8] for row in rows["atlas.tsv"] if row[0].lstrip("-").isdigit()}
    assert marks and all(re.fullmatch(r"[IAHKVE]*[123](:[a-z]{2,3})?", x) for x in marks)  # or it's ignored
    named = {row[0] for table in rows.values() for row in table if "spotify" in " ".join(row).lower()}
    # Three live sessions whose Deezer titles say where they were recorded.
    assert named <= {"2133594107", "3660942772", "1989607017"}


def test_shipped_styles_and_schools_use_known_genres():
    assert all(style.labels and set(style.labels) <= set(vocab.GENRES) for style in styles().names.values())
    assert {style.school for style in styles().names.values()} - {""} <= set(schools())
    for name, school in schools().items():
        assert school.name in schools() and set(school.labels) <= set(vocab.GENRES), name
        assert school.years is None or 1900 <= school.years[0] <= school.years[1] < 2100, name
        assert len(school.artists) > 1 and all(x and x == x.strip() for x in school.artists), name


def test_shipped_phrases_and_topics_use_known_labels(full):
    for words, phrase in phrases().names.items():
        assert phrase.cues and set(phrase.cues) <= set(vocab.CUES), words
        assert set(phrase.topics) <= set(topics()), words
        assert phrase.energy is None or 1 <= phrase.energy[0] <= phrase.energy[1] <= 9, words
    assert {topic for about in vocab.CUE_TOPICS.values() for topic in about} <= set(topics())
    for name, topic in topics().items():
        assert all(0 < weight <= 1 for weight in topic.subjects.values()), name
        fit = full.subject_fit(np.array([topic.subjects.get(s, 0) for s in full.subjects]))
        assert (fit >= 0.5).sum() >= (10 if topic.broad else 3), name  # there are songs to answer it


def test_every_label_can_be_asked_for_by_name():
    assert {genre for genre in vocab.GENRES if genre not in read(f"{genre} playlist")[0].genres} <= {"other"}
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
