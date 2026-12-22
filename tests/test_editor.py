"""The optional language-model editor, with a fake endpoint. No test leaves the machine."""

import json
from dataclasses import dataclass, field

import httpx
import pytest

from remi_music.editor import Editor, edit
from remi_music.mix import Taste, build
from remi_music.models import Track, norm

from .sample import sample_matcher


@dataclass
class Model:
    """Answers with `reply(user message)`, and keeps what it was sent."""

    reply: object
    sent: list[dict] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(json.loads(request.content))
        answer = self.reply(self.sent[-1]["messages"][1]["content"]) if callable(self.reply) else self.reply
        if isinstance(answer, int):
            return httpx.Response(answer)
        content = answer if isinstance(answer, str) else json.dumps(answer)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def editor(model: Model, **options) -> Editor:
    return Editor("key", "https://llm.test/v1", "demo", transport=httpx.MockTransport(model), **options)


def mix_for(prompt: str, n: int = 6, discovery: float = 1.0, taste: Taste | None = None):
    matcher = sample_matcher()
    request = matcher.request(matcher.read(prompt))
    return matcher, request, build(matcher, request, n, discovery, taste)


def listed(message: str) -> list[str]:
    return [line.split(". ", 1)[1] for line in message.split("Shortlist:\n")[1].splitlines()]


def test_the_model_chooses_and_orders_from_the_shortlist():
    matcher, request, local = mix_for("upbeat pop")
    model = Model({"picks": [9, 7, 5, 3, 1, 2]})
    out = edit(editor(model), matcher, request, "upbeat pop", local, 6, Taste())
    songs = listed(model.sent[0]["messages"][1]["content"])
    expected = {songs[k - 1].split(" (")[0] for k in (9, 7, 5, 3, 1, 2)}
    assert {f"{c.track.name} - {c.track.artist}".split(" (")[0] for c in out} == expected
    assert len(out) == 6 and all("editor" in c.sources for c in out)


def test_it_never_hears_about_the_listener():
    matcher = sample_matcher()
    request = matcher.request(matcher.read("upbeat pop"))
    mine = build(matcher, request, 3)[0].track
    secret = Track("A Song Only I Have", mine.artist)
    taste = Taste(known=lambda t: t.key in (mine.key, secret.key), songs=[mine, secret])
    local = build(matcher, request, 6, 0.5, taste)
    known = [c.track.key for c in local if taste.known(c.track)]
    assert known
    model = Model({"picks": [1, 2, 3, 4, 5, 6]})
    out = edit(editor(model), matcher, request, "upbeat pop", local, 6, taste)
    message = json.dumps(model.sent[0])
    assert mine.name not in message and secret.name not in message
    assert [c.track.key for c in out if taste.known(c.track)] == known  # still in the mix
    assert len(out) == len(local)


@pytest.mark.parametrize("reply", [500, "not json", {"picks": []}, {"picks": [999]}, [1, 2], {"picks": "x"}])
def test_any_failure_keeps_the_local_mix(reply):
    matcher, request, local = mix_for("upbeat pop")
    out = edit(editor(Model(reply)), matcher, request, "upbeat pop", local, 6, Taste())
    assert [c.track.key for c in out] == [c.track.key for c in local]


def test_two_failures_pause_the_calls():
    now = [0.0]
    model = Model(500)
    ed = editor(model, clock=lambda: now[0])
    assert [ed.choose(f"mix {k}", ["a", "b"], 2) for k in range(4)] == [None] * 4
    assert len(model.sent) == 2 and ed.resting
    now[0] = 301.0
    model.reply = {"picks": [2, 1]}
    assert ed.choose("mix 5", ["a", "b"], 2).picks == [1, 0]
    assert not ed.resting


def test_the_same_question_is_asked_once():
    model = Model({"picks": [1]})
    ed = editor(model)
    assert ed.choose("mix", ["a"], 1) is ed.choose("mix", ["a"], 1)
    assert len(model.sent) == 1


def test_added_songs_must_exist_and_fit():
    matcher = sample_matcher()
    a = matcher.atlas
    prompt = "upbeat pop, no Tiësto"
    request = matcher.request(matcher.read(prompt))
    local = build(matcher, request, 6)
    banned = next(a.track(i) for i in range(len(a)) if a.artists[a.owner[i]].name == "Tiësto")
    have = {c.track.key for c in build(matcher, request, 60, loose=True)}
    real = next((a.track(i) for i in range(len(a)) if a.key(i) not in have and not a.alternate[i]
                 and norm(a.artists[a.owner[i]].name) not in request.banned), None)
    add = [{"title": banned.name, "artist": banned.artist}, {"title": "Never Recorded", "artist": "Nobody"}]
    if real:
        add.append({"title": real.name, "artist": real.artist})

    class Catalog:
        asked = []

        def search(self, text, limit=5):
            self.asked.append(text)
            return [Track("Something Else", "Nobody")], []

    out = edit(editor(Model({"picks": [1, 2], "add": add})), matcher, request, prompt, local, 6, Taste(),
               catalog=Catalog())
    keys = {c.track.key for c in out}
    assert banned.key not in keys and "nobody::never recorded" not in keys
    assert Catalog.asked == ["Never Recorded Nobody"]
    assert not real or real.key in keys
    assert len(out) == 6


def test_one_artist_cannot_take_over():
    matcher, request, local = mix_for("pop", n=8)
    rows = []

    def reply(message):
        rows[:] = listed(message)
        first = rows[0].rsplit(" - ", 1)[1].split(" (")[0]
        same = [k for k, row in enumerate(rows, 1) if f" - {first}" in row]
        return {"picks": same + [k for k in range(1, len(rows) + 1) if k not in same]}

    out = edit(editor(Model(reply)), matcher, request, "pop", local, 8, Taste())
    counts = {}
    for c in out:
        counts[c.track.artist] = counts.get(c.track.artist, 0) + 1
    assert len(out) == 8 and max(counts.values()) <= 2


def test_long_mixes_stay_local():
    matcher, request, local = mix_for("pop", n=60)
    model = Model({"picks": [1]})
    assert edit(editor(model), matcher, request, "pop", local, 60, Taste()) is local
    assert model.sent == []
