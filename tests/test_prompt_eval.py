import json

from typer.testing import CliRunner

from remi_music.cli import app
from remi_music.models import Track
from remi_music.prompt_eval import DRIVE, measure


def test_eval_prompts_cli_offline_and_reproducible(monkeypatch, tmp_path):
    def unexpected_settings():
        raise AssertionError("offline eval should not load user settings")

    monkeypatch.setattr("remi_music.cli.load_settings", unexpected_settings)
    monkeypatch.setenv("REMI_HOME", str(tmp_path))
    runner = CliRunner()
    result = runner.invoke(app, ["eval-prompts"])
    assert result.exit_code == 0, result.exception
    assert result.stdout == runner.invoke(app, ["eval-prompts"]).stdout
    assert not list(tmp_path.iterdir())
    report = json.loads(result.stdout)
    assert report["catalog"] == "synthetic" and report["engine"] == "heuristic"
    assert len(report["scenarios"]) == 4
    for case in report["scenarios"]:
        seeds = case["expected_seeds"]
        assert case["parsed_seeds"] == seeds
        assert "rap" not in case["genres"]
        rows = case["runs"]
        assert [r["discovery"] for r in rows] == [0, 0.25, 0.5, 0.75, 1]
        assert [r["new_actual"] for r in rows] == [0, 3, 6, 9, 12]
        for row in rows:
            assert row["target_met"] and row["returned"] == 12
            assert row["seeds_played"] == seeds
            assert row["seed_hits"] >= len(seeds)
            # Enough in-genre tracks exist on both sides of the slider, even
            # with artist caps. A popular off-genre neighbor should not displace one.
            assert row["genre_hits"] == row["neighborhood_hits"] == 12
            if "Drake" in seeds:
                assert set(case["moods"]) == {"late night", "driving"}
                assert row["mood_hits"] >= 10


def test_short_result_and_misleading_tags_are_not_false_successes():
    known = Track("Cut 2", "Flash", tags=["rnb", "late night"])
    tracks = [known, Track("Cut 1", "Cove"), Track("Cut 4", "Drake")]
    metrics = measure(DRIVE, tracks, {known.key}, target=2)
    assert metrics["new_actual"] == 2 and not metrics["target_met"]
    assert metrics["genre_hits"] == metrics["neighborhood_hits"] == metrics["mood_hits"] == 2
    assert metrics["seed_hits"] == 1 and metrics["seeds_played"] == ["Drake"]
