import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.playlist_success import FAMILIES, summarize


def suite(size=1):
    manifest = [{"id": f"{f}{i}", "family": f, "prompt": f"Play {f} mix {i}"}
                for i in range(size) for f in FAMILIES]
    results = [{"id": entry["id"], "unique": 10, "constraints": True, "targets": 5,
                "fit": 56, "coherence": 14, "variety": 10, "violation": False} for entry in manifest]
    return {"manifest": manifest, "results": results}


def test_missing_is_failure_and_order_is_by_manifest():
    data = suite()
    data["results"].pop(1)
    data["results"][0]["unique"] = 9
    data["results"].reverse()
    report = summarize(data)
    assert report["failed_ids"] == ["rap0", "edm0"]
    assert report["missing_ids"] == ["edm0"]
    assert report["per_family"]["edm"]["failures"] == 1
    assert report["success_rate"] == 0.75
    assert report["wilson_95"] == pytest.approx([0.40927543, 0.92852079])
    assert not report["goal_met"]


def test_empty_suite():
    report = summarize(suite(0))
    assert report["total"] == 0
    assert report["success_rate"] is report["wilson_95"] is None
    assert not report["goal_met"]


def test_exact_score_and_overall_thresholds():
    data = suite(25)
    for row in data["results"][:10]:
        row.update(fit=55, coherence=20)
    report = summarize(data)
    assert report["successes"] == 190 and report["goal_met"]
    data["results"][10]["variety"] = 9
    assert not summarize(data)["goal_met"]


def test_family_floor_and_suite_requirements():
    assert not summarize(suite(24))["goal_met"]
    data = suite(30)
    for row in data["results"][:24:8]:
        row["unique"] = 9
    assert summarize(data)["goal_met"]
    data["results"][24]["unique"] = 9
    assert not summarize(data)["goal_met"]
    data = suite(25)
    data["manifest"][0]["family"] = "rock"
    assert not summarize(data)["goal_met"]


@pytest.mark.parametrize("change", [{"constraints": False}, {"violation": True}, {"targets": 4}, None])
def test_one_unmet_or_unverified_hard_gate_blocks_goal(change):
    data = suite(25)
    if change:
        data["results"][0].update(change)
    else:
        data["results"].pop(0)
    report = summarize(data)
    assert report["successes"] == 199 and not report["goal_met"]
    assert report["hard_failure_ids" if change else "missing_ids"] == ["rap0"]


@pytest.mark.parametrize("change", [
    {"id": "rap0"}, {"id": "unknown"}, {"id": 2}, {"constraints": 1}, {"violation": 0},
    {"fit": 56.0}, {"unique": True}, {"targets": -1}, {"targets": 6}, {"coherence": 21},
    {"variety": 11}, {"fit": 71}, {"unique": "10"},
])
def test_invalid_result(change):
    data = suite()
    data["results"][1].update(change)
    with pytest.raises(ValueError):
        summarize(data)


@pytest.mark.parametrize("change", [
    {"id": "rap0"}, {"id": ""}, {"family": "other"}, {"prompt": 1}, {"prompt": " "},
    {"prompt": "  ＰLAY   RAP\tMix 0 "},
])
def test_invalid_manifest(change):
    data = suite()
    data["manifest"][1].update(change)
    with pytest.raises(ValueError):
        summarize(data)


def test_cli(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "playlist_success.py"
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(suite()))
    cmd = [sys.executable, script, path]
    assert json.loads(subprocess.check_output(cmd)) == summarize(suite())
    path.write_text("{}")
    result = subprocess.run(cmd, capture_output=True)
    assert result.returncode == 2 and b"manifest" in result.stderr
