import pytest

from scripts.fit_prompt_ranker import GRID, compare, fit, promote, utility


def test_regularization_prefers_baseline_and_rejects_holdout():
    row = {"id": "edm1", "grades": [4, 1],
           "mixes": dict.fromkeys(["base", "alt", *map(str, range(len(GRID)))], [0, 1])}
    assert fit([row])[0] == 0
    assert utility(row["grades"], [0, 1]) > utility(row["grades"], [1, 0])
    with pytest.raises(ValueError):
        fit([{**row, "id": "edm5"}])


def test_reversals_and_near_ties_are_not_wins():
    rows = [{"id": f"rock{i}", "scores": {"base": [65, 65], "fit": scores}}
            for i, scores in enumerate(([75, 64], [66, 67], [69, 70], [59, 62], [80, 65]))]
    counts, _, tail = compare(rows, "fit", "base")
    assert counts == {"tie": 3, "win": 1, "loss": 1}
    assert tail == .75


def test_no_promotion_on_incomplete_or_duplicated_samples():
    rows = [{"id": f"{g}{i}", "scores": {"base": [55, 55], "alt": [56, 56], "fit": [62, 62]}}
            for g in ("rap", "edm", "country", "kpop", "latin", "rock") for i in range(5, 10)]
    assert promote(rows)
    assert not promote(rows[:-1])
    assert not promote(rows[:-1] + rows[:1])
    target = [{**row, "id": "g_" + row["id"]} for row in rows]
    assert promote(target, targeted=True)
    for row in target[:5]:
        row["scores"]["fit"] = [40, 40]
    assert not promote(target, targeted=True)
