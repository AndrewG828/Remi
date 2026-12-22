"""Score an offline playlist evaluation against its predeclared prompt manifest."""

import argparse
import json
import math
import unicodedata
from pathlib import Path

FAMILIES = ("rap", "edm", "rock", "country", "pop", "rnb", "kpop", "latin")


def _index(data: dict, key: str) -> dict[str, dict]:
    rows = data.get(key)
    if not isinstance(rows, list):
        raise ValueError(f"{key} must be an array")
    indexed = {}
    for i, row in enumerate(rows):
        ident = row.get("id") if isinstance(row, dict) else None
        if not isinstance(ident, str) or not ident or ident.strip() != ident:
            raise ValueError(f"{key}[{i}] needs a nonempty string id without surrounding whitespace")
        if ident in indexed:
            raise ValueError(f"duplicate {key} id: {ident}")
        indexed[ident] = row
    return indexed


def _validate_result(row: dict) -> None:
    for key in ("constraints", "violation"):
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{row['id']}: {key} must be boolean")
    for key, maximum in (("unique", None), ("targets", 5), ("fit", 70), ("coherence", 20), ("variety", 10)):
        value = row.get(key)
        if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
            raise ValueError(f"{row['id']}: invalid {key} count or score")


def _stats(successes: int, total: int) -> dict:
    rate = interval = None
    if total:
        rate = successes / total
        z = 1.959963984540054
        center = successes + z**2 / 2
        margin = z * math.sqrt(successes * (1 - rate) + z**2 / 4)
        interval = [max(0, (center - margin) / (total + z**2)),
                    min(1, (center + margin) / (total + z**2))]
    return {"total": total, "successes": successes, "failures": total - successes,
            "success_rate": rate, "wilson_95": interval}


def summarize(data: dict) -> dict:
    """Return manifest-based rates, including missing results as failures."""
    if not isinstance(data, dict):
        raise ValueError("expected an object containing manifest and results")
    manifest = _index(data, "manifest")
    results = _index(data, "results")
    unknown = results.keys() - manifest.keys()
    if unknown:
        raise ValueError(f"unknown result id: {min(unknown)}")

    prompts = set()
    counts = dict.fromkeys(FAMILIES, 0)
    wins = dict.fromkeys(FAMILIES, 0)
    failed, missing, hard = [], [], []
    for ident, entry in manifest.items():
        family = entry.get("family")
        if family not in FAMILIES:
            raise ValueError(f"{ident}: invalid family")
        prompt = entry.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError(f"{ident}: prompt must be a string")
        normalized = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
        if not normalized or normalized in prompts:
            raise ValueError(f"{ident}: empty or duplicate prompt")
        prompts.add(normalized)
        counts[family] += 1
        row = results.get(ident)
        if row is None:
            missing.append(ident)
        else:
            _validate_result(row)
            if not row["constraints"] or row["targets"] != 5 or row["violation"]:
                hard.append(ident)
            elif (row["unique"] == 10 and row["fit"] >= 56
                  and row["fit"] + row["coherence"] + row["variety"] >= 80):
                wins[family] += 1
                continue
        failed.append(ident)

    total = len(manifest)
    successes = sum(wins.values())
    goal_met = (
        total >= 200 and len(set(counts.values())) == 1
        and successes * 100 >= total * 95
        and all(wins[f] * 10 >= counts[f] * 9 for f in FAMILIES)
        and not hard and not missing
    )
    return {
        **_stats(successes, total),
        "per_family": {f: _stats(wins[f], counts[f]) for f in FAMILIES},
        "failed_ids": failed, "missing_ids": missing, "hard_failure_ids": hard,
        "goal_met": goal_met,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON file containing manifest and results arrays")
    args = parser.parse_args()
    try:
        report = summarize(json.loads(args.input.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
