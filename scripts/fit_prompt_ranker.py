"""Replay the offline, anonymous prompt-ranking fit and its separate blind test.

Only uses model grades and within-prompt integer song positions. No network,
account, listening history, catalog, or live app access.
"""

import argparse
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

# Additive changes to current-v1: genre chart, named artist, popularity, lexical discount,
# repeat discount after the first per artist, and song-reference weight.
GRID = list(itertools.product((0, 1.25), (0, .55), (0, .25), (0, .85), (0, .30), (0, .40)))


def utility(grades, order):
    """Discount early misses more heavily; keep a fixed 0..1 scale across prompts."""
    discount = [1 / math.log2(n + 2) for n in range(len(order))]
    return sum(grades[j] * w for j, w in zip(order, discount, strict=True)) / (4 * sum(discount))


def balanced(values):
    genres = defaultdict(list)
    for prompt_id, value in values.items():
        genres[prompt_id[:-1]].append(value)
    return mean(mean(group) for group in genres.values())


def fit(train):
    if not train or not all(int(row["id"][-1]) < 5 for row in train):
        raise ValueError("Training requires training IDs only")
    scores = {}
    for name in ["base", "alt", *map(str, range(len(GRID)))]:
        scores[name] = balanced({
            row["id"]: utility(row["grades"], row["mixes"][name]) for row in train
        })
    # A change must buy at least 0.1 percentage point per additional parameter.
    winner = max(range(len(GRID)), key=lambda k: scores[str(k)] - .001 * sum(bool(x) for x in GRID[k]))
    return winner, scores


def compare(test, left, right):
    """One vote per prompt, never two independent samples for reversed orders."""
    counts = Counter()
    gaps = {}
    for row in test:
        a, b = row["scores"][left], row["scores"][right]
        if len(a) != 2 or len(b) != 2:
            raise ValueError("Both orders are required")
        diffs = [x - y for x, y in zip(a, b, strict=True)]
        gaps[row["id"]] = mean(diffs)
        # Ignore sub-three-point changes and any reversal or single-order tie.
        if min(diffs) > 0 and mean(diffs) >= 3:
            counts["win"] += 1
        elif max(diffs) < 0 and mean(diffs) <= -3:
            counts["loss"] += 1
        else:
            counts["tie"] += 1
    n = counts["win"] + counts["loss"]
    tail = sum(math.comb(n, i) for i in range(counts["win"], n + 1)) / 2**n
    return dict(counts), balanced(gaps), tail


def promote(test, *, targeted=False):
    """Use only the preselected challenger. No searching the grid on test."""
    prefix = "g_" if targeted else ""
    if Counter(row["id"] for row in test) != Counter(
        f"{prefix}{g}{i}" for g in ("rap", "edm", "country", "kpop", "latin", "rock") for i in range(5, 10)
    ):
        return False
    _, gap, tail = compare(test, "fit", "base")
    _, vs_alt, _ = compare(test, "fit", "alt")
    if targeted:
        genres = {row["id"][:-1] for row in test}
        return gap >= 2 and tail <= .025 and vs_alt > 0 and all(
            compare([r for r in test if r["id"][:-1] == g], "fit", "base")[1] >= -5 for g in genres
        )
    return gap >= 2 and tail <= .05 and vs_alt > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    data = json.loads(parser.parse_args().data.read_text())
    winner, scores = fit(data["train"])
    print("Training utility:", {k: round(scores[k], 5) for k in ("base", "alt", str(winner))})
    print("Grid ID and changes:", winner, GRID[winner])
    for key in ("test", "confirm"):
        test = data.get(key, [])
        if not test:
            continue
        print(key)
        if data["frozen"] != winner or any(int(row["id"][-1]) < 5 for row in test):
            raise ValueError("Holdout must use the frozen winner and disjoint IDs")
        for left, right in (("alt", "base"), ("fit", "base"), ("fit", "alt")):
            counts, gap, tail = compare(test, left, right)
            print(f"{left} vs {right}: {counts}, mean gap {gap:+.2f}, one-sided sign p={tail:.4f}")
        print("Promote:", promote(test, targeted=key == "confirm"))


if __name__ == "__main__":
    main()
