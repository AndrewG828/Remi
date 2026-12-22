"""Replay the three training-only prompt ranking fits offline with NumPy.

Headerless CSV: family index, prompt index, grade, baseline score, then
artist, related, song, moodChart, genreChart, artistGenre, lexical, popular,
seasonal, seedGenre, liveVersion. Output weights follow that same feature order.
"""

import json
from pathlib import Path

import numpy as np

TRAIN = Path(__file__).resolve().parents[1] / "docs" / "ridge-train.csv"
LOW = [0, 0, 0, 0, 0, 0, -0.65, -0.15, -1.4, 0, -0.4]
HIGH = [0.6, 0.4, 0.45, 0.65, 0.6, 0.85, 0.1, 0.25, 0, 0.45, 0]
RECIPES = {"conservative": 0.12, "balanced": 0.035, "responsive": 0.01}


def moments(rows):
    if rows.shape != (1200, 15) or not np.isfinite(rows).all():
        raise ValueError("Expected 60 prompts with 20 finite candidate rows each")
    prompts = rows.reshape(60, 20, 15)
    families = prompts[:, 0, 0]
    if not np.all(prompts[:, :, 1] == np.arange(60)[:, None]) or not np.all(
        prompts[:, :, 0] == families[:, None]
    ):
        raise ValueError("Expected contiguous prompts, each from one family")
    _, groups, counts = np.unique(families, return_inverse=True, return_counts=True)
    if sorted(counts) != [7] * 4 + [8] * 4:
        raise ValueError("Unexpected training family sizes")

    # The mean of (u_i - u_j)(v_i - v_j) over all i < j equals 2/(n-1)
    # times the sum of centered products. Balance families, then prompts.
    centered = prompts[:, :, 2:] - prompts[:, :, 2:].mean(axis=1, keepdims=True)
    target = 0.5 * centered[:, :, 0] - centered[:, :, 1]
    x = centered[:, :, 2:]
    mass = 2 / ((x.shape[1] - 1) * len(counts) * counts[groups])
    weighted = (x * mass[:, None, None]).reshape(1200, -1)
    return weighted.T @ x.reshape(1200, -1), weighted.T @ target.ravel()


def fit(gram, rhs, alpha):
    matrix = gram + alpha * np.eye(len(rhs))
    beta = np.zeros_like(rhs)
    for _ in range(500):
        previous = beta.copy()
        for k, row in enumerate(matrix):
            step = (rhs[k] - row @ beta) / row[k]
            beta[k] = np.clip(beta[k] + step, LOW[k], HIGH[k])
        if np.max(np.abs(beta - previous)) < 1e-10:
            return beta.round(5).tolist()
    raise RuntimeError(f"Ridge fit did not converge for alpha={alpha}")


if __name__ == "__main__":
    gram, rhs = moments(np.loadtxt(TRAIN, delimiter=","))
    print(json.dumps({name: fit(gram, rhs, alpha) for name, alpha in RECIPES.items()}))
