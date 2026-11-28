"""Scorers. Each returns one number per candidate; higher means clip it first.

- rules:    a hand-weighted sum of z-scored features. The weights below were fixed before
            any evaluation was run (see git history) and were not tuned on the eval videos.
- heatmap:  the mean YouTube "Most replayed" value over the clip (only for videos that have one).
- position: earliest first (baseline: "just clip the start").
- random:   random order (baseline).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from cliprank.candidates import Candidate

# In standard-deviation units, because every feature is z-scored within the video first.
RULE_WEIGHTS = {
    "hook": 1.0,
    "energy": 0.5,
    "energy_var": 0.5,
    "pace": 0.5,
    "questions": 0.5,
    "first_person": 0.5,
    "second_person": 0.5,
    "dangling_start": -1.0,
    "pause_ratio": -0.5,
    "length_fit": 0.25,
}


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    std = x.std()
    return np.zeros_like(x) if std < 1e-12 else (x - x.mean()) / std


def rule_scores(features: dict[str, np.ndarray], weights: dict[str, float] | None = None) -> np.ndarray:
    weights = RULE_WEIGHTS if weights is None else weights
    n = len(next(iter(features.values())))
    total = np.zeros(n)
    for name, w in weights.items():
        total += w * zscore(features[name])
    return total


def heatmap_scores(candidates: Sequence[Candidate], heatmap: Sequence[Sequence[float]]) -> np.ndarray:
    """Time-weighted mean replay value over each candidate's span."""
    buckets = np.asarray(heatmap, dtype=float)
    b0, b1, val = buckets[:, 0], buckets[:, 1], buckets[:, 2]
    out = np.zeros(len(candidates))
    for i, c in enumerate(candidates):
        overlap = np.clip(np.minimum(b1, c.end) - np.maximum(b0, c.start), 0.0, None)
        out[i] = (overlap * val).sum() / overlap.sum() if overlap.sum() > 0 else 0.0
    return out


def position_scores(candidates: Sequence[Candidate]) -> np.ndarray:
    return -np.array([c.start for c in candidates], dtype=float)


def random_scores(candidates: Sequence[Candidate], rng: np.random.Generator) -> np.ndarray:
    return rng.random(len(candidates))
