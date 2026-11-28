"""Candidate clips (runs of whole sentences) and the greedy non-overlapping pick.

Every scorer, baseline and the heatmap oracle share these two functions, so the evaluation
compares scorers on exactly the same candidates with exactly the same selection rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from cliprank.transcript import Sentence

MIN_CLIP_S = 20.0
MAX_CLIP_S = 60.0


@dataclass
class Candidate:
    start: float   # start of the first word
    end: float     # end of the last word
    first: int     # index of the first sentence
    last: int      # index of the last sentence (inclusive)

    @property
    def duration(self) -> float:
        return self.end - self.start


def intro_cutoff(duration_s: float, frac: float = 0.10, min_s: float = 60.0) -> float:
    """Seconds at the start that are left out: the first 10% of the video, and at least 60 s.

    Replay heatmaps peak in the intro because people skip back to it (LOG.md, day 1), so the
    evaluation ignores that region. The pipeline uses the same rule by default.
    """
    return min(max(frac * duration_s, min_s), 0.5 * duration_s)


def make_candidates(sentences: Sequence[Sentence], min_s: float = MIN_CLIP_S,
                    max_s: float = MAX_CLIP_S, skip_before: float = 0.0) -> list[Candidate]:
    """Every run of consecutive sentences lasting min_s to max_s that starts after skip_before."""
    out = []
    for i, first in enumerate(sentences):
        if first.start < skip_before:
            continue
        for j in range(i, len(sentences)):
            duration = sentences[j].end - first.start
            if duration > max_s:
                break
            if duration >= min_s:
                out.append(Candidate(first.start, sentences[j].end, i, j))
    return out


def overlaps(a: Candidate, b: Candidate) -> bool:
    return a.start < b.end and b.start < a.end


def pick_top(candidates: Sequence[Candidate], scores: Sequence[float], k: int) -> list[int]:
    """Greedy non-maximum suppression: best score first, skip anything overlapping a pick.

    Returns indices into `candidates`, best first. Ties keep the earlier candidate.
    """
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    chosen: list[int] = []
    for idx in order:
        if len(chosen) == k:
            break
        if not any(overlaps(candidates[idx], candidates[c]) for c in chosen):
            chosen.append(int(idx))
    return chosen
