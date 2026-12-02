"""Candidate clips (runs of whole sentences) and the greedy non-overlapping pick.

Every scorer, baseline and the heatmap oracle share these two functions, so the evaluation
compares scorers on exactly the same candidates with exactly the same selection rule.
"""

from __future__ import annotations

import re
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


# Calls to action and sponsor reads. Out of context they are useless as a clip, yet the replay
# heatmap can rank an outro high (the tech channel's first public run picked "Do you agree? Let me know
# in the comments below. ... my YouTube, Patreon and Ko-fi members").
PROMO = re.compile(
    r"\b(?:subscribe|subscribed|patreon|ko-?fi|sponsor(?:ed|s)?|brought to you by|"
    r"let me know in the comments|in the comments below|comment below|"
    r"notification bell|hit the bell|bell icon|channel members|wouldn't have been possible|"
    r"thanks? (?:you )?for watching|see you (?:in the )?next (?:one|video|time)|"
    r"links? (?:is |are )?in the description|use (?:the )?code|promo code)\b"
    r"|सब्सक्राइब|बेल आइकन|कमेंट करके", re.I)


def drop_promo(candidates: Sequence[Candidate], sentences: Sequence[Sentence]) -> list[Candidate]:
    """Leave out candidates that contain a call to action or a sponsor read.

    Kept apart from make_candidates so the evaluation's candidate set stays as it was.
    """
    promo = {i for i, s in enumerate(sentences) if PROMO.search(s.text)}
    return [c for c in candidates if not any(i in promo for i in range(c.first, c.last + 1))]


def drop_used(candidates: Sequence[Candidate], used: Sequence[Sequence[float]],
              margin: float = 1.0) -> list[Candidate]:
    """Leave out candidates that touch a stretch already posted (start, end in seconds)."""
    return [c for c in candidates if not any(c.start < e + margin and c.end > b - margin for b, e in used)]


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
