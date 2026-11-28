"""Per-candidate features from the transcript and the audio.

All features are rates or means (not totals), so a longer clip does not score higher just
for being longer. Sums over sentences use prefix sums, so a 60-minute video with ~10,000
candidates takes well under a second.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from cliprank.audio import SAMPLE_RATE
from cliprank.candidates import Candidate
from cliprank.transcript import Sentence

FRAME_S = 0.1  # audio energy is measured in 100 ms frames

FIRST_PERSON = {
    "i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll",
    "मैं", "मुझे", "मुझको", "मेरा", "मेरी", "मेरे", "मैंने", "हम", "हमें", "हमको", "हमारा", "हमारी", "हमारे", "हमने",
}
SECOND_PERSON = {"you", "your", "you're", "yours", "yourself", "आप", "आपको", "आपका", "आपकी", "आपके", "तुम", "तुम्हें"}
QUESTION_WORDS_HI = {"क्या", "क्यों", "कैसे", "कौन", "कब", "कहाँ", "कहां"}
HOOK_WORDS = {
    "why", "how", "secret", "never", "nobody", "mistake", "mistakes", "truth", "biggest", "worst",
    "best", "most", "actually", "imagine", "stop", "wrong", "problem", "crazy", "insane", "real",
    "क्यों", "कैसे", "सच", "गलती", "सबसे", "राज़", "राज", "असली",
}
# A clip that opens on one of these probably depends on the sentence before it.
DANGLING_STARTS = {
    "and", "but", "so", "because", "or", "also", "which", "then", "that's", "it's",
    "और", "लेकिन", "तो", "क्योंकि", "फिर", "या",
}
_TOKEN = re.compile(r"[^\w'ऀ-ॿ]+")

FEATURE_NAMES = ["hook", "energy", "energy_var", "pace", "questions", "first_person",
                 "second_person", "dangling_start", "pause_ratio", "length_fit"]


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.split(text.lower()) if t]


def rms_db_frames(samples: np.ndarray) -> np.ndarray:
    """Loudness of each 100 ms frame in dB (floor at -80 dB for silence)."""
    hop = int(FRAME_S * SAMPLE_RATE)
    n = len(samples) // hop
    if n == 0:
        return np.zeros(0)
    frames = samples[: n * hop].astype(np.float64).reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-4))


def hook_strength(sentence: Sentence) -> float:
    """How much the opening sentence sounds like a hook (question, 'you', a number, short)."""
    toks = tokens(sentence.text)
    score = 0.0
    if sentence.text.rstrip().endswith("?") or (toks and toks[0] in QUESTION_WORDS_HI):
        score += 1.0
    if any(t in SECOND_PERSON for t in toks):
        score += 0.5
    if any(ch.isdigit() for ch in sentence.text):
        score += 0.5
    if any(t in HOOK_WORDS for t in toks):
        score += 1.0
    if 3 <= len(toks) <= 12:
        score += 0.5
    return score


def _sentence_table(sentences: Sequence[Sentence]) -> dict[str, np.ndarray]:
    rows = {"words": [], "speech_s": [], "questions": [], "first": [], "second": []}
    for s in sentences:
        toks = tokens(s.text)
        rows["words"].append(len(s.words))
        rows["speech_s"].append(sum(w.end - w.start for w in s.words))
        is_q = s.text.rstrip().endswith("?") or any(t in QUESTION_WORDS_HI for t in toks)
        rows["questions"].append(1.0 if is_q else 0.0)
        rows["first"].append(sum(t in FIRST_PERSON for t in toks))
        rows["second"].append(sum(t in SECOND_PERSON for t in toks))
    # Prefix sums: total over sentences i..j is cum[j + 1] - cum[i].
    return {k: np.concatenate([[0.0], np.cumsum(v, dtype=float)]) for k, v in rows.items()}


def candidate_features(candidates: Sequence[Candidate], sentences: Sequence[Sentence],
                       rms_db: np.ndarray, target_s: float = 35.0) -> dict[str, np.ndarray]:
    """Return {feature name: array with one value per candidate}."""
    n = len(candidates)
    if n == 0:
        return {name: np.zeros(0) for name in FEATURE_NAMES}
    table = _sentence_table(sentences)
    first = np.array([c.first for c in candidates])
    last = np.array([c.last for c in candidates]) + 1
    start = np.array([c.start for c in candidates])
    end = np.array([c.end for c in candidates])
    dur = end - start

    def total(key):
        return table[key][last] - table[key][first]

    words = np.maximum(total("words"), 1.0)
    cum_db = np.concatenate([[0.0], np.cumsum(rms_db)])
    cum_db2 = np.concatenate([[0.0], np.cumsum(rms_db ** 2)])
    f0 = np.clip((start / FRAME_S).astype(int), 0, len(rms_db))
    f1 = np.clip(np.ceil(end / FRAME_S).astype(int), 0, len(rms_db))
    frames = np.maximum(f1 - f0, 1)
    mean_db = (cum_db[f1] - cum_db[f0]) / frames
    var_db = np.maximum((cum_db2[f1] - cum_db2[f0]) / frames - mean_db ** 2, 0.0)

    hook = np.array([hook_strength(sentences[i]) for i in first])
    opener = [tokens(sentences[i].text)[:1] for i in first]
    dangling = np.array([1.0 if o and o[0] in DANGLING_STARTS else 0.0 for o in opener])

    return {
        "hook": hook,
        "energy": mean_db,
        "energy_var": np.sqrt(var_db),
        "pace": total("words") / dur,
        "questions": total("questions") / (dur / 60.0),
        "first_person": total("first") / words,
        "second_person": total("second") / words,
        "dangling_start": dangling,
        "pause_ratio": np.clip(1.0 - total("speech_s") / dur, 0.0, 1.0),
        "length_fit": -np.abs(dur - target_s),
    }
