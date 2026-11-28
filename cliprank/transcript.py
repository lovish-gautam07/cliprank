"""Transcribe with faster-whisper (word timings), then split the words into sentences.

Model choice comes from the day-2 tests in LOG.md: `small` for English (S = 8.8 on CPU),
`large-v3-turbo` for everything else (Whisper small reached 57% WER on Hindi). CPU only:
the MPS backend dropped about 25 s of speech in testing.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from cliprank.audio import SAMPLE_RATE

ProgressFn = Callable[[str, float | None], None]

ENGLISH_MODEL = "small"
OTHER_MODEL = "large-v3-turbo"
SENTENCE_END = (".", "?", "!", "।", "॥", "…")
PAUSE_SPLIT_S = 1.5       # a silence this long ends a sentence even without punctuation
MAX_SENTENCE_S = 15.0     # longer sentences are split at their longest pause
COMMA_BONUS_S = 0.3       # prefer splitting after a comma when pauses are similar


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Sentence:
    words: list[Word] = field(default_factory=list)

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class Transcript:
    language: str
    model: str
    words: list[Word]
    language_prob: float = 0.0
    transcribe_s: float = 0.0

    def to_json(self) -> str:
        return json.dumps({
            "language": self.language, "language_prob": self.language_prob, "model": self.model,
            "transcribe_s": self.transcribe_s,
            "words": [[round(w.start, 3), round(w.end, 3), w.text] for w in self.words],
        }, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "Transcript":
        d = json.loads(text)
        return cls(language=d["language"], model=d["model"], language_prob=d.get("language_prob", 0.0),
                   transcribe_s=d.get("transcribe_s", 0.0),
                   words=[Word(s, e, t) for s, e, t in d["words"]])


def model_for_language(language: str) -> str:
    return ENGLISH_MODEL if language == "en" else OTHER_MODEL


def detect_language(samples: np.ndarray, model) -> tuple[str, float]:
    """Vote over three 30-second slices (25%, 50%, 75% in) so an intro jingle cannot decide it."""
    n = len(samples)
    win = 30 * SAMPLE_RATE
    votes, probs = Counter(), {}
    for frac in (0.25, 0.5, 0.75):
        start = max(0, min(int(n * frac), n - win))
        lang, prob, _ = model.detect_language(samples[start:start + win])
        votes[lang] += 1
        probs.setdefault(lang, []).append(prob)
    lang = votes.most_common(1)[0][0]
    return lang, float(np.mean(probs[lang]))


def transcribe(samples: np.ndarray, cache_dir: Path | None = None, model_name: str | None = None,
               language: str | None = None, progress: ProgressFn | None = None) -> Transcript:
    """Transcribe 16 kHz mono samples. Results are cached in cache_dir as transcript.<model>.json."""
    import ctranslate2
    from faster_whisper import WhisperModel

    ctranslate2.set_log_level(logging.ERROR)  # hides the "try device=mps" tip (MPS drops speech)
    prob = 1.0
    if model_name is None or language is None:
        small = WhisperModel(ENGLISH_MODEL, device="cpu", compute_type="int8")
        if language is None:
            language, prob = detect_language(samples, small)
        model_name = model_name or model_for_language(language)

    cache = cache_dir / f"transcript.{model_name}.json" if cache_dir else None
    if cache and cache.exists():
        return Transcript.from_json(cache.read_text())

    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    duration = len(samples) / SAMPLE_RATE
    t0 = time.perf_counter()
    segments, _ = model.transcribe(samples, language=language, word_timestamps=True)
    words = []
    for seg in segments:  # transcription runs while this generator is consumed
        for w in seg.words or []:
            text = w.word.strip()
            if text:
                words.append(Word(float(w.start), float(w.end), text))
        if progress:
            progress("transcribe", min(1.0, seg.end / duration))
    result = Transcript(language=language, model=model_name, words=words, language_prob=round(prob, 3),
                        transcribe_s=round(time.perf_counter() - t0, 1))
    if cache:
        cache.write_text(result.to_json())
    return result


def _split_long(words: list[Word], max_s: float) -> list[list[Word]]:
    """Split a run of words at its longest pause until every piece is at most max_s long."""
    if len(words) < 2 or words[-1].end - words[0].start <= max_s:
        return [words]
    gaps = [words[i + 1].start - words[i].end + (COMMA_BONUS_S if words[i].text.endswith(",") else 0.0)
            for i in range(len(words) - 1)]
    cut = int(np.argmax(gaps)) + 1
    return _split_long(words[:cut], max_s) + _split_long(words[cut:], max_s)


def split_sentences(words: list[Word], pause_s: float = PAUSE_SPLIT_S,
                    max_s: float = MAX_SENTENCE_S) -> list[Sentence]:
    """Group words into sentences: end at terminal punctuation or a long pause, cap the length."""
    groups, current = [], []
    for i, w in enumerate(words):
        current.append(w)
        next_gap = words[i + 1].start - w.end if i + 1 < len(words) else 0.0
        if w.text.endswith(SENTENCE_END) or next_gap >= pause_s:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return [Sentence(piece) for g in groups for piece in _split_long(g, max_s)]
