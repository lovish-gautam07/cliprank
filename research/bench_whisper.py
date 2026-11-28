"""Measure how fast faster-whisper transcribes on this machine, and what dataset size that allows.

Usage:
    python research/bench_whisper.py data/audio/VIDEO_ID.webm [--model small]

S = audio seconds / transcription seconds   (S = 2 means a 20-minute video takes 10 minutes)
N = min(80, floor(25 * S / 0.375)), rounded down to a multiple of 5
    (25 h wall-clock budget, average video 22.5 min = 0.375 h, 5 videos per channel)
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

from faster_whisper import WhisperModel

from cliprank.audio import SAMPLE_RATE, load_audio

BUDGET_HOURS = 25
AVG_VIDEO_HOURS = 0.375
MAX_VIDEOS = 80


def videos_allowed(speed: float) -> int:
    n = min(MAX_VIDEOS, math.floor(BUDGET_HOURS * speed / AVG_VIDEO_HOURS))
    return n - n % 5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model", default="small")
    parser.add_argument("--device", default="cpu", help="cpu, or mps (experimental) on Apple Silicon")
    parser.add_argument("--compute-type", default="int8", help="int8 for cpu; try float16 for mps")
    parser.add_argument("--start", type=float, default=0, help="only transcribe from this second")
    parser.add_argument("--seconds", type=float, help="only transcribe this many seconds")
    args = parser.parse_args()

    t0 = time.perf_counter()
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    samples = load_audio(args.audio)  # decoding is timed too: the real pipeline pays for it
    first = int(args.start * SAMPLE_RATE)
    last = None if args.seconds is None else first + int(args.seconds * SAMPLE_RATE)
    samples = samples[first:last]
    segments, info = model.transcribe(samples)
    segments = list(segments)  # transcription actually runs while this generator is consumed
    transcribe_s = time.perf_counter() - t0

    speed = info.duration / transcribe_s
    result = {
        "audio": args.audio,
        "model": args.model,
        "device": args.device,
        "compute_type": args.compute_type,
        "cpu_count": os.cpu_count(),
        "language": info.language,
        "language_prob": round(info.language_probability, 3),
        "audio_s": round(info.duration, 1),
        "model_load_s": round(load_s, 1),
        "transcribe_s": round(transcribe_s, 1),
        "S": round(speed, 2),
        "N_cap_from_budget": videos_allowed(speed),
        "segments": len(segments),
        "words": sum(len(s.text.split()) for s in segments),
    }
    print(json.dumps(result, indent=1))
    stem = Path(args.audio).stem
    if args.start or args.seconds:
        stem += f".{int(args.start)}s-{int(args.start + info.duration)}s"
    bench = Path("data/bench") / f"{stem}.{args.model}.{args.device}-{args.compute_type}.json"
    bench.parent.mkdir(parents=True, exist_ok=True)
    bench.write_text(json.dumps(result, indent=1) + "\n")

    # Keep the transcript for later feature work (data/transcripts is not committed).
    out = Path("data/transcripts") / f"{stem}.{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        [{"start": args.start + s.start, "end": args.start + s.end, "text": s.text} for s in segments],
        ensure_ascii=False))


if __name__ == "__main__":
    main()
