# ClipRank

Ranks the 45-second windows of a long YouTube video by how likely viewers are to replay them, using YouTube's own "Most replayed" heatmap as the label. Evaluated with leave-one-channel-out cross-validation against random and position-only baselines.

**Status: week 1, data collection.** No model or results yet.

## Setup

Needs Python 3.12 (faster-whisper and LightGBM do not ship wheels for newer versions yet) and ffmpeg.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Collect data

```bash
.venv/bin/python research/collect.py VIDEO_ID [...]          # save heatmap to data/heatmaps.json
.venv/bin/python research/collect.py --audio VIDEO_ID [...]  # also download a small audio file
```

- Re-runs are safe: saved heatmaps are skipped and downloaded audio is tracked in `data/archive.txt`.
- Audio downloads wait 20 to 60 s between videos to avoid being blocked.
- Every failure (no heatmap, network error, block) is logged to `data/failures.csv`.

## Measure transcription speed

```bash
.venv/bin/python research/bench_whisper.py data/audio/VIDEO_ID.webm --model small
```

Prints S (audio seconds per second of processing) and how many videos fit in a 25-hour transcription budget.

Options: `--start` / `--seconds` to time only part of a file, `--device mps` (experimental; it dropped speech in testing, see LOG.md).

## Check transcript quality and embeddings

```bash
.venv/bin/python research/check_transcript.py data/transcripts/ID.MODEL.json data/captions/ID.hi-orig.json3
.venv/bin/python research/check_embeddings.py
```

`research/check_transcript.py` compares a Whisper transcript with YouTube's automatic captions (word and character error rates, script mix). `research/check_embeddings.py` tests whether a sentence-embedding model separates same-meaning and unrelated sentences in Hindi and English.

## Data and licensing

Only public metadata (the replay heatmap) and derived features are committed. Audio and transcripts stay on the local disk and are not redistributed.
