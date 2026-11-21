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
.venv/bin/python collect.py VIDEO_ID [...]          # save heatmap to data/heatmaps.json
.venv/bin/python collect.py --audio VIDEO_ID [...]  # also download a small audio file
```

- Re-runs are safe: saved heatmaps are skipped and downloaded audio is tracked in `data/archive.txt`.
- Audio downloads wait 20 to 60 s between videos to avoid being blocked.
- Every failure (no heatmap, network error, block) is logged to `data/failures.csv`.

## Measure transcription speed

```bash
.venv/bin/python bench_whisper.py data/audio/VIDEO_ID.webm --model small
```

Prints S (audio seconds per second of processing) and how many videos fit in a 25-hour transcription budget.

## Data and licensing

Only public metadata (the replay heatmap) and derived features are committed. Audio and transcripts stay on the local disk and are not redistributed.
