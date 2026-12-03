# ClipRank

[![tests](https://github.com/lovish-gautam07/cliprank/actions/workflows/ci.yml/badge.svg)](https://github.com/lovish-gautam07/cliprank/actions/workflows/ci.yml) [![licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

Paste a long YouTube video (or a video file) and get its best moments back as vertical 9:16 clips with word-by-word captions, cut on your own laptop with free tools. It also comes with an evaluation that checks the picks against YouTube's own "Most replayed" data.

```bash
cliprank run "https://www.youtube.com/watch?v=Fj-INVmmILo" --top 3
```
```
The Productivity Lie  (12.7 min, en, Whisper small, scorer: heatmap, 1174 candidates)
  1. 5:37.9  20.2 s  replay 0.52  clips/clip_01.mp4  "And also have money"
  2. 1:18.8  20.4 s  replay 0.50  clips/clip_02.mp4  "It's currently at 42 days, which is significantly…"
  3. 2:19.0  22.3 s  replay 0.45  clips/clip_03.mp4  "How to maximize the efficacy of the time…"
```

**Does the ranking work?** On 25 Creative Commons videos (21 English, 4 Hindi), measured against YouTube's replay heatmaps, the hand-set rule scorer does **not** beat random picks: NDCG@3 0.091 against 0.139. So ClipRank ranks by the replay heatmap whenever YouTube has one, and the autopilot only clips videos that have one. [Evaluation](#evaluation) has the details.

Only clip videos you have the right to use: your own, a client's with permission, or Creative Commons Attribution (CC BY) videos with credit.

**Autopilot:** for clip channels, `cliprank autopilot` finds what is trending on source channels you approved, keeps only videos it may legally clip, cuts them and schedules the uploads on YouTube every day. See [AUTOPILOT.md](AUTOPILOT.md).

## How it works

```
link ──yt-dlp──▶ video + replay heatmap (if YouTube has one)
     ──ffmpeg──▶ 16 kHz audio
     ──faster-whisper──▶ words with timings      (small for English, large-v3-turbo otherwise, CPU)
     ──▶ sentences ──▶ candidate clips           (every 20–60 s run of whole sentences, intro skipped)
     ──▶ score every candidate                   (replay heatmap if present, else the rule scorer)
     ──▶ greedy pick, no two clips overlap       (top k)
     ──ffmpeg──▶ 1080×1920 clips                 (captions + title burned in, -14 LUFS, metadata stripped)
```

| Step | File | What it does |
|---|---|---|
| Fetch | `cliprank/fetch.py` | Accepts watch, youtu.be, shorts, embed and live links, or a local file. Downloads up to 1080p into `runs/<id>/` and keeps the replay heatmap, channel and licence in `meta.json`. Re-runs reuse the download. |
| Transcribe | `cliprank/transcript.py` | Detects the language by averaging Whisper's language probabilities over three 30 s slices (25%, 50%, 75% in), so an intro jingle cannot decide it. A language other than English or Hindi is used only when Whisper is at least 80% sure, because Whisper small heard a British TEDx speaker as Welsh. `--language` overrides it. Whisper `small` for English and `large-v3-turbo` for everything else, chosen from the Hindi tests in [LOG.md](LOG.md) (small had 57% WER on Hindi). Word timings on. Cached per model. |
| Sentences | `cliprank/transcript.py` | A sentence ends at `. ? !` or the Hindi danda `।`, or after a 1.5 s pause. Anything over 15 s is split at its longest pause, never leaving a piece under 3 s, so a stretch where Whisper dropped punctuation still splits into sensible pieces. |
| Candidates | `cliprank/candidates.py` | Every run of consecutive sentences lasting 20 to 60 s, so clips never start or end mid-sentence. The first 10% of the video (at least 60 s) is skipped by default, because replay curves peak in intros when people skip back. |
| Score | `cliprank/features.py`, `cliprank/score.py` | `heatmap`: the time-weighted mean replay value over the clip. `rules`: a fixed-weight sum of z-scored features (below). `--scorer auto` uses the heatmap when the video has one. |
| Pick | `cliprank/candidates.py` | Greedy non-maximum suppression: take the best, drop everything sharing a second with it, repeat. |
| Render | `cliprank/render.py`, `cliprank/reframe.py` | `smartfull` (default) fills 9:16 with a crop that follows the action: shots are found from sharp picture changes, and within a shot the window pans to where frames change most. `smart` is the same at 4:5 over a blurred copy; `blur` keeps the whole frame; `crop` fills 9:16 from the centre. Up to 3 caption words on screen, the spoken word in yellow. The title is the most hook-like of the clip's first three sentences that fits in 9 words, whole or cut at a clause break, in the speaker's own words. The YouTube title adds the source's topic: `hook | topic`. |

### The rule scorer

Used for videos without a heatmap: new uploads, small channels, your own files. Every feature is a rate or a mean, so a longer clip does not score higher just for being longer. Each feature is z-scored within the video, then:

| Feature | Weight | Meaning |
|---|---|---|
| `hook` | +1.0 | Opening sentence is a question, says "you", has a number or a hook word, is short |
| `energy` | +0.5 | Mean loudness (dB) |
| `energy_var` | +0.5 | Spread of loudness (an animated speaker) |
| `pace` | +0.5 | Words per second |
| `questions` | +0.5 | Questions per minute (`?` or Hindi question words) |
| `first_person` | +0.5 | I / my / मैं / हम ... per word (stories) |
| `second_person` | +0.5 | you / your / आप ... per word |
| `dangling_start` | −1.0 | Opens on "and / but / so / तो / लेकिन ...", which usually needs the sentence before |
| `pause_ratio` | −0.5 | Share of the clip with no speech |
| `length_fit` | +0.25 | Closeness to 35 s |

The weights were set by hand and committed (5baaf75) before any evaluation ran. They were not tuned on the evaluation videos.

## Evaluation

**Question:** without a heatmap, can rules over the transcript and audio find the moments viewers replay?

**Setup.**
- **Videos:** 25 videos from YouTube's Creative Commons filter: 8–60 min, at least 200k views, CC BY, with a heatmap. They come from 12 channels (11 videos are TEDx Talks); 21 are English and 4 Hindi. The list is in [data/eval/videos.txt](data/eval/videos.txt).
- **Picks:** for each video, every method picks 3 non-overlapping clips from the same candidates, with the intro skipped.
- **Hit@3:** did any pick overlap one of the 3 most-replayed heatmap buckets after the intro?
- **NDCG@3:** grades each pick by where its mean replay value ranks among that video's candidates.
- **Baselines:** random picks (1000 draws per video) and "earliest clips first".
- **Intervals:** 95% bootstrap intervals over videos (2000 resamples). Paired differences are also resampled by channel, so the 11 TEDx videos cannot carry the result.

| method | Hit@3 | 95% CI | NDCG@3 | 95% CI | mean clip |
|---|---|---|---|---|---|
| rules (all features) | 0.20 | 0.04 to 0.36 | 0.091 | 0.051 to 0.137 | 28.2 s |
| earliest clips first | 0.24 | 0.08 to 0.44 | 0.195 | 0.132 to 0.263 | 24.0 s |
| random (1000 draws) | 0.33 | 0.28 to 0.39 | 0.139 | 0.138 to 0.141 | 39.7 s |
| heatmap (upper bound) | 1.00 | 1.00 to 1.00 | 0.908 | 0.859 to 0.951 | 23.7 s |

| paired difference | mean | 95% CI (videos) | 95% CI (channels) |
|---|---|---|---|
| rules − random, NDCG@3 | −0.048 | −0.086 to −0.004 | −0.097 to −0.004 |
| rules − random, Hit@3 | −0.134 | −0.263 to +0.014 | −0.244 to +0.018 |
| rules − earliest, NDCG@3 | −0.104 | −0.187 to −0.024 | −0.192 to −0.019 |

**What it shows.**
- **Rules lose:** the rule scorer is worse than random on NDCG@3, and worse than simply taking the earliest clips. On Hit@3 it is also lower, though that interval includes zero.
- **No single feature is a clear win:** ranking by any one feature alone gives NDCG@3 between 0.089 and 0.194, so none clearly beats random. All 14 rows are in [data/eval/results.md](data/eval/results.md).
- **The heatmap row is not a competitor:** it is scored on the same heatmap it is judged against, so it only marks the ceiling.
- **Hit@3 favours long clips:** random picks average 39.7 s against 28.2 s for the rules, and a longer clip has more chances to overlap a peak.
- **What changes because of this:**
  - Heatmap ranking is the default whenever YouTube has a heatmap.
  - The rules remain only as a fallback for videos without one, and they are not proven.
  - The weights were set and committed (5baaf75) before this run, and they were not retuned afterwards, because tuning them on these 25 videos would only fit the test set.
  - The next step is a learned ranker, trained on a separate and larger set and validated by channel.

Reproduce with `cliprank eval-prepare` (downloads audio, about 3 hours of CPU transcription) and then `cliprank eval`.

## Install

Needs macOS or Linux, Python 3.12, ffmpeg with libass, and Deno (yt-dlp uses it to solve YouTube's JavaScript challenges). On a Mac:

```bash
brew install ffmpeg deno pipx
pipx install --python python3.12 "cliprank[all]"
cliprank run "https://www.youtube.com/watch?v=Fj-INVmmILo" --top 3
cliprank serve        # the same in a local web page: http://127.0.0.1:8000
```

`cliprank[all]` adds the web page and YouTube uploading; plain `cliprank` is the command line only.

### From source

```bash
git clone https://github.com/lovish-gautam07/cliprank && cd cliprank
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e ".[all,eval,test]"
.venv/bin/pytest -q
```

The Whisper models (about 0.5 GB for small, 1.6 GB for large-v3-turbo) download on first use.

## Use

```bash
cliprank run LINK_OR_FILE                 # 5 clips into runs/<id>/clips/, plus clips.json
cliprank run LINK --top 3 --layout crop   # centre crop instead of the smart crop
cliprank run LINK --layout smart          # 4:5 window that follows the action in each shot
cliprank run LINK --layout smartfull      # same, 9:16 full screen
cliprank serve                            # local page; /voice records commentary for waiting clips
cliprank run LINK --style cartoon         # redraw the clips as a cartoon (ffmpeg filters, no AI model)
cliprank run LINK --scorer rules          # ignore the heatmap even if there is one
cliprank run video.mp4 --min 15 --max 45  # local file, shorter clips
cliprank render runs/<id>/clips.json      # re-render after editing titles or times in clips.json
cliprank serve                            # web page on http://127.0.0.1:8000
```

`clips.json` records each clip's start, end, score, replay value, title, transcript text and features, which scorer ran, and how long each stage took.

The web page (`cliprank serve`) takes a YouTube link, shows the stage and progress, and shows a preview and download button for each clip. It listens on 127.0.0.1 only, runs one job at a time, and accepts only YouTube links (local files go through the CLI).

## Speed

These numbers come from an Apple M5 (10 cores, 16 GB) running on the CPU only, with nothing else running. The input was a 15.2-min English talk (`1PV7Hy_8fhA`, CC BY, run locally), cut into 5 clips in the blur layout:

| stage | time |
|---|---|
| download (1080p AV1, 43 MB) | 18.5 s |
| transcription (Whisper small, word timings, includes language detection) | 99.8 s |
| ranking 742 candidates by heatmap | under 0.1 s |
| rendering 5 clips (128.5 s of video, 1080×1920 H.264) | 44.6 s |
| **total, wall clock** | **163 s** |

Transcription speed on the 25 eval videos, as minutes of audio per minute of CPU time (some ran next to other jobs):
- **English (Whisper small):** 3.5× to 11.2× faster than real time, median 7.0×.
- **Hindi (large-v3-turbo):** 0.95× to 1.54×. A 29-min Hindi video therefore takes about 23 min to transcribe.

## Tests

```bash
.venv/bin/python -m pytest -q
```

129 tests. They cover:

- **Inputs:** link parsing and look-alike hosts; sentence splitting, including Hindi and unpunctuated stretches; language detection; candidate bounds and the no-overlap pick.
- **Scoring:** the features and the scorers.
- **Rendering:** caption timing and ASS escaping, plus real ffmpeg renders of a generated test video in both layouts, with and without the cartoon style.
- **Pipeline, eval and web:** the pipeline end to end with a stubbed transcript, the evaluation metrics on hand-made heatmaps, and the web API with a fake runner.
- **Autopilot:** the channel config, the rights check, trend ranking, the SQLite memory, slot scheduling across time zones, retries, dry runs, upload request bodies, upload retries and the launchd job.

No test touches the network.

## Project layout

```
cliprank/      the pipeline (fetch, transcript, candidates, features, score, render, pipeline, cli, web, evaluate)
               and the autopilot (channels, trends, rights, store, publish, autopilot, schedule)
tests/         pytest suite
research/      day 1–2 scripts: heatmap collector, Whisper speed benchmark, transcript and embedding checks
data/eval/     evaluation set: video list, heatmaps, per-video feature tables, results
LOG.md         build log with every measurement
```

## Rights and data

- Only clip videos you have the right to use: your own, a client's with permission, or ones under a licence that allows reuse. `meta.json` records the YouTube licence of every download.
- The evaluation set is 25 videos under YouTube's Creative Commons Attribution licence. It is used only for measurement, and no clips of it are published. TED's own usage policy (CC BY-NC-ND, no clips) is stricter than the label YouTube shows on TEDx videos, so the autopilot refuses TED channels.
- The autopilot clips only CC BY videos from source channels you checked yourself, credits the source and licence in every description, and logs every rejection. See [AUTOPILOT.md](AUTOPILOT.md).
- Only public metadata (replay heatmaps) and derived features are committed. Audio, video and transcripts stay on the local disk.
