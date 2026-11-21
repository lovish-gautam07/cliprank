# Build log

## 2026-11-21 (day 1)

- **Setup:** Python 3.12 venv via uv (3.15 is too new for the faster-whisper and LightGBM wheels). faster-whisper 1.2.1 breaks with PyAV 19 when it decodes files (`metadata_errors` argument), so `audio.py` decodes with ffmpeg and passes raw samples.
- **Heatmap check:** 3 of 5 videos from 5 channels returned a heatmap, 100 buckets each, 9.7 to 16.4 s per bucket.
  - Misses: 7tNTh6KlXXU (The Life Guide, 14M views, 2019) and X7LGPCA0Q5c (Karunesh Talwar, 2M views, 2026). Both stayed missing on retry, so view count alone does not predict a heatmap. Check one video per channel before collecting from it.
- **Intro bias is real:** Veritasium's first bucket is 0.93 and is a top-3 bucket; two of warikoo's top-3 buckets are at 39 s and 49 s. The "exclude first 10% / 60 s" rule removes both.
- **Open question for METRIC.md:** true peaks can be neighbouring buckets (warikoo: 428 s and 438 s), which is really one moment. Decide whether the 3 true peaks need a minimum gap.
- **Audio:** 3 of 3 downloaded with 20 to 60 s sleeps, 6 to 11 MB each. Two first failed with connection timeouts to googlevideo.com (not HTTP 429 or a bot check) and worked on retry. No blocking so far.
- **Whisper benchmark** (small, int8, CPU, M5 with 10 cores): 1634 s of English audio in 185.8 s, so **S = 8.8**.
  - N = min(N_downloaded, 80, floor(25 x 8.8 / 0.375) = 586) = **80**. Transcribing 80 videos takes about 80 x 1350 / 8.8 s = 3.4 h.
  - Downloads, not transcription, are the bottleneck.
- **Hindi caution:** Flashback Frenzy is in Hindi. Whisper small's Hindi quality is untested, and features like first-person rate assume English words. Decide before collecting: English-only channels for v1, or a Hindi check first.
- **Next:** choose 16 channels (4 niches x 4), check one heatmap per channel, write `data/videos.txt` (5 videos per channel, 15 to 30 min), then `collect.py --audio --file data/videos.txt` in batches.
