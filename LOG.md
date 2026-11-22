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

## 2026-11-22 (day 2): can version 1 include Hindi?

- **Test video:** sN9WCeBeaPA (Flashback Frenzy, Hindi, 22.4 min). The only reference is YouTube's automatic Hindi captions (no human captions exist), so the error rates below measure how much two speech recognisers disagree, not true accuracy.
- **Bug fixed in `check_transcript.py`:** the first version stripped punctuation with `[^\w\s]`, which also treats Devanagari vowel signs (ि, ा, ्) as punctuation and splits words. It now removes only Unicode punctuation and symbol characters.
- **Whisper small, CPU:** detects Hindi (p = 0.92) but runs at **S = 1.44** (English: 8.8; Devanagari needs many more tokens per word). **WER 57% / CER 36%** against YouTube over the full video, and the samples are garbled. Not usable for Hindi.
- **Whisper large-v3-turbo, CPU int8** (300 to 600 s): **WER 25% / CER 22%** against YouTube; small on the same 5 minutes: 53% / 32%. Part of the remaining gap is spelling style: turbo writes English loanwords in Latin letters (26% of its letters), YouTube writes them in Devanagari. The text reads correctly. Speed: **S = 0.89**.
- **large-v3-turbo on the Apple GPU (MPS, experimental):** S = 2.1 (float16 and int8 the same), but it **drops speech**: 222 words against 322 on CPU for 300 to 420 s, skipping about 25 s in one place (WER 42% against 24%). Not used.
- **Transcription time per average video (22.5 min):** English with small 2.6 min, Hindi with turbo 25 min.
  - 12 English + 4 Hindi channels: 11 h. 8 + 8: 18.6 h. All 16 Hindi: 33.7 h, over the 25 h cap.
- **Embeddings** (6 hand-written same-meaning pairs per language, a sanity check, not a benchmark):
  - all-MiniLM-L6-v2 cannot separate Hindi sentences: unrelated pairs score 0.72 against 0.85 for matching pairs (gap 0.14).
  - paraphrase-multilingual-MiniLM-L12-v2: gap 0.81 on Hindi and 0.81 on English (the English model's English gap is 0.73), partner found 6/6 in both.
  - It also outputs 384 numbers, so the `windows.parquet` layout is unchanged. **Use it for every video.**
- **Question feature:** English small wrote 26 "?" in 4,188 words; Hindi turbo wrote 1 in 789. Count "?" plus Hindi question words (क्या, क्यों, कैसे, कौन, कब, कहाँ).
- **First-person feature:** Hindi word list (मैं, मुझे, मेरा, हम, हमारा, ...) is in `check_transcript.py`, ready to move into the features code.
- **Result:** Hindi works with large-v3-turbo on CPU, run overnight. Choose the model per video from Whisper's detected language (small for English, turbo for Hindi). README caveat: transcript quality differs by language, so also report results per language.
