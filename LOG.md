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

## 2026-11-28 (day 3): from research scripts to a link-to-clips pipeline

- **Decision:** build the product path first (link → ranked, rendered 9:16 clips, CLI and local web page), and use the replay heatmap to *measure* the ranker. The learned ranker from the original plan can slot in later as another scorer. A creator's new upload has no heatmap, so the default ranker must work from the transcript and audio alone.
- **Layout:** pipeline code in `cliprank/`, day 1–2 scripts moved to `research/` (history kept with `git mv`).
- **yt-dlp still returns heatmaps** (2026.10.26): 100 buckets for dLe8AMGN00g, as on day 1.
- **Download:** GulR9jLZeq0 (CC BY, 8.3 min) at 1080p: 75 MB in 1 min 50 s. YouTube served AV1 in mp4; ffmpeg's dav1d decodes 20 s of it in 0.6 s, so no need to force H.264.
- **Whisper with word timings:** small on CPU, same video: 1786 words in 65.9 s, **S = 7.6** (8.8 without word timings on day 1). 126 sentences, median 3.1 s, longest 14.9 s after the 15 s split rule.
- **Whisper invents words on silence:** 5 s of digital silence gave 1 word. Real videos with music intros may get a stray caption. VAD filtering would fix it but changes the speed numbers; left for later.
- **Rule weights fixed before evaluation** (commit 5baaf75). On GulR9jLZeq0 the rule score and the mean replay value of the 952 candidates correlate at r = −0.09. That is one video, but a warning that the rules may not track replays.
- **Render:** a 20 s clip takes 14.7 s in the blur layout (boxblur is the cost) and 6.5 s in crop. Devanagari captions render correctly with Kohinoor Devanagari (conjuncts like क्या intact).
- **Heatmap scorer picks short clips:** a mean over a shorter window can sit tightly on a peak, so on Fj-INVmmILo all 3 heatmap picks were 20–22 s, and the first opens on "And also have money" (a dangling start the heatmap scorer does not see).
- **First full run:** Fj-INVmmILo (CC BY, 12.7 min), 3 clips in 7 min 45 s: download 310 s (while the eval downloads ran in parallel), transcription 109 s, render 47 s.
- **Evaluation set:** YouTube's Creative Commons search filter, 12 queries, kept if 8–60 min, at least 200k views, CC BY and with a heatmap. 25 of 25 candidates (after dropping 2 political speeches) had a heatmap. 11 are TEDx Talks, so paired differences are also bootstrapped by channel.
- **Two bugs found by the eval set** (fixed in 415f4bc):
  - **Splitter:** Whisper dropped punctuation for the second half of one 12.7-min video, and the longest-pause splitter then peeled off one word at a time (every gap was 0.0 s). Candidates went from 1,174 to 33,870 on that video and to 272,283 on another. Splits now leave at least 3 s on each side, with ties going to the middle. Counts fell back to 705 and 983.
  - **Language:** Whisper small said Welsh on all three slices of a British TEDx talk (cy 0.76 / 0.53 / 0.46, en second). Detection now averages the probabilities and uses a language outside English and Hindi only when its mean is at least 0.8. Re-transcribed as English: 68 s instead of 260 s with turbo.
- **Hindi transcription cost:** large-v3-turbo on CPU took 1364 s for a 29-min stand-up set (S = 1.28), 2510 s for wDE2iilwsB8 and 625 s for Pe2zP3D1GMU. The 21 English videos took 76–635 s with small.
- **Eval result (8271d0f):** the hand-set rules lose to random on NDCG@3 (0.091 vs 0.139, paired −0.048, 95% CI −0.086 to −0.004) and to taking the earliest clips (0.195). On Hit@3: rules 0.20, random 0.33, CI of the difference includes 0. No single feature clearly beats random. The weights stay as committed, so the result is honest. Heatmap ranking stays the default; a learned ranker needs a separate training set.
- **Decision: autopilot for clip channels** : trending = views per day on source channels approved by hand; a rights check (CC BY on YouTube, approved source, no re-upload or music titles, TED blocked because its own policy forbids clips despite the CC BY label on TEDx videos); a heatmap is required (because of the eval); uploads go up private with publishAt, so YouTube publishes and the Mac only needs to be awake for one daily run; SQLite memory for dedupe and retries; launchd job updates yt-dlp first. No paid service in the loop.
- **Trend finder, live:** the newest 6 vlogbrothers uploads ranged from 23k to 176k views/day. The two youngest (1.5 and 4.7 days old) had no heatmap yet, so the autopilot waits for them.
- **Clean timing run** (Apple M5, CPU only, nothing else running): 1PV7Hy_8fhA, 15.2 min, 5 clips in 163 s wall clock: download 18.5 s (43 MB AV1), transcription 99.8 s, rank under 0.1 s, render 44.6 s for 128.5 s of clips. Rendering was much faster than the day's first measurement (14.7 s for one 20 s clip), which ran next to the eval downloads.
- **Autopilot dry run, live:** one channel with source @vlogbrothers and 3 posting times took 271 s. It picked eOBvy1pLYNc (58k views/day, heatmap, CC BY), cut 3 clips and scheduled them for 19:00 today and 09:00 and 13:00 tomorrow (13:00 today was within the 45-min lead). Nothing was uploaded: no Google project yet.
- **Limit seen in that dry run:** the source video contains video-game footage. CC BY covers only what the uploader owns, so embedded third-party material can still be claimed. AUTOPILOT.md says to stay private for the first week and watch for claims.

## Day 4 (2 Dec 2026)

- **YouTube rate limit:** three `trends --discover` searches run in parallel (15 niches planned for 7 clip channels) got "Sign in to confirm you're not a bot" on every video lookup, and then HTTP 429. Updating yt-dlp from 2026.10.26 to 2026.11.23 did not help: the block is on the IP. Run discovery one query at a time; the autopilot already runs channels one after another with 2–5 s pauses.
- **Quota for several channels:** the current YouTube quota guide gives each Cloud project 100 `videos.insert` calls a day, so one project covers 7 channels at 3 clips a day (21 uploads). The developer policies forbid spreading one app over several projects to get more quota.
- **Finding sources for a tech channel:** of 9 channels found by the Creative Commons search for tech and AI, 4 showed standard licences on their 3 newest uploads. The CC BY ones (World Economic Forum, Royal Society, DevConf) had 100–6,000 views and no heatmap, so the heatmap rule would never clip them. WEF's own terms also say CC BY-NC-ND, like TED. Two channels from the eval set passed: The Tech Girl (CC BY, 20k–187k views) and Plainly Difficult (CC BY, 313k–445k views, heatmap on the 11- and 18-day-old videos). A good source needs both the licence and the views.
- **yt-dlp 2026.11.23** warned "n challenge solving failed" until `yt-dlp-ejs` was installed (Deno was already there); the daily job now upgrades `yt-dlp[default]` (e4444ce).
- **First real upload (the tech channel, private):** after the Google sign-in, one autopilot run (14:55 to 15:04) clipped Plainly Difficult's _OvEgQlP4v0 (41k views/day) and uploaded 3 private Shorts (23–29 s, 1080×1920). YouTube Studio showed no copyright notices on them. Google kept "Publish app" disabled until the Branding page had a home page and privacy policy link, so those pages now live on GitHub Pages.
- **Titles:** the 3 uploaded titles were first sentences cut mid-phrase ("The whole movement was caught on CCTV, which…"). Now a sentence that fits whole or up to a clause break wins over cutting a more hook-like one, and the YouTube title adds the source topic ("The whole movement was caught on CCTV | The Santiago de Compostela Derailment"). On the 11 clips saved in `runs/`, titles ending in "…" went from 7 to 3. The local Ollama model (qwen2.5-coder:7b) was tried for writing titles and gave near-identical titles for all 3 clips ("Train Derails, Derails, Derails"), so titles stay extracted.
- **First public schedule (the tech channel, 5 a day):** the private test week was skipped. One run (16:10 to 16:19) clipped zjSuCwk8f1A and scheduled 5 Shorts for 18:00, 19:30, 21:00 and 22:30 today and 16:00 tomorrow. The top heatmap pick was the video's outro ("Do you agree? Let me know in the comments below. ... Patreon and Ko-fi members"). Candidates with a call to action or sponsor read are now dropped before ranking. This happens in the pipeline only, so the evaluation's candidate set does not change. Of the 16 clips saved in `runs/`, the filter catches only that one. Titles now need at least 4 words.
