# Autopilot: daily clips on your clip channels

Once a day, for each clip channel in `channels.toml`, ClipRank:

1. scans the newest uploads of that channel's **source channels** and ranks them by views per day since upload;
2. keeps only videos that pass the **rights check** (below) and have a "Most replayed" heatmap;
3. cuts as many clips as there are free posting times, using the heatmap to pick the moments;
4. uploads each clip as a private video with a publish time, so YouTube makes it public at that time, with a description that credits the source and the CC BY licence;
5. remembers everything in `runs/autopilot.db`, including which stretch of its source each clip used, so no moment is posted twice and failed uploads are retried on the next run (3 attempts);
6. when no new video is left, takes more clips from long videos it already used, least recently used first. A source gives at most one clip per `minutes_per_clip` (6 by default) and at least a day's worth, so a 2-hour talk can fill four days while a 15-minute video is used once. Download and transcript are cached, so a reuse costs only ranking and rendering.

Because YouTube does the publishing, the Mac only has to be awake for the daily run, not at each posting time. Nothing here uses a paid service; it runs on your Mac with free tools and the free YouTube Data API.

## The rights check

YouTube's Creative Commons label is set by whoever uploads a video, and re-uploaders often put it on talks and podcasts they do not own. So a video is clipped only if all of these hold:

- its licence on YouTube is Creative Commons Attribution;
- it comes from a channel you listed in `sources` after checking it yourself (original creator, and the creator's own site does not contradict the label);
- the channel is not blocked: TED, TEDx Talks and TED-Ed are, because TED's own usage policy (CC BY-NC-ND) forbids clips and re-uploads even though YouTube shows a CC BY label on TEDx videos;
- the title does not look like a re-upload, music or a compilation, and the video is not in the Music category, not live, not age-restricted and 5 to 180 minutes long.

CC BY covers only what the uploader owns. If a video contains someone else's material (game footage, music, film or TV clips), those parts can still get a Content ID claim. Keep `privacy = "private"` for the first week and watch *YouTube Studio → Content* for claims before going public.

Every rejection and its reason is stored in `runs/autopilot.db`. `cliprank trends --discover "topic"` searches the Creative Commons filter and lists channels for you to check; it never adds them by itself.

Even with a clean licence, a channel made only of clips may not be accepted for YouTube monetization (YouTube's reused-content and inauthentic-content policies). The credit and change note are what CC BY asks for; they do not make the content yours.

## One-time setup (about 15 minutes)

1. **Create the clip channel** on YouTube (a new channel on your Google account works).
2. **Google Cloud project** at console.cloud.google.com (free, no card needed for this API):
   - create a project, then *APIs & Services → Library → YouTube Data API v3 → Enable*;
   - *OAuth consent screen*: user type External, fill in the app name and your email;
   - set the publishing status to **In production**. In *Testing*, Google expires the sign-in after 7 days and the autopilot stops. Google then shows an "unverified app" warning when you sign in; that is expected for your own app (*Advanced → Go to ...*);
   - *Credentials (Clients) → Create → OAuth client ID → Desktop app*, download the JSON and save it as `~/.cliprank/client_secret.json`.
3. **Config:** `cp channels.example.toml channels.toml` and edit sources, posting times and tags. Keep `privacy = "private"` for the first runs.
4. **Sign in:** `cliprank channel login talks` opens the browser; pick the clip channel. The token is stored in `~/.cliprank/tokens/` (readable only by you, never in the repo). `cliprank channel status` shows which YouTube channel each name posts to.

## Voice commentary (for channels you want to monetize)

YouTube's reused-content policy looks at the whole channel. Clips can qualify when the creator adds
something of their own, such as commentary. With `commentary = true` on a channel, its clips are cut and
scheduled as usual, but they wait (status `needs-voice`) instead of uploading:

1. after the daily run, macOS shows "N clip(s) wait for your voice";
2. run `cliprank serve` and open http://127.0.0.1:8000/voice. Each waiting clip is listed with its
   video and the words in it. Record 5-15 s of your own take, listen back, and save;
3. the clip is rendered again from its source with your voice over the start. The source sound drops
   to 18% while you speak, your words get blue captions, and the description's change note says that
   your own commentary was added. It is uploaded right away for its posting time.

"Post without a note" uploads the clip as it is; "Don't post this clip" drops it. A clip that has no
note 45 minutes before its posting time is not posted. With 5 posts a day this means about 5 short
recordings a day per channel, so consider fewer `post_times` on commentary channels.

## Use

```bash
cliprank trends talks                  # what is trending on the sources, with the rights verdict
cliprank autopilot run --dry-run       # find and cut clips, upload nothing (separate database)
cliprank autopilot run                 # do one day's work for every channel now
cliprank autopilot posts               # last 20 posts: time, status, YouTube link or error
cliprank autopilot install --at 07:30  # run every day at 07:30 (or on wake if the Mac was asleep)
cliprank autopilot status              # is the daily run installed, plus recent posts
cliprank autopilot uninstall
```

Run these from the project folder (`~/Desktop/cliprank`), with `.venv/bin/` in front or the venv activated. The log is `runs/autopilot.log`. When a run has a problem, macOS shows a notification.

## When something breaks

- **Downloads fail (403, "Sign in to confirm")**: YouTube changed something. The daily job updates yt-dlp before every run; to do it by hand:
  ```bash
  uv pip install --python .venv/bin/python --upgrade "yt-dlp[default]"
  ```
- **"n challenge solving failed" / missing formats**: yt-dlp needs a JavaScript runtime and its `yt-dlp-ejs` solver for YouTube. Install Deno (`brew install deno`) and the command above. The daily job has `/opt/homebrew/bin` on its PATH, so it finds Deno there.
- **`RefreshError` / not signed in**: the consent screen is still in Testing, or access was revoked. Fix the status, then `cliprank channel login <name>` again.
- **Uploads stay private**: older YouTube API rules lock uploads from unaudited projects to private. On 2 Dec 2026 a scheduled upload from an unaudited project did go public at its `publishAt` time, so the rule did not apply then. If uploads ever stay private, YouTube's API audit form is free.
- **`uploadLimitExceeded` / "exceeded the number of videos they may upload"**: YouTube caps uploads per channel in any 24 hours (desktop, phone and API together). The number is not published, and a new channel hit it at 10. The autopilot uploads at most `upload_limit_24h` (10) clips in 24 h. If YouTube refuses anyway, it stops, keeps the remaining clips queued without using a retry, and moves any clip that missed its slot to the next free one. `cliprank autopilot upload` uploads only what is queued.
- **`quotaExceeded`**: check *APIs & Services → YouTube Data API v3 → Quotas*. Failed uploads are retried on the next run.
