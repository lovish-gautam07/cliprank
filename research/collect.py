"""Collect YouTube "Most replayed" heatmaps (and optionally audio) for ClipRank.

Usage:
    python research/collect.py VIDEO_ID_OR_URL [...]            # heatmap only
    python research/collect.py --file data/videos.txt           # one id/URL per line
    python research/collect.py --audio VIDEO_ID [...]           # heatmap + small audio file

Re-running is safe: videos already in data/heatmaps.json are skipped, and audio
already listed in data/archive.txt is not downloaded again.
"""

import argparse
import csv
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import yt_dlp

DATA = Path("data")
HEATMAPS = DATA / "heatmaps.json"
FAILURES = DATA / "failures.csv"
ARCHIVE = DATA / "archive.txt"
AUDIO_DIR = DATA / "audio"  # not committed (see .gitignore)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_heatmaps() -> dict:
    if HEATMAPS.exists():
        return json.loads(HEATMAPS.read_text())
    return {}


def save_heatmaps(heatmaps: dict) -> None:
    # Write to a temp file first so a crash never leaves a half-written JSON.
    tmp = HEATMAPS.with_suffix(".tmp")
    tmp.write_text(json.dumps(heatmaps, indent=1, sort_keys=True))
    tmp.replace(HEATMAPS)


def log_failure(video: str, stage: str, error: str) -> None:
    new_file = not FAILURES.exists()
    with FAILURES.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["video", "stage", "error", "time"])
        writer.writerow([video, stage, error.strip()[:300], now()])


def fetch_heatmap(video: str) -> dict | None:
    """Return the video's metadata and heatmap buckets, or None if it has no heatmap."""
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "retries": 5}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(video, download=False)

    heatmap = info.get("heatmap")
    if not heatmap:
        log_failure(info["id"], "heatmap", "no heatmap returned")
        return None

    return {
        "id": info["id"],
        "channel": info.get("channel"),
        "channel_id": info.get("channel_id"),
        "title": info.get("title"),
        "duration_s": info.get("duration"),
        "view_count": info.get("view_count"),
        "upload_date": info.get("upload_date"),
        "fetched_at": now(),
        # Each bucket: [start_s, end_s, value 0..1]
        "buckets": [[b["start_time"], b["end_time"], b["value"]] for b in heatmap],
    }


def download_audio(video_id: str) -> None:
    """Download a small audio-only file, rate-limited so YouTube is less likely to block us."""
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bestaudio[abr<=64]/worstaudio",
        "outtmpl": str(AUDIO_DIR / "%(id)s.%(ext)s"),
        "sleep_interval": 20,
        "max_sleep_interval": 60,
        "retries": 5,
        "download_archive": str(ARCHIVE),
        "noprogress": True,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([video_id])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="*", help="video ids or URLs")
    parser.add_argument("--file", help="text file with one video id or URL per line")
    parser.add_argument("--audio", action="store_true", help="also download the audio")
    args = parser.parse_args()

    videos = list(args.videos)
    if args.file:
        lines = Path(args.file).read_text().splitlines()
        videos += [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    if not videos:
        parser.error("give at least one video id/URL, or --file")

    DATA.mkdir(exist_ok=True)
    heatmaps = load_heatmaps()
    known_ids = set(heatmaps)

    for i, video in enumerate(videos):
        if i > 0:
            time.sleep(random.uniform(3, 8))  # be polite between metadata requests

        video_id = video.rsplit("v=", 1)[-1].rsplit("/", 1)[-1][:11]
        if video_id in known_ids:
            print(f"skip   {video_id} (heatmap already saved)")
        else:
            try:
                record = fetch_heatmap(video)
            except Exception as e:  # yt-dlp raises many error types; log them all
                log_failure(video_id, "metadata", str(e))
                print(f"FAIL   {video_id}: {e}")
                continue
            if record is None:
                print(f"none   {video_id}: no heatmap returned")
                continue
            video_id = record["id"]
            heatmaps[video_id] = record
            known_ids.add(video_id)
            save_heatmaps(heatmaps)
            print(f"saved  {video_id}: {len(record['buckets'])} buckets, "
                  f"{record['duration_s']} s, {record['channel']}")

        if args.audio:
            try:
                download_audio(video_id)
                print(f"audio  {video_id}: ok")
            except Exception as e:
                log_failure(video_id, "audio", str(e))
                print(f"FAIL   {video_id} audio: {e}")


if __name__ == "__main__":
    main()
