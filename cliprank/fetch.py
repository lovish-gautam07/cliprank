"""Get the source video: download a YouTube link with yt-dlp, or use a local file.

Every run lives in its own folder (runs/<id>/). A second run on the same video reuses
the downloaded file and meta.json instead of downloading again.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

ProgressFn = Callable[[str, float | None], None]

_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
                  "youtu.be", "www.youtu.be", "youtube-nocookie.com", "www.youtube-nocookie.com"}


@dataclass
class Source:
    id: str
    video_path: str
    title: str
    duration_s: float
    url: str | None = None
    channel: str | None = None
    license: str | None = None
    # Each bucket: [start_s, end_s, replay value 0..1]; None when YouTube has no heatmap.
    heatmap: list[list[float]] | None = None


def parse_youtube_id(text: str) -> str | None:
    """Return the 11-character video id from a YouTube URL or a bare id, else None."""
    text = text.strip()
    if _ID.match(text):
        return text
    url = urlparse(text if "://" in text else "https://" + text)
    host = (url.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        return None
    if host.endswith("youtu.be"):
        candidate = url.path.lstrip("/").split("/")[0]
    elif url.path == "/watch":
        candidate = parse_qs(url.query).get("v", [""])[0]
    else:
        parts = url.path.strip("/").split("/")
        candidate = parts[1] if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live", "v"} else ""
    return candidate if _ID.match(candidate) else None


def slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return slug[:max_len].strip("-") or "video"


def probe_duration(path: str | Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def _save(source: Source, run_dir: Path) -> Source:
    (run_dir / "meta.json").write_text(json.dumps(asdict(source), indent=1, ensure_ascii=False))
    return source


def _load(run_dir: Path) -> Source | None:
    meta = run_dir / "meta.json"
    if not meta.exists():
        return None
    source = Source(**json.loads(meta.read_text()))
    return source if Path(source.video_path).exists() else None


def fetch(source: str, runs_root: Path, max_height: int = 1080,
          progress: ProgressFn | None = None) -> tuple[Source, Path]:
    """Return the Source and its run folder. `source` is a local file path or a YouTube link/id."""
    path = Path(source).expanduser()
    if path.is_file():
        run_dir = runs_root / f"local-{slugify(path.stem)}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return _save(Source(id=run_dir.name, video_path=str(path.resolve()), title=path.stem,
                            duration_s=probe_duration(path)), run_dir), run_dir

    video_id = parse_youtube_id(source)
    if video_id is None:
        raise ValueError(f"not a local file or a YouTube link: {source!r}")
    run_dir = runs_root / video_id
    run_dir.mkdir(parents=True, exist_ok=True)
    cached = _load(run_dir)
    if cached is not None:
        return cached, run_dir
    return _save(_download(video_id, run_dir, max_height, progress), run_dir), run_dir


def _download(video_id: str, run_dir: Path, max_height: int, progress: ProgressFn | None) -> Source:
    import yt_dlp  # imported here so local-file runs and tests do not need it

    def hook(d: dict) -> None:
        if progress and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            progress("download", d["downloaded_bytes"] / total if total else None)

    h = max_height
    opts = {
        # Prefer mp4/m4a so the merge is a copy, not a re-encode.
        "format": (f"bv*[height<={h}][ext=mp4]+ba[ext=m4a]/b[height<={h}][ext=mp4]/"
                   f"bv*[height<={h}]+ba/b[height<={h}]/b"),
        "merge_output_format": "mp4",
        "outtmpl": str(run_dir / "source.%(ext)s"),
        "retries": 5,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [hook],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
        video_path = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
    if not video_path.exists():  # merged formats can end with another extension
        video_path = next(run_dir.glob("source.*"))

    heatmap = info.get("heatmap")
    return Source(
        id=video_id,
        video_path=str(video_path.resolve()),
        title=info.get("title") or video_id,
        duration_s=float(info.get("duration") or probe_duration(video_path)),
        url=info.get("webpage_url"),
        channel=info.get("channel"),
        license=info.get("license"),
        heatmap=[[b["start_time"], b["end_time"], b["value"]] for b in heatmap] if heatmap else None,
    )
