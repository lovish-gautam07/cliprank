"""One daily run per clip channel: find a trending allowed video, cut clips, schedule uploads.

Clips are uploaded right away as private videos with a publish time, and YouTube makes
them public at that time. So the Mac only needs to be awake for the daily run, not at
every posting time. Each run tops the queue up to one day of posts and never schedules
more than `days_ahead` days ahead, so running it twice (or missing a day) is harmless.
"""

from __future__ import annotations

import os
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

from cliprank import pipeline, publish
from cliprank.channels import ChannelConfig
from cliprank.store import Store
from cliprank.trends import find_trends

LEAD = timedelta(minutes=45)      # first slot at least this far in the future (upload + processing)
Log = Callable[[str], None]


def local_tz():
    """The Mac's time zone (from TZ or /etc/localtime), so post_times follow local clock time."""
    name = os.environ.get("TZ") or ""
    if not name:
        target = os.path.realpath("/etc/localtime")
        name = target.split("zoneinfo/", 1)[1] if "zoneinfo/" in target else ""
    try:
        return ZoneInfo(name) if name else datetime.now().astimezone().tzinfo
    except Exception:
        return datetime.now().astimezone().tzinfo


def next_slots(post_times: list[str], n: int, now: datetime, taken: set[str], tz,
               days_ahead: int) -> list[str]:
    """The next n free posting times (as UTC ISO strings) within days_ahead days."""
    out, earliest = [], now + LEAD
    start = now.astimezone(tz).date()
    for d in range(days_ahead + 1):
        day = start + timedelta(days=d)
        for t in post_times:
            hh, mm = map(int, t.split(":"))
            slot = datetime.combine(day, dtime(hh, mm), tzinfo=tz).astimezone(timezone.utc)
            iso = slot.isoformat(timespec="seconds")
            if slot >= earliest and iso not in taken:
                out.append(iso)
                if len(out) == n:
                    return out
    return out


def run_channel(cfg: ChannelConfig, store: Store, runs_root: Path, dry_run: bool = False,
                now: datetime | None = None, log: Log = print, find=find_trends,
                run_pipeline=pipeline.run, uploader=None) -> dict:
    """Do one day's work for one channel. Returns a summary for the log."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    tz = local_tz()
    summary = {"channel": cfg.name, "queued": 0, "uploaded": 0, "failed": 0, "rejected": 0, "sources": []}

    upcoming = [p for p in store.scheduled(cfg.name) if p > now.isoformat(timespec="seconds")]
    free = next_slots(cfg.post_times, cfg.clips_per_day, now, set(upcoming), tz, cfg.days_ahead)
    if not free:
        log(f"[{cfg.name}] queue already full for the next {cfg.days_ahead} days")
    needed = len(free)

    if needed:
        for trend in find(cfg, skip=lambda vid: store.seen(cfg.name, vid), now=now, log=log):
            if cfg.require_heatmap and not trend.has_heatmap:
                continue   # not marked: young videos get a heatmap later, so try again next run
            if not trend.verdict.ok:
                store.mark_source(cfg.name, trend.id, "rejected", "; ".join(trend.verdict.reasons), trend.title)
                summary["rejected"] += 1
                log(f"[{cfg.name}] skip {trend.id} {trend.title[:50]!r}: {'; '.join(trend.verdict.reasons)}")
                continue
            log(f"[{cfg.name}] clipping {trend.id} {trend.title[:60]!r} ({trend.score:.0f} views/day)")
            try:
                result = run_pipeline(trend.url, runs_root,
                                      pipeline.Settings(top=needed, layout=cfg.layout, language=cfg.language,
                                                        style=cfg.style))
            except Exception as e:
                store.mark_source(cfg.name, trend.id, "failed", str(e), trend.title)
                log(f"[{cfg.name}] failed on {trend.id}: {e}")
                continue
            store.mark_source(cfg.name, trend.id, "used", title=trend.title)
            summary["sources"].append(trend.id)
            run_dir = Path(result["source"]["video_path"]).parent
            for clip, slot in zip(result["clips"], free):
                store.add_post(cfg.name, trend.id, clip["rank"], str(run_dir / clip["file"]),
                               publish.clip_title(clip, result["source"]),
                               publish.clip_description(clip, result["source"], cfg.tags, cfg.style), slot)
                summary["queued"] += 1
            free = free[len(result["clips"]):]
            needed = len(free)
            if not needed:
                break
        if needed:
            log(f"[{cfg.name}] found clips for only {cfg.clips_per_day - needed} of {cfg.clips_per_day} slots")

    _upload_queue(cfg, store, now, dry_run, log, uploader, summary)
    return summary


def _upload_queue(cfg: ChannelConfig, store: Store, now: datetime, dry_run: bool, log: Log,
                  uploader, summary: dict) -> None:
    pending = store.to_upload(cfg.name)
    if not pending:
        return
    if dry_run:
        for post in pending:
            store.mark_post(post["id"], "dry-run")
            log(f"[{cfg.name}] dry run: would upload {Path(post['file']).name} for {post['publish_at']}: {post['title']!r}")
        return
    if uploader is None:
        creds = publish.credentials(cfg.name)
        uploader = lambda file, body: publish.upload(creds, file, body)
    for post in pending:
        publish_at = post["publish_at"] if cfg.privacy == "public" else None
        if publish_at and publish_at <= (now + timedelta(minutes=15)).isoformat(timespec="seconds"):
            publish_at = None   # its slot passed while it waited; publish now instead
        body = publish.video_body(post["title"], post["description"],
                                  cfg.privacy, publish_at, cfg.category_id, cfg.tags, cfg.language)
        try:
            vid = uploader(Path(post["file"]), body)
        except Exception as e:
            store.mark_post(post["id"], "failed", error=str(e))
            summary["failed"] += 1
            log(f"[{cfg.name}] upload failed for {Path(post['file']).name}: {e}")
            continue
        store.mark_post(post["id"], "uploaded", youtube_id=vid)
        summary["uploaded"] += 1
        when = f"goes public {post['publish_at']}" if publish_at else cfg.privacy
        log(f"[{cfg.name}] uploaded https://youtu.be/{vid} ({when}): {post['title']!r}")
