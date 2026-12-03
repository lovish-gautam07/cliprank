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

    expired = store.expire_waiting(cfg.name, (now + LEAD).isoformat(timespec="seconds"))
    if expired:
        log(f"[{cfg.name}] {expired} clip(s) got no voice note before their slot: not posted")
    if not dry_run:
        reschedule_missed(cfg, store, now, tz, log)
    upcoming = [p for p in store.scheduled(cfg.name) if p > now.isoformat(timespec="seconds")]
    free = next_slots(cfg.post_times, cfg.clips_per_day, now, set(upcoming), tz, cfg.days_ahead)
    if not free:
        log(f"[{cfg.name}] queue already full for the next {cfg.days_ahead} days")
    needed = len(free)

    stamp = now.strftime("%Y%m%d%H%M")

    def settings(top: int, exclude: list) -> pipeline.Settings:
        # Clip files are named per channel and run, so a later run on the same source video
        # never overwrites a clip that is still waiting to be uploaded.
        return pipeline.Settings(top=top, layout=cfg.layout, language=cfg.language, style=cfg.style,
                                 exclude=exclude, clip_prefix=f"{cfg.name}_{stamp}")

    def queue(video_id: str, result: dict) -> None:
        nonlocal free, needed
        base = store.used_clips(cfg.name, video_id)["max_rank"]
        run_dir = Path(result["source"]["video_path"]).parent
        for clip, slot in zip(result["clips"], free):
            store.add_post(cfg.name, video_id, base + clip["rank"], str(run_dir / clip["file"]),
                           publish.clip_title(clip, result["source"]),
                           publish.clip_description(clip, result["source"], cfg.tags, cfg.style,
                                                    commentary=cfg.commentary), slot,
                           clip.get("start"), clip.get("end"),
                           status="needs-voice" if cfg.commentary else "queued")
            write_render_note(run_dir / clip["file"], result, clip, cfg)
            summary["queued"] += 1
        summary["sources"].append(video_id)
        free = free[len(result["clips"]):]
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
                result = run_pipeline(trend.url, runs_root, settings(needed, []))
            except Exception as e:
                store.mark_source(cfg.name, trend.id, "failed", str(e), trend.title)
                log(f"[{cfg.name}] failed on {trend.id}: {e}")
                continue
            store.mark_source(cfg.name, trend.id, "used", title=trend.title,
                              duration_s=result["source"].get("duration_s"))
            queue(trend.id, result)
            if not needed:
                break

    if needed:
        reuse_long_videos(cfg, store, runs_root, run_pipeline, settings, queue, lambda: needed, log)
        if needed:
            log(f"[{cfg.name}] found clips for only {cfg.clips_per_day - needed} of {cfg.clips_per_day} slots")

    if cfg.commentary:
        waiting = sum(1 for p in store.waiting_for_voice() if p["channel"] == cfg.name)
        summary["waiting"] = waiting
        if waiting:
            log(f"[{cfg.name}] {waiting} clip(s) wait for your voice note: cliprank serve, then /voice")
    _upload_queue(cfg, store, now, dry_run, log, uploader, summary)
    return summary


def write_render_note(clip_file: Path, result: dict, clip: dict, cfg: ChannelConfig) -> None:
    """Everything needed to render this clip again with a voice-over, next to the clip file.

    clips.json is rewritten whenever the source is clipped again, so each clip keeps its own note.
    """
    import json
    note = {"source": result["source"]["video_path"], "run_dir": str(Path(result["source"]["video_path"]).parent),
            "start": clip.get("start"), "end": clip.get("end"), "title": clip.get("title", ""),
            "language": result.get("language"), "model": result.get("model"),
            "layout": cfg.layout, "style": cfg.style}
    try:
        clip_file.with_suffix(".render.json").write_text(json.dumps(note, indent=1))
    except OSError:
        pass   # the clip can still be posted; only a voice-over render would need the note


def reschedule_missed(cfg: ChannelConfig, store: Store, now: datetime, tz, log: Log) -> None:
    """Clips not uploaded before their slot (upload limit, Mac switched off) take the next free
    slots, instead of going public at once at an odd hour. New clips then fill only what is left,
    so the channel still posts clips_per_day a day."""
    late = (now + LEAD).isoformat(timespec="seconds")
    missed = [p for p in store.to_upload(cfg.name) if p["publish_at"] <= late]
    if not missed:
        return
    taken = {p for p in store.scheduled(cfg.name) if p > late}
    slots = next_slots(cfg.post_times, len(missed), now, taken, tz, cfg.days_ahead + 1)
    for post, slot in zip(missed, slots):
        store.reschedule(post["id"], slot)
    log(f"[{cfg.name}] {min(len(missed), len(slots))} clip(s) missed their slot: moved to the next free ones")


def clip_cap(duration_s: float | None, cfg: ChannelConfig) -> int:
    """Most clips one source video may give: one per minutes_per_clip, and at least a day's worth.

    A 15-min video gives one day of clips, as before; a 2-hour talk can fill several days.
    """
    if not duration_s:
        return cfg.clips_per_day
    return max(cfg.clips_per_day, int(duration_s / 60 / cfg.minutes_per_clip))


def reuse_long_videos(cfg: ChannelConfig, store: Store, runs_root: Path, run_pipeline, settings,
                      queue, needed, log: Log) -> None:
    """When no new video is left, take more clips from sources this channel already used.

    Least recently used first, so long videos take turns. Stretches already posted are left
    out (the pipeline's `exclude`), so no moment is posted twice. A video is marked exhausted
    when it reaches clip_cap or has no unused stretch left. Download and transcript are cached
    in the run folder, so this costs only ranking and rendering.
    """
    for src in store.reusable(cfg.name):
        if not needed():
            return
        vid = src["video_id"]
        used = store.used_clips(cfg.name, vid)
        if used["unknown"]:
            continue    # posts from before clip times were stored: cannot rule out repeats
        duration = src["duration_s"] or _cached_duration(runs_root, vid)
        cap = clip_cap(duration, cfg)
        if used["count"] >= cap:
            store.mark_source(cfg.name, vid, "exhausted", f"{used['count']} clips taken (cap {cap})")
            continue
        log(f"[{cfg.name}] reusing {vid} {(src['title'] or '')[:50]!r}: {used['count']} of {cap} clips taken")
        try:
            result = run_pipeline(f"https://www.youtube.com/watch?v={vid}", runs_root,
                                  settings(min(needed(), cap - used["count"]), used["intervals"]))
        except pipeline.NothingLeft:
            store.mark_source(cfg.name, vid, "exhausted", "no unused stretch left")
            log(f"[{cfg.name}] {vid}: no unused stretch left")
            continue
        except Exception as e:
            log(f"[{cfg.name}] reuse failed on {vid}: {e}")
            continue
        store.mark_source(cfg.name, vid, "used", title=src["title"] or "",
                          duration_s=result["source"].get("duration_s"))   # moves it to the back
        queue(vid, result)


def _cached_duration(runs_root: Path, video_id: str) -> float | None:
    try:
        import json
        return float(json.loads((runs_root / video_id / "meta.json").read_text())["duration_s"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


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
    done_24h = store.uploads_since(cfg.name, (now - timedelta(hours=24)).isoformat(timespec="seconds"))
    room = max(cfg.upload_limit_24h - done_24h, 0)
    if room < len(pending):
        log(f"[{cfg.name}] {done_24h} upload(s) in the last 24 h (limit {cfg.upload_limit_24h}): "
            f"{len(pending) - room} clip(s) wait for the next run")
        summary["waiting_upload"] = len(pending) - room
    if not room:
        return
    if uploader is None:
        creds = publish.credentials(cfg.name)
        uploader = lambda file, body: publish.upload(creds, file, body)
    for post in pending[:room]:
        publish_at = post["publish_at"] if cfg.privacy == "public" else None
        if publish_at and publish_at <= (now + timedelta(minutes=15)).isoformat(timespec="seconds"):
            publish_at = None   # its slot passed while it waited; publish now instead
        body = publish.video_body(post["title"], post["description"],
                                  cfg.privacy, publish_at, cfg.category_id, cfg.tags, cfg.language)
        try:
            vid = uploader(Path(post["file"]), body)
        except Exception as e:
            if "uploadLimitExceeded" in str(e):
                # The channel's own daily allowance, not this clip's fault: keep it queued (no
                # attempt used) and stop trying the rest until the next run.
                store.mark_post(post["id"], "queued", error="YouTube upload limit reached; retried next run")
                summary["waiting_upload"] = summary.get("waiting_upload", 0) + 1
                log(f"[{cfg.name}] YouTube's daily upload limit for this channel is reached: "
                    f"the remaining clips go up on the next run")
                break
            store.mark_post(post["id"], "failed", error=str(e))
            summary["failed"] += 1
            log(f"[{cfg.name}] upload failed for {Path(post['file']).name}: {e}")
            continue
        store.mark_post(post["id"], "uploaded", youtube_id=vid)
        summary["uploaded"] += 1
        when = f"goes public {post['publish_at']}" if publish_at else cfg.privacy
        log(f"[{cfg.name}] uploaded https://youtu.be/{vid} ({when}): {post['title']!r}")
