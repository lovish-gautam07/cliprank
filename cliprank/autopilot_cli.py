"""Handlers for `cliprank trends`, `cliprank channel` and `cliprank autopilot`."""

from __future__ import annotations

import fcntl
from datetime import datetime
from pathlib import Path

from cliprank.channels import load_channels


def dispatch(args) -> int:
    if args.cmd == "trends":
        return _trends(args)
    if args.cmd == "channel":
        return _channel(args)
    return _autopilot(args)


def _pick(channels: dict, name: str | None):
    if name is None:
        raise ValueError(f"name a channel: {', '.join(channels)}")
    if name not in channels:
        raise ValueError(f"no channel {name!r} in channels.toml (have: {', '.join(channels)})")
    return channels[name]


def _trends(args) -> int:
    from cliprank.store import Store
    from cliprank.trends import discover, find_trends
    if args.discover:
        print("Searching Creative Commons videos. Check each channel yourself before adding it to sources:\n"
              "is it the original creator, and does its own site agree with the CC BY label?\n")
        for s in discover(args.discover):
            flag = f"  {s.flagged_titles} title(s) look like re-uploads" if s.flagged_titles else ""
            print(f"{s.channel[:30]:30} {s.handle or s.channel_id:28} {s.followers or 0:>10,} subs "
                  f"{s.cc_videos:>2} CC hits{flag}\n    e.g. {s.example[:70]}")
        return 0
    cfg = _pick(load_channels(args.config), args.channel)
    store = Store(args.out / "autopilot.db")
    trends = find_trends(cfg, skip=lambda vid: store.seen(cfg.name, vid))
    if not trends:
        print("nothing new on the sources within max_age_days / min_views")
    for t in trends:
        mark = "ok  " if t.verdict.ok else "SKIP"
        heat = "heatmap" if t.has_heatmap else "no heatmap"
        print(f"{mark} {t.score:>9,.0f} views/day  {t.age_days:>5.1f} d  {heat:10}  {t.title[:55]}  {t.url}")
        for r in t.verdict.reasons:
            print(f"       - {r}")
    return 0


def _channel(args) -> int:
    from cliprank import publish
    channels = load_channels(args.config)
    if args.action == "login":
        cfg = _pick(channels, args.name)
        print("A browser window will open. Sign in and choose the YouTube channel for "
              f"'{cfg.name}'. ClipRank asks only to upload videos and read the channel name.")
        me = publish.login(cfg.name)
        print(f"'{cfg.name}' now posts to: {me['youtube_title']} ({me['youtube_channel_id']})")
        return 0
    secret = publish.client_secret_path()
    try:
        publish.check_client_secret(secret) if secret.exists() else None
        print(f"Google client file: {'OK' if secret.exists() else 'missing'} ({secret})")
    except RuntimeError as e:
        print(f"Google client file: problem: {e}")
    for name in channels:
        me = publish.signed_in_as(name)
        print(f"{name:20} " + (f"posts to {me['youtube_title']} ({me['youtube_channel_id']})" if me
                               else f"not signed in: cliprank channel login {name}"))
    return 0


def _autopilot(args) -> int:
    from cliprank import schedule
    if args.action == "install":
        path = schedule.install(Path.cwd(), args.at)
        print(f"Installed: runs every day at {args.at} (or when the Mac wakes, if it was asleep). {path}")
        return 0
    if args.action == "uninstall":
        print("Removed the daily run." if schedule.uninstall() else "No daily run was installed.")
        return 0
    if args.action == "status":
        at = schedule.installed_time()
        print(f"daily run: {'every day at ' + at if at else 'not installed (cliprank autopilot install)'}")
        args.action = "posts"
    if args.action == "posts":
        from cliprank.store import Store
        rows = Store(args.out / "autopilot.db").posts(args.names[0] if args.names else None, limit=20)
        for p in rows:
            link = f"https://youtu.be/{p['youtube_id']}" if p["youtube_id"] else (p["error"] or "")[:60]
            print(f"{p['publish_at'][:16]}  {p['channel']:12} {p['status']:9} {p['title'][:45]:45} {link}")
        if not rows:
            print("no posts yet")
        return 0
    if args.action == "upload":
        return _upload_only(args)
    return _run(args)


def _upload_only(args) -> int:
    """Upload clips already queued (e.g. after the daily upload limit), without finding new videos."""
    from datetime import datetime, timezone
    from cliprank import publish
    from cliprank.autopilot import _upload_queue, local_tz, reschedule_missed
    from cliprank.store import Store
    channels = load_channels(args.config)
    store = Store(args.out / "autopilot.db")
    now = datetime.now(timezone.utc)
    for name in args.names or list(channels):
        cfg = _pick(channels, name)
        if publish.signed_in_as(name) is None:
            continue
        reschedule_missed(cfg, store, now, local_tz(), print)
        s = {"uploaded": 0, "failed": 0}
        _upload_queue(cfg, store, now, False, print, None, s)
        print(f"[{name}] {s['uploaded']} uploaded, {s['failed']} failed, {s.get('waiting_upload', 0)} waiting")
    return 0


def _run(args) -> int:
    from cliprank.autopilot import run_channel
    from cliprank.schedule import notify
    from cliprank.store import Store

    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / "autopilot.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another autopilot run is still going; not starting a second one")
        return 1
    logfile = (args.out / "autopilot.log").open("a")

    def log(msg: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        logfile.write(line + "\n")
        logfile.flush()

    problems, waiting = [], 0
    try:
        channels = load_channels(args.config)
        names = args.names or list(channels)
        store = Store(args.out / ("autopilot.dry.db" if args.dry_run else "autopilot.db"))
        log(f"autopilot start{' (dry run)' if args.dry_run else ''}: {', '.join(names)}")
        from cliprank import publish
        for name in names:
            if not args.dry_run and publish.signed_in_as(name) is None:
                log(f"[{name}] skipped: not signed in yet (cliprank channel login {name})")
                continue
            try:
                s = run_channel(_pick(channels, name), store, args.out, dry_run=args.dry_run, log=log)
            except Exception as e:  # keep going with the other channels, but report it
                problems.append(f"{name}: {e}")
                log(f"[{name}] ERROR {e}")
                continue
            log(f"[{name}] done: {s['queued']} queued, {s['uploaded']} uploaded, "
                f"{s['failed']} failed, {s['rejected']} rejected")
            waiting += s.get("waiting", 0)
            if s["failed"]:
                problems.append(f"{name}: {s['failed']} upload(s) failed")
    except Exception as e:
        problems.append(str(e))
        log(f"ERROR {e}")
    finally:
        logfile.close()
    if waiting and not args.dry_run:
        notify("ClipRank: voice notes", f"{waiting} clip(s) wait for your voice. In Terminal: "
               "cd ~/Desktop/cliprank && .venv/bin/cliprank serve, then open 127.0.0.1:8000/voice")
    if problems:
        notify("ClipRank autopilot", f"{len(problems)} problem(s): {problems[0][:120]}. See runs/autopilot.log")
        return 1
    return 0
