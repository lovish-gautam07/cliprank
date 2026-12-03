"""Autopilot memory (SQLite): which videos each channel used or rejected, and every post.

This is what makes daily runs safe to repeat: a clip is uploaded at most once, a failed upload
is retried on the next run, and every post records which stretch of its source video it used, so
a long source can give more clips on later days without repeating a moment.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    channel TEXT NOT NULL, video_id TEXT NOT NULL, status TEXT NOT NULL,
    reason TEXT, title TEXT, at TEXT NOT NULL,
    PRIMARY KEY (channel, video_id)
);
CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel TEXT NOT NULL, video_id TEXT NOT NULL, rank INTEGER NOT NULL,
    file TEXT NOT NULL, title TEXT NOT NULL, description TEXT NOT NULL,
    publish_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
    youtube_id TEXT, error TEXT, attempts INTEGER NOT NULL DEFAULT 0, at TEXT NOT NULL,
    UNIQUE (channel, video_id, rank)
);
"""
SOURCE_STATUSES = ("used", "rejected", "failed", "exhausted")   # exhausted: no good clips left
POST_STATUSES = ("queued", "uploaded", "failed", "dry-run", "needs-voice", "expired")
# needs-voice: a commentary channel's clip waiting for its voice note; expired: its slot passed first
MAX_ATTEMPTS = 3


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(self._connect()) as db, db:
            db.executescript(SCHEMA)
            # Columns added after the first release: where each clip sits in its source, and how
            # long each source is. ALTER keeps databases from earlier runs working.
            posts = {r[1] for r in db.execute("PRAGMA table_info(posts)")}
            for col in ("clip_start", "clip_end"):
                if col not in posts:
                    db.execute(f"ALTER TABLE posts ADD COLUMN {col} REAL")
            if "duration_s" not in {r[1] for r in db.execute("PRAGMA table_info(sources)")}:
                db.execute("ALTER TABLE sources ADD COLUMN duration_s REAL")
        self._backfill_clip_times()

    def _backfill_clip_times(self) -> None:
        """Posts from before clip_start existed: read their times from the run's clips.json."""
        for p in self._read("SELECT id, file FROM posts WHERE clip_start IS NULL"):
            clips_json = Path(p["file"]).parent.parent / "clips.json"
            try:
                clips = json.loads(clips_json.read_text())["clips"]
            except (OSError, ValueError, KeyError):
                continue
            match = [c for c in clips if Path(c.get("file", "")).name == Path(p["file"]).name]
            if match and "start" in match[0]:
                self._write("UPDATE posts SET clip_start=?, clip_end=? WHERE id=?",
                            (match[0]["start"], match[0]["end"], p["id"]))

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def _write(self, sql: str, args: tuple) -> int:
        with closing(self._connect()) as db, db:
            return db.execute(sql, args).lastrowid

    def _read(self, sql: str, args: tuple = ()) -> list[dict]:
        with closing(self._connect()) as db:
            return [dict(r) for r in db.execute(sql, args)]

    # --- sources ---------------------------------------------------------------------------
    def seen(self, channel: str, video_id: str) -> bool:
        """True if this channel used or rejected the video. Failed ones are retried."""
        rows = self._read("SELECT status FROM sources WHERE channel=? AND video_id=?", (channel, video_id))
        return bool(rows) and rows[0]["status"] != "failed"

    def mark_source(self, channel: str, video_id: str, status: str, reason: str = "", title: str = "",
                    duration_s: float | None = None) -> None:
        assert status in SOURCE_STATUSES
        self._write("INSERT INTO sources (channel, video_id, status, reason, title, at, duration_s) "
                    "VALUES (?,?,?,?,?,?,?) ON CONFLICT(channel, video_id) DO UPDATE "
                    "SET status=excluded.status, reason=excluded.reason, at=excluded.at, "
                    "title=COALESCE(NULLIF(excluded.title, ''), title), "
                    "duration_s=COALESCE(excluded.duration_s, duration_s)",
                    (channel, video_id, status, reason[:500], title[:200], _now(), duration_s))

    def reusable(self, channel: str) -> list[dict]:
        """Sources this channel has clipped that may still have good moments, least recently used first."""
        return self._read("SELECT video_id, title, duration_s, at FROM sources "
                          "WHERE channel=? AND status='used' ORDER BY at", (channel,))

    def used_clips(self, channel: str, video_id: str) -> dict:
        """How many clips this channel took from a source, the highest rank, and their time ranges."""
        rows = self._read("SELECT rank, clip_start, clip_end FROM posts WHERE channel=? AND video_id=?",
                          (channel, video_id))
        return {"count": len(rows), "max_rank": max((r["rank"] for r in rows), default=0),
                "intervals": [(r["clip_start"], r["clip_end"]) for r in rows if r["clip_start"] is not None],
                "unknown": any(r["clip_start"] is None for r in rows)}

    # --- posts -----------------------------------------------------------------------------
    def add_post(self, channel: str, video_id: str, rank: int, file: str, title: str,
                 description: str, publish_at: str, clip_start: float | None = None,
                 clip_end: float | None = None, status: str = "queued") -> int:
        assert status in ("queued", "needs-voice")
        return self._write("INSERT INTO posts (channel, video_id, rank, file, title, description, publish_at, "
                           "at, clip_start, clip_end, status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (channel, video_id, rank, file, title, description, publish_at, _now(),
                            clip_start, clip_end, status))

    def post(self, post_id: int) -> dict | None:
        rows = self._read("SELECT * FROM posts WHERE id=?", (post_id,))
        return rows[0] if rows else None

    def waiting_for_voice(self) -> list[dict]:
        """Every channel's clips that wait for a voice note, soonest first."""
        return self._read("SELECT * FROM posts WHERE status='needs-voice' ORDER BY publish_at")

    def release(self, post_id: int, file: str | None = None) -> None:
        """A waiting clip is ready to upload: with its voice-over file, or as it was."""
        self._write("UPDATE posts SET status='queued', file=COALESCE(?, file), at=? "
                    "WHERE id=? AND status='needs-voice'", (file, _now(), post_id))

    def expire(self, post_id: int) -> None:
        self._write("UPDATE posts SET status='expired', at=? WHERE id=? AND status='needs-voice'", (_now(), post_id))

    def expire_waiting(self, channel: str, before: str) -> int:
        """Clips still waiting for a voice note whose slot is too close or past: they are not posted."""
        with closing(self._connect()) as db, db:
            return db.execute("UPDATE posts SET status='expired', at=? WHERE channel=? AND "
                              "status='needs-voice' AND publish_at <= ?", (_now(), channel, before)).rowcount

    def to_upload(self, channel: str) -> list[dict]:
        return self._read("SELECT * FROM posts WHERE channel=? AND status IN ('queued','failed') "
                          "AND attempts < ? ORDER BY publish_at", (channel, MAX_ATTEMPTS))

    def mark_post(self, post_id: int, status: str, youtube_id: str | None = None, error: str | None = None) -> None:
        assert status in POST_STATUSES
        self._write("UPDATE posts SET status=?, youtube_id=COALESCE(?, youtube_id), error=?, "
                    "attempts=attempts + (? IN ('uploaded','failed')), at=? WHERE id=?",
                    (status, youtube_id, (error or "")[:500] or None, status, _now(), post_id))

    def uploads_since(self, channel: str, since: str) -> int:
        rows = self._read("SELECT COUNT(*) AS n FROM posts WHERE channel=? AND status='uploaded' AND at >= ?",
                          (channel, since))
        return rows[0]["n"]

    def reschedule(self, post_id: int, publish_at: str) -> None:
        self._write("UPDATE posts SET publish_at=? WHERE id=?", (publish_at, post_id))

    def scheduled(self, channel: str) -> list[str]:
        """publish_at of every post that is (or will be) on YouTube, oldest first."""
        rows = self._read("SELECT publish_at FROM posts WHERE channel=? AND status NOT IN ('dry-run', 'expired') "
                          "ORDER BY publish_at", (channel,))
        return [r["publish_at"] for r in rows]

    def posts(self, channel: str | None = None, limit: int = 50) -> list[dict]:
        if channel:
            return self._read("SELECT * FROM posts WHERE channel=? ORDER BY publish_at DESC LIMIT ?", (channel, limit))
        return self._read("SELECT * FROM posts ORDER BY publish_at DESC LIMIT ?", (limit,))
