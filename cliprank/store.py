"""Autopilot memory (SQLite): which videos each channel used or rejected, and every post.

This is what makes daily runs safe to repeat: a source video is clipped at most once per
channel, a clip is uploaded at most once, and a failed upload is retried on the next run.
"""

from __future__ import annotations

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
SOURCE_STATUSES = ("used", "rejected", "failed")
POST_STATUSES = ("queued", "uploaded", "failed", "dry-run")
MAX_ATTEMPTS = 3


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)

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

    def mark_source(self, channel: str, video_id: str, status: str, reason: str = "", title: str = "") -> None:
        assert status in SOURCE_STATUSES
        self._write("INSERT INTO sources VALUES (?,?,?,?,?,?) ON CONFLICT(channel, video_id) DO UPDATE "
                    "SET status=excluded.status, reason=excluded.reason, at=excluded.at",
                    (channel, video_id, status, reason[:500], title[:200], _now()))

    # --- posts -----------------------------------------------------------------------------
    def add_post(self, channel: str, video_id: str, rank: int, file: str, title: str,
                 description: str, publish_at: str) -> int:
        return self._write("INSERT INTO posts (channel, video_id, rank, file, title, description, publish_at, at) "
                           "VALUES (?,?,?,?,?,?,?,?)",
                           (channel, video_id, rank, file, title, description, publish_at, _now()))

    def to_upload(self, channel: str) -> list[dict]:
        return self._read("SELECT * FROM posts WHERE channel=? AND status IN ('queued','failed') "
                          "AND attempts < ? ORDER BY publish_at", (channel, MAX_ATTEMPTS))

    def mark_post(self, post_id: int, status: str, youtube_id: str | None = None, error: str | None = None) -> None:
        assert status in POST_STATUSES
        self._write("UPDATE posts SET status=?, youtube_id=COALESCE(?, youtube_id), error=?, "
                    "attempts=attempts + (? IN ('uploaded','failed')), at=? WHERE id=?",
                    (status, youtube_id, (error or "")[:500] or None, status, _now(), post_id))

    def scheduled(self, channel: str) -> list[str]:
        """publish_at of every post that is (or will be) on YouTube, oldest first."""
        rows = self._read("SELECT publish_at FROM posts WHERE channel=? AND status != 'dry-run' "
                          "ORDER BY publish_at", (channel,))
        return [r["publish_at"] for r in rows]

    def posts(self, channel: str | None = None, limit: int = 50) -> list[dict]:
        if channel:
            return self._read("SELECT * FROM posts WHERE channel=? ORDER BY publish_at DESC LIMIT ?", (channel, limit))
        return self._read("SELECT * FROM posts ORDER BY publish_at DESC LIMIT ?", (limit,))
