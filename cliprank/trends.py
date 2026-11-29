"""Find what is trending on the source channels: recent uploads gaining views fastest.

Trend score = views per day since upload. Only the source channels you listed are
scanned; `discover` searches YouTube's Creative Commons filter to suggest new ones, but
never adds them by itself.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable

from cliprank.channels import ChannelConfig
from cliprank.rights import SUSPICIOUS_TITLE, Verdict, check

CC_FILTER = "EgIwAQ%3D%3D"   # YouTube search filter: Creative Commons
YDL_QUIET = {"quiet": True, "no_warnings": True, "retries": 3, "socket_timeout": 30}

Lister = Callable[[str, int], list[dict]]
Extractor = Callable[[str], dict]


@dataclass
class Trend:
    id: str
    title: str
    channel: str
    views: int
    age_days: float
    score: float              # views per day
    duration_s: float
    has_heatmap: bool
    verdict: Verdict

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.id}"


def uploads_url(source: str) -> str:
    if source.startswith("@"):
        return f"https://www.youtube.com/{source}/videos"
    return f"https://www.youtube.com/channel/{source}/videos"


def list_uploads(source: str, limit: int) -> list[dict]:
    """Newest uploads of a channel, without opening each video (fast, one request)."""
    import yt_dlp
    opts = {**YDL_QUIET, "extract_flat": "in_playlist", "playlistend": limit}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(uploads_url(source), download=False)
    return [e for e in info.get("entries") or [] if e and e.get("id")]


def video_info(video_id: str) -> dict:
    import yt_dlp
    with yt_dlp.YoutubeDL({**YDL_QUIET, "skip_download": True}) as ydl:
        return ydl.extract_info(video_id, download=False)


def age_days(info: dict, now: datetime) -> float | None:
    if info.get("timestamp"):
        uploaded = datetime.fromtimestamp(info["timestamp"], timezone.utc)
    elif info.get("upload_date"):
        uploaded = datetime.strptime(info["upload_date"], "%Y%m%d").replace(tzinfo=timezone.utc)
    else:
        return None
    return max((now - uploaded).total_seconds() / 86400, 0.0)


def trend_score(views: int, days: float) -> float:
    return views / max(days, 1.0)


def find_trends(cfg: ChannelConfig, skip: Callable[[str], bool], now: datetime | None = None,
                per_source: int = 15, lister: Lister = list_uploads, extract: Extractor = video_info,
                pause_s: tuple[float, float] = (2.0, 5.0), log: Callable[[str], None] = print) -> list[Trend]:
    """Scan each source channel's newest uploads; return them best-first with a rights verdict.

    skip(video_id) returns True for videos this channel already used or rejected.
    """
    now = now or datetime.now(timezone.utc)
    out = []
    for source in cfg.sources:
        try:
            entries = lister(source, per_source)
        except Exception as e:  # one broken source must not stop the others
            log(f"skip source {source}: {e}")
            continue
        for entry in entries:
            vid = entry["id"]
            dur = entry.get("duration")
            if skip(vid) or (dur and not cfg.min_minutes * 60 <= dur <= cfg.max_minutes * 60):
                continue
            if entry.get("view_count") is not None and entry["view_count"] < cfg.min_views:
                continue
            if pause_s[1]:
                time.sleep(random.uniform(*pause_s))
            try:
                info = extract(vid)
            except Exception as e:
                log(f"skip {vid}: {e}")
                continue
            days = age_days(info, now)
            views = info.get("view_count") or 0
            if days is None or days > cfg.max_age_days or views < cfg.min_views:
                continue
            out.append(Trend(id=vid, title=info.get("title") or "", channel=info.get("channel") or source,
                             views=views, age_days=round(days, 1), score=round(trend_score(views, days), 1),
                             duration_s=info.get("duration") or 0, has_heatmap=bool(info.get("heatmap")),
                             verdict=check(info, cfg)))
    # Videos with a replay heatmap first (it finds the moments people rewatch), then by score.
    return sorted(out, key=lambda t: (not t.verdict.ok, not t.has_heatmap, -t.score))


@dataclass
class SourceSuggestion:
    channel: str
    channel_id: str
    handle: str | None
    followers: int | None
    cc_videos: int
    total_views: int
    flagged_titles: int
    example: str


def discover(queries: Iterable[str], per_query: int = 15, extract: Extractor = video_info,
             searcher: Callable[[str, int], list[dict]] | None = None,
             pause_s: tuple[float, float] = (2.0, 5.0)) -> list[SourceSuggestion]:
    """Search the Creative Commons filter and group the hits by channel, for you to check."""
    searcher = searcher or _search_cc
    by_channel: dict[str, SourceSuggestion] = {}
    for q in queries:
        for entry in searcher(q, per_query):
            if pause_s[1]:
                time.sleep(random.uniform(*pause_s))
            try:
                info = extract(entry["id"])
            except Exception:
                continue
            if "creative commons" not in str(info.get("license") or "").lower():
                continue
            cid = info.get("channel_id") or ""
            url = str(info.get("uploader_url") or "")
            s = by_channel.setdefault(cid, SourceSuggestion(
                channel=info.get("channel") or cid, channel_id=cid,
                handle="@" + url.rsplit("/@", 1)[1] if "/@" in url else None,
                followers=info.get("channel_follower_count"), cc_videos=0, total_views=0,
                flagged_titles=0, example=info.get("title") or ""))
            s.cc_videos += 1
            s.total_views += info.get("view_count") or 0
            s.flagged_titles += bool(SUSPICIOUS_TITLE.search(info.get("title") or ""))
    return sorted(by_channel.values(), key=lambda s: -(s.followers or 0))


def _search_cc(query: str, limit: int) -> list[dict]:
    import yt_dlp
    from urllib.parse import quote_plus
    url = f"https://www.youtube.com/results?search_query={quote_plus(query)}&sp={CC_FILTER}"
    with yt_dlp.YoutubeDL({**YDL_QUIET, "extract_flat": "in_playlist", "playlistend": limit}) as ydl:
        info = ydl.extract_info(url, download=False)
    return [e for e in info.get("entries") or [] if e and e.get("id")]
