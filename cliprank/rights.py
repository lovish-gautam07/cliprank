"""Decide whether a video may be clipped and posted automatically.

YouTube's Creative Commons label is set by whoever uploaded the video, and re-uploaders
often put it on talks, podcasts and compilations they do not own. So the label alone is
not enough: a video passes only if it is CC BY *and* comes from a source channel you
checked and listed yourself, and it does not look like a re-upload or music.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from cliprank.channels import ChannelConfig

CC_BY = "creative commons"
# Titles that usually mean the uploader does not own the content, or that Content ID claims.
SUSPICIOUS_TITLE = re.compile(
    r"full movie|official (music )?video|lyric|trailer|\bepisode\s*\d|re-?upload|not my (video|content)"
    r"|no copyright intended|copyright free|compilation|\bAMV\b|\bslowed\b|\breverb\b",
    re.IGNORECASE)
BLOCKED_CATEGORIES = {"Music"}
# Owners whose own terms forbid clips even though YouTube shows a CC BY label on their videos.
TED_POLICY = "TED's usage policy (CC BY-NC-ND) forbids clips and re-uploads to other channels"
BLOCKED_CHANNELS = {
    "UCsT0YIqwnpJCM-mx7-gSA4Q": TED_POLICY,   # TEDx Talks
    "UCAuUUnT6oDeKwE6v1NGQxug": TED_POLICY,   # TED
    "UCsooa4yRKGN_zEE8iknghZA": TED_POLICY,   # TED-Ed
}


@dataclass
class Verdict:
    ok: bool
    reasons: list[str] = field(default_factory=list)


def source_matches(info: dict, sources: list[str]) -> bool:
    """True if the uploader is one of the listed channel ids or @handles."""
    wanted = {s.lower() for s in sources}
    ids = {str(info.get(k) or "").lower() for k in ("channel_id", "uploader_id")}
    handle = str(info.get("uploader_id") or "")
    url = str(info.get("uploader_url") or info.get("channel_url") or "")
    if "/@" in url:
        handle = "@" + url.rsplit("/@", 1)[1].split("/")[0]
    return bool(wanted & (ids | {handle.lower()}))


def check(info: dict, cfg: ChannelConfig) -> Verdict:
    reasons = []
    if info.get("channel_id") in BLOCKED_CHANNELS:
        reasons.append(BLOCKED_CHANNELS[info["channel_id"]])
    if CC_BY not in str(info.get("license") or "").lower():
        reasons.append(f"licence is {info.get('license') or 'standard YouTube'}, not Creative Commons")
    if not source_matches(info, cfg.sources):
        reasons.append(f"uploader {info.get('channel') or info.get('channel_id')} is not in sources")
    if SUSPICIOUS_TITLE.search(info.get("title") or ""):
        reasons.append("title looks like a re-upload, music or a compilation")
    if BLOCKED_CATEGORIES & set(info.get("categories") or []):
        reasons.append("music category")
    if info.get("live_status") in ("is_live", "is_upcoming", "post_live"):
        reasons.append(f"live status {info['live_status']}")
    if info.get("availability") not in (None, "public"):
        reasons.append(f"availability {info['availability']}")
    if info.get("age_limit"):
        reasons.append("age-restricted")
    minutes = (info.get("duration") or 0) / 60
    if not cfg.min_minutes <= minutes <= cfg.max_minutes:
        reasons.append(f"{minutes:.0f} min is outside {cfg.min_minutes:g}-{cfg.max_minutes:g} min")
    return Verdict(ok=not reasons, reasons=reasons)
