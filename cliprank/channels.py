"""Clip channel settings, read from channels.toml (see channels.example.toml).

Each [channels.<name>] table describes one YouTube channel that ClipRank posts to: which
source channels it may clip, how many clips a day, when they go live, and the layout.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from cliprank.render import LAYOUTS, STYLES

_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
PRIVACY = ("public", "unlisted", "private")


@dataclass
class ChannelConfig:
    name: str
    sources: list[str]                       # YouTube channel ids (UC...) or @handles you checked
    post_times: list[str]                    # local "HH:MM" times; one clip per time per day
    language: str | None = None              # None = detect per video
    max_age_days: int = 90                   # only videos uploaded within this many days
    min_views: int = 10_000
    min_minutes: float = 5.0
    max_minutes: float = 180.0
    layout: str = "smartfull"                # 9:16 crop that follows the action (reframe.py)
    style: str = "none"                      # "cartoon": redraw clips with the cartoon filter
    commentary: bool = False                 # clips wait for your voice note (cliprank serve -> /voice)
    upload_limit_24h: int = 10               # YouTube's per-channel cap (not published; a new channel hit it at 10)
    require_heatmap: bool = True             # the eval: without one, the rule scorer is no better than random
    privacy: str = "public"                  # "private" while testing
    days_ahead: int = 2                      # never schedule further ahead than this
    minutes_per_clip: float = 6.0            # a source gives at most one clip per 6 min (and at least a day's worth)
    category_id: str = "22"                  # YouTube category: 22 People & Blogs, 27 Education
    tags: list[str] = field(default_factory=list)
    search: list[str] = field(default_factory=list)   # queries for `cliprank trends --discover`

    @property
    def clips_per_day(self) -> int:
        return len(self.post_times)


def _validate(cfg: ChannelConfig) -> ChannelConfig:
    if not _NAME.match(cfg.name):
        raise ValueError(f"channel name {cfg.name!r}: use lowercase letters, digits, - or _")
    if not cfg.sources:
        raise ValueError(f"channel {cfg.name}: list at least one source channel in sources")
    from cliprank.rights import BLOCKED_CHANNELS
    for s in cfg.sources:
        if s in BLOCKED_CHANNELS:
            raise ValueError(f"channel {cfg.name}: source {s} is blocked: {BLOCKED_CHANNELS[s]}")
        if not (s.startswith("@") or re.match(r"^UC[A-Za-z0-9_-]{22}$", s)):
            raise ValueError(f"channel {cfg.name}: source {s!r} is not a UC... id or an @handle")
    if not cfg.post_times or not all(_TIME.match(t) for t in cfg.post_times):
        raise ValueError(f"channel {cfg.name}: post_times must be a list of \"HH:MM\" times")
    if cfg.layout not in LAYOUTS:
        raise ValueError(f"channel {cfg.name}: layout must be one of {', '.join(LAYOUTS)}")
    if cfg.style not in STYLES:
        raise ValueError(f"channel {cfg.name}: style must be one of {', '.join(STYLES)}")
    if cfg.minutes_per_clip <= 0:
        raise ValueError(f"channel {cfg.name}: minutes_per_clip must be more than 0")
    if cfg.privacy not in PRIVACY:
        raise ValueError(f"channel {cfg.name}: privacy must be one of {', '.join(PRIVACY)}")
    cfg.post_times = sorted(set(cfg.post_times))
    return cfg


def load_channels(path: Path) -> dict[str, ChannelConfig]:
    if not path.exists():
        raise ValueError(f"{path} not found: copy channels.example.toml to {path.name} and edit it")
    data = tomllib.loads(path.read_text())
    known = set(ChannelConfig.__dataclass_fields__) - {"name"}
    out = {}
    for name, table in data.get("channels", {}).items():
        unknown = set(table) - known
        if unknown:
            raise ValueError(f"channel {name}: unknown setting(s) {', '.join(sorted(unknown))}")
        out[name] = _validate(ChannelConfig(name=name, **table))
    if not out:
        raise ValueError(f"{path} has no [channels.<name>] tables")
    return out
