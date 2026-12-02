from datetime import datetime, timedelta, timezone

import pytest

from cliprank.channels import ChannelConfig, load_channels
from cliprank.rights import check, source_matches
from cliprank.store import Store
from cliprank.trends import age_days, discover, find_trends, trend_score

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
CID = "UC" + "a" * 22


def cfg(**kw):
    base = dict(name="talks", sources=[CID, "@goodtalks"], post_times=["09:00", "18:00"])
    return ChannelConfig(**{**base, **kw})


def info(**kw):
    base = dict(id="abcdefghijk", title="Why sleep matters", channel="Good Talks", channel_id=CID,
                uploader_url="https://www.youtube.com/@goodtalks", license="Creative Commons Attribution license (reuse allowed)",
                categories=["Education"], duration=900, view_count=200_000, live_status="not_live",
                availability="public", age_limit=0, timestamp=(NOW - timedelta(days=10)).timestamp(),
                heatmap=[{"start_time": 0, "end_time": 9, "value": 1.0}])
    return {**base, **kw}


# --- channels.toml ------------------------------------------------------------------------

def test_channels_file_loads_and_sorts_times(tmp_path):
    p = tmp_path / "channels.toml"
    p.write_text(f'[channels.talks]\nsources = ["{CID}"]\npost_times = ["18:00", "09:00"]\nprivacy = "private"\n')
    c = load_channels(p)["talks"]
    assert c.post_times == ["09:00", "18:00"] and c.clips_per_day == 2 and c.privacy == "private"


@pytest.mark.parametrize("body, msg", [
    ('sources = []\npost_times = ["09:00"]', "at least one source"),
    ('sources = ["somebody"]\npost_times = ["09:00"]', "not a UC"),
    (f'sources = ["{CID}"]\npost_times = ["9am"]', "HH:MM"),
    (f'sources = ["{CID}"]\npost_times = ["09:00"]\nprivacy = "everyone"', "privacy"),
    (f'sources = ["{CID}"]\npost_times = ["09:00"]\nstyle = "anime"', "style"),
    (f'sources = ["{CID}"]\npost_times = ["09:00"]\npost_tims = 3', "unknown setting"),
    ('sources = ["UCsT0YIqwnpJCM-mx7-gSA4Q"]\npost_times = ["09:00"]', "blocked"),
])
def test_bad_channel_settings_are_rejected(tmp_path, body, msg):
    p = tmp_path / "channels.toml"
    p.write_text("[channels.talks]\n" + body + "\n")
    with pytest.raises(ValueError, match=msg):
        load_channels(p)


def test_missing_channels_file_says_what_to_do(tmp_path):
    with pytest.raises(ValueError, match="channels.example.toml"):
        load_channels(tmp_path / "channels.toml")


# --- rights ---------------------------------------------------------------------------------

def test_cc_video_from_a_listed_source_passes():
    v = check(info(), cfg())
    assert v.ok, v.reasons


def test_source_matches_by_id_or_handle():
    assert source_matches(info(channel_id="UCother000000000000000000"), ["@goodtalks"])
    assert source_matches(info(uploader_url=None), [CID])
    assert not source_matches(info(channel_id="UCother000000000000000000", uploader_url=None), [CID])


@pytest.mark.parametrize("change, reason", [
    (dict(license=None), "not Creative Commons"),
    (dict(channel_id="UCreuploader00000000000x", uploader_url="https://www.youtube.com/@reup"), "not in sources"),
    (dict(title="David Goggins speech compilation"), "re-upload"),
    (dict(title="Song (Official Music Video)"), "re-upload"),
    (dict(categories=["Music"]), "music category"),
    (dict(live_status="is_live"), "live status"),
    (dict(age_limit=18), "age-restricted"),
    (dict(duration=120), "outside"),
    (dict(channel_id="UCsT0YIqwnpJCM-mx7-gSA4Q"), "TED's usage policy"),
])
def test_rights_check_rejects(change, reason):
    v = check(info(**change), cfg())
    assert not v.ok and any(reason in r for r in v.reasons)


# --- trends -----------------------------------------------------------------------------------

def test_age_and_score():
    assert age_days(info(), NOW) == pytest.approx(10)
    assert age_days({"upload_date": "20261119"}, NOW) == pytest.approx(10.5)
    assert age_days({}, NOW) is None
    assert trend_score(1000, 0.2) == 1000 and trend_score(1000, 10) == 100


def test_find_trends_ranks_and_filters():
    videos = {
        "fresh000001": info(id="fresh000001", view_count=50_000, timestamp=(NOW - timedelta(days=1)).timestamp()),
        "old00000001": info(id="old00000001", view_count=900_000, timestamp=(NOW - timedelta(days=400)).timestamp()),
        "steady00001": info(id="steady00001", view_count=100_000, timestamp=(NOW - timedelta(days=20)).timestamp()),
        "noheat00001": info(id="noheat00001", view_count=500_000, heatmap=None),
        "used0000001": info(id="used0000001"),
        "reup0000001": info(id="reup0000001", title="Best compilation ever"),
    }
    lister = lambda source, n: [{"id": k, "duration": 900} for k in videos] if source == CID else []
    trends = find_trends(cfg(), skip=lambda vid: vid == "used0000001", now=NOW, lister=lister,
                         extract=lambda vid: videos[vid], pause_s=(0, 0), log=lambda m: None)
    ids = [t.id for t in trends]
    assert "old00000001" not in ids and "used0000001" not in ids           # too old / already used
    assert ids[:2] == ["fresh000001", "steady00001"]                        # heatmap first, then views/day
    assert ids[2] == "noheat00001" and ids[-1] == "reup0000001"            # no heatmap, then rejected
    assert not trends[-1].verdict.ok


def test_find_trends_survives_a_broken_source():
    def lister(source, n):
        raise RuntimeError("channel gone")
    logs = []
    assert find_trends(cfg(), skip=lambda v: False, now=NOW, lister=lister, pause_s=(0, 0), log=logs.append) == []
    assert len(logs) == 2


def test_discover_groups_cc_hits_by_channel():
    hits = {"q": [{"id": "a"}, {"id": "b"}, {"id": "c"}]}
    meta = {"a": info(id="a", channel_follower_count=1000),
            "b": info(id="b", title="Talk compilation", channel_follower_count=1000),
            "c": info(id="c", license=None)}
    out = discover(["q"], searcher=lambda q, n: hits[q], extract=lambda v: meta[v], pause_s=(0, 0))
    assert len(out) == 1
    s = out[0]
    assert (s.channel_id, s.handle, s.cc_videos, s.flagged_titles) == (CID, "@goodtalks", 2, 1)


# --- store ----------------------------------------------------------------------------------

def test_store_remembers_sources_and_retries_failures(tmp_path):
    st = Store(tmp_path / "autopilot.db")
    assert not st.seen("talks", "v1")
    st.mark_source("talks", "v1", "used", title="T")
    st.mark_source("talks", "v2", "failed", reason="download 403")
    assert st.seen("talks", "v1") and not st.seen("talks", "v2") and not st.seen("other", "v1")
    st.mark_source("talks", "v2", "used")
    assert st.seen("talks", "v2")


def test_store_post_lifecycle(tmp_path):
    st = Store(tmp_path / "autopilot.db")
    a = st.add_post("talks", "v1", 1, "a.mp4", "A", "desc", "2026-11-30T03:30:00+00:00")
    b = st.add_post("talks", "v1", 2, "b.mp4", "B", "desc", "2026-11-30T12:30:00+00:00")
    assert [p["id"] for p in st.to_upload("talks")] == [a, b]
    st.mark_post(a, "uploaded", youtube_id="yt1")
    for _ in range(3):
        st.mark_post(b, "failed", error="quota")
    assert st.to_upload("talks") == []                       # b gave up after 3 attempts
    assert st.scheduled("talks") == ["2026-11-30T03:30:00+00:00", "2026-11-30T12:30:00+00:00"]
    with pytest.raises(Exception):
        st.add_post("talks", "v1", 1, "a.mp4", "A", "desc", "x")   # same clip twice
