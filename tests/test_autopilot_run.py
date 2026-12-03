from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from cliprank import autopilot, publish
from cliprank.autopilot import next_slots, run_channel
from cliprank.channels import ChannelConfig
from cliprank.rights import Verdict
from cliprank.store import Store
from cliprank.trends import Trend

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 11, 29, 6, 0, tzinfo=timezone.utc)           # 11:30 in India
SOURCE = {"id": "src00000001", "title": "The Productivity Lie", "channel": "vlogbrothers",
          "url": "https://www.youtube.com/watch?v=src00000001"}


@pytest.fixture(autouse=True)
def india(monkeypatch):
    monkeypatch.setattr(autopilot, "local_tz", lambda: IST)


def cfg(**kw):
    base = dict(name="talks", sources=["@vlogbrothers"], post_times=["09:00", "13:00", "19:00"])
    return ChannelConfig(**{**base, **kw})


def trend(vid, ok=True, heat=True):
    return Trend(id=vid, title=f"Video {vid}", channel="vlogbrothers", views=100_000, age_days=3,
                 score=33_000, duration_s=900, has_heatmap=heat,
                 verdict=Verdict(ok, [] if ok else ["licence is standard YouTube, not Creative Commons"]))


def fake_finder(*trends):
    return lambda cfg, skip, now, log: [t for t in trends if not skip(t.id)]


def fake_pipeline(tmp_path, n_clips=None, fail=()):
    calls = []

    def run(url, runs_root, settings):
        vid = url.rsplit("=", 1)[1]
        calls.append((vid, settings.top))
        if vid in fail:
            raise RuntimeError("HTTP Error 403")
        run_dir = tmp_path / vid
        clips = [{"rank": r, "file": f"clips/clip_{r:02d}.mp4", "title": f"Moment {r}", "text": "Some words."}
                 for r in range(1, (n_clips or settings.top) + 1)]
        return {"source": {**SOURCE, "id": vid, "video_path": str(run_dir / "source.mp4")}, "clips": clips}
    run.calls = calls
    return run


class FakeUploader:
    def __init__(self, fail_names=()):
        self.bodies, self.fail_names = [], set(fail_names)

    def __call__(self, file, body):
        if file.name in self.fail_names:
            raise RuntimeError("quotaExceeded")
        self.bodies.append(body)
        return f"yt{len(self.bodies):09d}"


def test_next_slots_skip_past_and_taken_times():
    # 11:30 IST now: 13:00 and 19:00 today are free, then 09:00 tomorrow (13:00 tomorrow is taken).
    taken = {"2026-11-30T07:30:00+00:00"}
    slots = next_slots(["09:00", "13:00", "19:00"], 4, NOW, taken, IST, days_ahead=2)
    assert slots == ["2026-11-29T07:30:00+00:00", "2026-11-29T13:30:00+00:00",
                     "2026-11-30T03:30:00+00:00", "2026-11-30T13:30:00+00:00"]


def test_next_slots_respects_the_lead_time():
    just_before = datetime(2026, 11, 29, 7, 0, tzinfo=timezone.utc)    # 12:30 IST, 13:00 is too close
    assert next_slots(["13:00"], 1, just_before, set(), IST, 1) == ["2026-11-30T07:30:00+00:00"]


def test_a_day_is_queued_scheduled_and_uploaded(tmp_path):
    store, up, pipe = Store(tmp_path / "a.db"), FakeUploader(), fake_pipeline(tmp_path)
    s = run_channel(cfg(), store, tmp_path, now=NOW, log=lambda m: None,
                    find=fake_finder(trend("v1")), run_pipeline=pipe, uploader=up)
    assert s["queued"] == 3 and s["uploaded"] == 3 and pipe.calls == [("v1", 3)]
    statuses = [b["status"] for b in up.bodies]
    assert all(st["privacyStatus"] == "private" for st in statuses)      # private until publishAt
    assert [st["publishAt"] for st in statuses] == ["2026-11-29T07:30:00+00:00", "2026-11-29T13:30:00+00:00",
                                                    "2026-11-30T03:30:00+00:00"]
    assert "Creative Commons" in up.bodies[0]["snippet"]["description"]
    assert store.seen("talks", "v1")


def test_second_run_the_same_day_tops_up_without_reusing(tmp_path):
    store, up = Store(tmp_path / "a.db"), FakeUploader()
    pipe = fake_pipeline(tmp_path)
    finder = fake_finder(trend("v1"), trend("v2"))
    run_channel(cfg(), store, tmp_path, now=NOW, log=lambda m: None, find=finder, run_pipeline=pipe, uploader=up)
    s = run_channel(cfg(), store, tmp_path, now=NOW, log=lambda m: None, find=finder, run_pipeline=pipe, uploader=up)
    assert pipe.calls == [("v1", 3), ("v2", 3)] and s["queued"] == 3
    s = run_channel(cfg(days_ahead=1), store, tmp_path, now=NOW, log=lambda m: None, find=finder,
                    run_pipeline=pipe, uploader=up)
    assert s["queued"] == 0 and len(pipe.calls) == 2                   # queue full: nothing new


def test_rejected_and_failed_sources_are_remembered(tmp_path):
    store, up = Store(tmp_path / "a.db"), FakeUploader()
    pipe = fake_pipeline(tmp_path, fail={"bad"})
    s = run_channel(cfg(), store, tmp_path, now=NOW, log=lambda m: None, run_pipeline=pipe, uploader=up,
                    find=fake_finder(trend("nocc", ok=False), trend("bad"), trend("good")))
    assert s["rejected"] == 1 and s["sources"] == ["good"]
    assert store.seen("talks", "nocc") and not store.seen("talks", "bad")   # failed ones get retried
    assert [c[0] for c in pipe.calls] == ["bad", "good"]


def test_videos_without_a_heatmap_wait(tmp_path):
    store, pipe = Store(tmp_path / "a.db"), fake_pipeline(tmp_path)
    s = run_channel(cfg(), store, tmp_path, now=NOW, log=lambda m: None, run_pipeline=pipe, uploader=FakeUploader(),
                    find=fake_finder(trend("young", heat=False), trend("v1")))
    assert pipe.calls == [("v1", 3)] and not store.seen("talks", "young")
    run_channel(cfg(require_heatmap=False, days_ahead=3), store, tmp_path, now=NOW, log=lambda m: None,
                run_pipeline=pipe, uploader=FakeUploader(), find=fake_finder(trend("young", heat=False)))
    assert pipe.calls[-1] == ("young", 3)


def test_short_video_fills_slots_from_the_next_trend(tmp_path):
    store, up = Store(tmp_path / "a.db"), FakeUploader()
    pipe = fake_pipeline(tmp_path, n_clips=2)
    s = run_channel(cfg(), store, tmp_path, now=NOW, log=lambda m: None, run_pipeline=pipe, uploader=up,
                    find=fake_finder(trend("v1"), trend("v2")))
    assert pipe.calls == [("v1", 3), ("v2", 1)] and s["queued"] == 3      # only 3 slots, even if v2 gives 2


def test_failed_upload_is_retried_next_run_in_a_free_slot(tmp_path):
    store = Store(tmp_path / "a.db")
    pipe = fake_pipeline(tmp_path)
    run_channel(cfg(), store, tmp_path, now=NOW, log=lambda m: None, find=fake_finder(trend("v1")),
                run_pipeline=pipe, uploader=FakeUploader(fail_names={"clip_02.mp4"}))
    assert [p["status"] for p in store.posts("talks")][::-1] == ["uploaded", "failed", "uploaded"]
    later = datetime(2026, 11, 29, 14, 0, tzinfo=timezone.utc)         # 19:30 IST: clip 2 (19:00) is late
    up = FakeUploader()
    s = run_channel(cfg(days_ahead=0), store, tmp_path, now=later, log=lambda m: None,
                    find=fake_finder(), run_pipeline=pipe, uploader=up)
    assert s["uploaded"] == 1
    # it missed 19:00, so it takes the next free slot (13:00 tomorrow; 09:00 is clip 3's) instead of
    # going public at once at an odd hour
    assert up.bodies[0]["status"]["publishAt"] == "2026-11-30T07:30:00+00:00"


def test_uploads_stop_at_the_channels_24h_limit_and_wait(tmp_path):
    store, logs = Store(tmp_path / "a.db"), []
    up = FakeUploader()
    s = run_channel(cfg(upload_limit_24h=2), store, tmp_path, now=NOW, log=logs.append,
                    find=fake_finder(trend("v1")), run_pipeline=fake_pipeline(tmp_path), uploader=up)
    assert s["uploaded"] == 2 and s["waiting_upload"] == 1 and len(up.bodies) == 2
    assert sorted(p["status"] for p in store.posts("talks")) == ["queued", "uploaded", "uploaded"]


def test_youtube_upload_limit_error_keeps_the_clip_without_using_an_attempt(tmp_path):
    class LimitUploader(FakeUploader):
        def __call__(self, file, body):
            if file.name == "clip_02.mp4":
                raise RuntimeError('HttpError 400 "uploadLimitExceeded"')
            return super().__call__(file, body)
    store, up = Store(tmp_path / "a.db"), LimitUploader()
    s = run_channel(cfg(), store, tmp_path, now=NOW, log=lambda m: None,
                    find=fake_finder(trend("v1")), run_pipeline=fake_pipeline(tmp_path), uploader=up)
    assert s["uploaded"] == 1 and s["failed"] == 0 and len(up.bodies) == 1     # stopped after the error
    waiting = [p for p in store.posts("talks") if p["status"] == "queued"]
    assert len(waiting) == 2 and all(p["attempts"] == 0 for p in waiting)


def test_dry_run_uploads_nothing(tmp_path):
    store, logs = Store(tmp_path / "a.db"), []
    s = run_channel(cfg(), store, tmp_path, dry_run=True, now=NOW, log=logs.append,
                    find=fake_finder(trend("v1")), run_pipeline=fake_pipeline(tmp_path), uploader=None)
    assert s["uploaded"] == 0 and sum("dry run: would upload" in m for m in logs) == 3
    assert store.scheduled("talks") == []


def test_private_channel_does_not_schedule(tmp_path):
    up = FakeUploader()
    run_channel(cfg(privacy="private"), Store(tmp_path / "a.db"), tmp_path, now=NOW, log=lambda m: None,
                find=fake_finder(trend("v1")), run_pipeline=fake_pipeline(tmp_path), uploader=up)
    assert all(b["status"] == {"privacyStatus": "private", "selfDeclaredMadeForKids": False} for b in up.bodies)


# --- titles and descriptions --------------------------------------------------------------------

def test_clip_title_is_cleaned_and_capped():
    assert publish.clip_title({"title": "Why <this> matters"}, SOURCE) == "Why this matters | The Productivity Lie"
    assert publish.clip_title({"title": ""}, SOURCE) == "The Productivity Lie"
    long = publish.clip_title({"title": "word " * 40}, SOURCE)
    assert len(long) <= 100 and long.endswith("…")


TRAIN = {"title": "Crash at Over 110 MPH | The Santiago de Compostela Derailment | Plainly Difficult",
         "channel": "Plainly Difficult"}


def test_source_topic_is_the_named_part_without_the_channel():
    assert publish.source_topic(TRAIN) == "The Santiago de Compostela Derailment"
    assert publish.source_topic({"title": "How GPS Works: Satellites and Clocks", "channel": "x"}) == "How GPS Works"
    assert publish.source_topic({"title": "", "channel": "x"}) == ""


def test_clip_title_puts_the_hook_first_then_the_topic():
    t = publish.clip_title({"title": "There the driver misses their normal braking point"}, TRAIN)
    assert t == "There the driver misses their normal braking point | The Santiago de Compostela Derailment"
    # topic left out when the hook already names it, or when both would not fit
    assert publish.clip_title({"title": "Why the Santiago de Compostela Derailment happened"}, TRAIN) == \
        "Why the Santiago de Compostela Derailment happened"
    hook = "word " * 15
    assert publish.clip_title({"title": hook}, TRAIN) == hook.strip()


def test_description_says_when_a_clip_was_redrawn_as_a_cartoon():
    plain = publish.clip_description({"text": "hi"}, SOURCE)
    toon = publish.clip_description({"text": "hi"}, SOURCE, style="cartoon")
    assert "cartoon" not in plain
    assert "Changes: cut to a short clip, reframed to 9:16, redrawn in a cartoon style with video filters, " \
           "captions and a title added." in toon


def test_description_credits_the_source_and_licence():
    d = publish.clip_description({"text": "A " * 400}, SOURCE, ["Productivity Tips"])
    assert 'Clip from "The Productivity Lie" by vlogbrothers' in d
    assert SOURCE["url"] in d and "creativecommons.org/licenses/by/3.0" in d and "Changes:" in d
    assert d.endswith("#shorts #ProductivityTips") and len(d) <= publish.DESCRIPTION_MAX


def test_video_body_language_and_tags():
    b = publish.video_body("T", "D", "public", None, "27", [f"t{i}" for i in range(20)], "hi")
    assert b["status"] == {"privacyStatus": "public", "selfDeclaredMadeForKids": False}
    assert b["snippet"]["defaultAudioLanguage"] == "hi" and len(b["snippet"]["tags"]) == 15


def test_tokens_live_outside_the_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPRANK_HOME", str(tmp_path))
    assert publish.token_path("talks") == tmp_path / "tokens" / "talks.json"
    assert publish.signed_in_as("talks") is None
    with pytest.raises(RuntimeError, match="cliprank channel login talks"):
        publish.credentials("talks")


def test_launchd_job_updates_ytdlp_then_runs(tmp_path):
    import plistlib
    from cliprank.schedule import build_plist
    plist = plistlib.loads(build_plist(tmp_path, "07:30", "/opt/uv"))
    cmd = plist["ProgramArguments"][2]
    assert plist["StartCalendarInterval"] == {"Hour": 7, "Minute": 30}
    assert cmd.index("--upgrade 'yt-dlp[default]'") < cmd.index("autopilot run")
    assert plist["WorkingDirectory"] == str(tmp_path.resolve())
    assert "yt-dlp" not in plistlib.loads(build_plist(tmp_path, "07:30", None))["ProgramArguments"][2]


def test_upload_retries_server_errors_then_returns_the_id(tmp_path, monkeypatch):
    import googleapiclient.discovery
    from googleapiclient.errors import HttpError
    from httplib2 import Response

    calls = {"n": 0}

    class Request:
        def next_chunk(self):
            calls["n"] += 1
            if calls["n"] == 1:
                raise HttpError(Response({"status": 503}), b"backend error")
            if calls["n"] == 2:
                raise ConnectionResetError("network dropped")
            return None, {"id": "newvideo123"}

    class Videos:
        def insert(self, part, body, media_body):
            assert part == "snippet,status" and body["status"]["privacyStatus"] == "private"
            return Request()

    class YouTube:
        def videos(self):
            return Videos()

    monkeypatch.setattr(googleapiclient.discovery, "build", lambda *a, **k: YouTube())
    monkeypatch.setattr(publish.time, "sleep", lambda s: None)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\0" * 1024)
    body = publish.video_body("T", "D", "public", "2026-11-30T03:30:00+00:00", "22", [], None)
    assert publish.upload(object(), clip, body) == "newvideo123" and calls["n"] == 3


def test_upload_does_not_retry_a_rejected_request(tmp_path, monkeypatch):
    import googleapiclient.discovery
    from googleapiclient.errors import HttpError
    from httplib2 import Response

    class Request:
        def next_chunk(self):
            raise HttpError(Response({"status": 403}), b"quotaExceeded")

    class YouTube:
        def videos(self):
            return type("V", (), {"insert": lambda self, **k: Request()})()

    monkeypatch.setattr(googleapiclient.discovery, "build", lambda *a, **k: YouTube())
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\0")
    with pytest.raises(HttpError):
        publish.upload(object(), clip, {})


@pytest.mark.parametrize("content, msg", [
    ("not json", "not valid JSON"),
    ('{"web": {"client_id": "x"}}', "Desktop app"),
    ('{"installed": {"client_id": "x"}}', "with a secret"),
])
def test_wrong_client_file_is_explained(tmp_path, content, msg):
    f = tmp_path / "client_secret.json"
    f.write_text(content)
    with pytest.raises(RuntimeError, match=msg):
        publish.check_client_secret(f)


def test_right_client_file_is_locked_down(tmp_path):
    f = tmp_path / "client_secret.json"
    f.write_text('{"installed": {"client_id": "x", "client_secret": "y"}}')
    publish.check_client_secret(f)
    assert oct(f.stat().st_mode & 0o777) == "0o600"


def test_a_channel_not_signed_in_yet_is_skipped_not_failed(tmp_path, monkeypatch):
    from argparse import Namespace
    from cliprank import autopilot_cli
    monkeypatch.setenv("CLIPRANK_HOME", str(tmp_path / "home"))
    (tmp_path / "channels.toml").write_text('[channels.later]\nsources = ["@vlogbrothers"]\npost_times = ["09:00"]\n')
    called = []
    monkeypatch.setattr(autopilot, "run_channel", lambda *a, **k: called.append(a))
    args = Namespace(cmd="autopilot", action="run", names=[], dry_run=False,
                     config=tmp_path / "channels.toml", out=tmp_path / "runs")
    assert autopilot_cli.dispatch(args) == 0 and not called
    assert "[later] skipped: not signed in yet" in (tmp_path / "runs" / "autopilot.log").read_text()


# --- reusing long videos ------------------------------------------------------------------------

def long_video_pipeline(tmp_path, duration_s):
    """A source of duration_s seconds with a 30 s candidate every 60 s; honours exclude like the real one."""
    from cliprank import pipeline
    calls = []

    def run(url, runs_root, settings):
        vid = url.rsplit("=", 1)[1]
        calls.append((vid, settings.top, list(settings.exclude), settings.clip_prefix))
        starts = [s for s in range(0, int(duration_s) - 30, 60)
                  if not any(s < e + 1 and s + 30 > b - 1 for b, e in settings.exclude)]
        if not starts:
            raise pipeline.NothingLeft("no unused stretch of speech left in this video")
        clips = [{"rank": r, "file": f"clips/{settings.clip_prefix}_{r:02d}.mp4", "title": f"Moment at {s}",
                  "text": "Some words.", "start": float(s), "end": float(s + 30)}
                 for r, s in enumerate(starts[:settings.top], start=1)]
        source = {**SOURCE, "id": vid, "video_path": str(tmp_path / vid / "source.mp4"), "duration_s": duration_s}
        return {"source": source, "clips": clips}
    run.calls = calls
    return run


def test_a_long_video_gives_more_clips_the_next_day_without_repeats(tmp_path):
    store, pipe = Store(tmp_path / "a.db"), long_video_pipeline(tmp_path, 3600)   # 1 h: cap 10
    day1 = run_channel(cfg(), store, tmp_path, now=NOW, log=lambda m: None,
                       find=fake_finder(trend("v1")), run_pipeline=pipe, uploader=FakeUploader())
    logs = []
    day2 = run_channel(cfg(), store, tmp_path, now=NOW.replace(day=30), log=logs.append,
                       find=fake_finder(trend("v1")), run_pipeline=pipe, uploader=FakeUploader())
    assert day1["queued"] == 3 and day2["queued"] == 3
    used = store.used_clips("talks", "v1")
    assert used["count"] == 6 and used["max_rank"] == 6 and not used["unknown"]
    spans = sorted(used["intervals"])
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))            # no moment posted twice
    assert pipe.calls[1][2] and pipe.calls[0][3] != pipe.calls[1][3]      # 2nd run excluded day 1, new file names
    assert any("reusing v1" in m for m in logs)


def test_a_short_video_is_used_up_after_one_day(tmp_path):
    store, pipe = Store(tmp_path / "a.db"), long_video_pipeline(tmp_path, 900)    # 15 min: cap 3
    run_channel(cfg(), store, tmp_path, now=NOW, log=lambda m: None,
                find=fake_finder(trend("v1")), run_pipeline=pipe, uploader=FakeUploader())
    day2 = run_channel(cfg(), store, tmp_path, now=NOW.replace(day=30), log=lambda m: None,
                       find=fake_finder(trend("v1")), run_pipeline=pipe, uploader=FakeUploader())
    assert day2["queued"] == 0 and len(pipe.calls) == 1
    assert store.reusable("talks") == []                                   # marked exhausted


def test_clip_cap_scales_with_length():
    c = cfg()   # 3 posts a day, one clip per 6 min
    assert autopilot.clip_cap(None, c) == 3 and autopilot.clip_cap(900, c) == 3
    assert autopilot.clip_cap(7200, c) == 20


def test_old_posts_get_their_clip_times_from_clips_json(tmp_path):
    import json
    run_dir = tmp_path / "runs" / "v9"
    (run_dir / "clips").mkdir(parents=True)
    (run_dir / "clips.json").write_text(json.dumps({"clips": [{"file": "clips/clip_01.mp4", "start": 12.5, "end": 40.0}]}))
    db = tmp_path / "a.db"
    Store(db).add_post("talks", "v9", 1, str(run_dir / "clips" / "clip_01.mp4"), "t", "d",
                       "2026-12-01T10:00:00+00:00")                   # stored without clip times
    assert Store(db).used_clips("talks", "v9") == {"count": 1, "max_rank": 1, "intervals": [(12.5, 40.0)],
                                                   "unknown": False}   # reopening fills them in


def test_commentary_channel_holds_clips_for_a_voice_note_and_expires_missed_ones(tmp_path):
    store, up, logs = Store(tmp_path / "a.db"), FakeUploader(), []
    s = run_channel(cfg(commentary=True), store, tmp_path, now=NOW, log=logs.append,
                    find=fake_finder(trend("v1")), run_pipeline=fake_pipeline(tmp_path), uploader=up)
    assert s["queued"] == 3 and s["uploaded"] == 0 and s["waiting"] == 3 and up.bodies == []
    assert {p["status"] for p in store.posts("talks")} == {"needs-voice"}
    assert "Changes: cut to a short clip, reframed to 9:16, our own voice commentary added" in store.posts("talks")[0]["description"]
    # two days later nothing was recorded: the clips whose slots passed are not posted
    from datetime import timedelta
    later = NOW + timedelta(days=2)
    run_channel(cfg(commentary=True), store, tmp_path, now=later, log=logs.append,
                find=fake_finder(), run_pipeline=fake_pipeline(tmp_path), uploader=up)
    assert {p["status"] for p in store.posts("talks") if p["video_id"] == "v1"} == {"expired"}
    assert any("got no voice note" in m for m in logs) and up.bodies == []


def test_voice_captions_come_first_then_the_source_captions():
    from cliprank.render import build_ass, filter_graph
    from cliprank.transcript import Word
    src = [Word(100.0 + i, 100.4 + i, f"src{i}") for i in range(10)]     # source words every second
    voice = [Word(0.5, 0.9, "my"), Word(1.0, 1.4, "take")]
    ass = build_ass(src, 100.0, 110.0, "Title", "Arial", "smartfull", voice, voice_end=3.0)
    assert "my" in ass and "take" in ass and "&H00FFC83C&" in ass       # voice words, blue highlight
    assert "src0" not in ass and "src2" not in ass and "src3" in ass   # source captions start after the voice
    g = filter_graph("smartfull", "c.ass", 10.0, voice=(0.3, 3.0))
    assert "adelay=300:all=1" in g and "volume='if(lt(t,3.20),0.18,1)'" in g and "amix=inputs=2" in g
