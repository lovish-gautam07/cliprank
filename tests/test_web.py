import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from cliprank.web import create_app  # noqa: E402

VID = "GulR9jLZeq0"


def fake_runner(video_id, runs_root, settings, progress):
    progress("transcribe", 0.5)
    clip_dir = runs_root / video_id / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for rank in range(1, settings.top + 1):
        (clip_dir / f"clip_{rank:02d}.mp4").write_bytes(b"fake mp4 " + bytes([rank]))
        clips.append({"rank": rank, "file": f"clips/clip_{rank:02d}.mp4", "start": 60.0 * rank,
                      "duration": 30.0, "title": f"Clip {rank}", "score": 1.0, "replay_heat": None})
    return {"source": {"title": "Test video", "id": video_id}, "scorer": "rules",
            "language": "en", "model": "small", "timings_s": {"fetch": 1.0}, "clips": clips}


def failing_runner(*args):
    raise RuntimeError("no speech found")


def wait_for(client, job_id, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_index_page_loads(tmp_path):
    client = TestClient(create_app(tmp_path, fake_runner))
    r = client.get("/")
    assert r.status_code == 200 and "<h1>ClipRank</h1>" in r.text


def test_job_runs_and_clips_download(tmp_path):
    client = TestClient(create_app(tmp_path, fake_runner))
    r = client.post("/api/jobs", json={"url": f"https://youtu.be/{VID}", "top": 2, "layout": "crop"})
    assert r.status_code == 200
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "done" and job["video_id"] == VID
    assert [c["rank"] for c in job["clips"]] == [1, 2]
    clip = client.get(job["clips"][1]["url"])
    assert clip.status_code == 200 and clip.content == b"fake mp4 \x02"
    assert clip.headers["content-type"] == "video/mp4"


@pytest.mark.parametrize("url", ["https://vimeo.com/123", "/etc/passwd", "../../secret.mp4", ""])
def test_only_youtube_links_are_accepted(tmp_path, url):
    client = TestClient(create_app(tmp_path, fake_runner))
    assert client.post("/api/jobs", json={"url": url}).status_code == 400


def test_bad_settings_are_rejected(tmp_path):
    client = TestClient(create_app(tmp_path, fake_runner))
    assert client.post("/api/jobs", json={"url": VID, "layout": "zoom"}).status_code == 400
    assert client.post("/api/jobs", json={"url": VID, "top": 50}).status_code == 422


def test_unknown_job_and_clip_give_404(tmp_path):
    client = TestClient(create_app(tmp_path, fake_runner))
    assert client.get("/api/jobs/nope").status_code == 404
    job = client.post("/api/jobs", json={"url": VID, "top": 1}).json()
    wait_for(client, job["id"])
    assert client.get(f"/api/jobs/{job['id']}/clips/7").status_code == 404


def test_errors_reach_the_page(tmp_path):
    client = TestClient(create_app(tmp_path, failing_runner))
    job = client.post("/api/jobs", json={"url": VID}).json()
    done = wait_for(client, job["id"])
    assert done["status"] == "error" and "no speech found" in done["error"]
