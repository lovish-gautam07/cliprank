"""Local web page: paste a YouTube link, watch the progress, preview and download the clips.

    cliprank serve            # http://127.0.0.1:8000, and /voice for commentary channels

Binds to 127.0.0.1 only. Jobs run one at a time in a background thread (Whisper already
uses every CPU core), and repeated links reuse the cached download and transcript.
Only YouTube links are accepted here; local files go through the CLI.
"""

from __future__ import annotations

import queue
import threading
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from cliprank.fetch import parse_youtube_id
from cliprank.pipeline import Settings
from cliprank.render import LAYOUTS

STATIC = Path(__file__).parent / "static"
Runner = Callable[..., dict]


class JobRequest(BaseModel):
    url: str = Field(max_length=300)
    top: int = Field(default=5, ge=1, le=10)
    layout: str = "smartfull"


@dataclass
class Job:
    id: str
    video_id: str
    settings: Settings
    status: str = "queued"          # queued | running | done | error
    stage: str = "queued"
    progress: float | None = None
    error: str | None = None
    result: dict | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def public(self) -> dict:
        with self.lock:
            out = {"id": self.id, "video_id": self.video_id, "status": self.status,
                   "stage": self.stage, "progress": self.progress, "error": self.error}
            if self.result:
                r = self.result
                out.update(title=r["source"]["title"], scorer=r["scorer"], language=r["language"],
                           model=r["model"], timings_s=r.get("timings_s", {}),
                           clips=[{k: c[k] for k in ("rank", "start", "duration", "title", "score",
                                                     "replay_heat")}
                                  | {"url": f"/api/jobs/{self.id}/clips/{c['rank']}"}
                                  for c in r["clips"]])
            return out


VOICE_TYPES = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a", "audio/x-m4a": "m4a",
               "audio/mpeg": "mp3", "audio/wav": "wav", "audio/x-wav": "wav", "audio/aiff": "aiff"}
MAX_VOICE_BYTES = 8_000_000


def create_app(runs_root: Path = Path("runs"), runner: Runner | None = None,
               config: Path = Path("channels.toml"), voice_reader=None, voice_renderer=None,
               uploader=None) -> FastAPI:
    """voice_reader, voice_renderer and uploader are for tests; by default the real ones run."""
    if runner is None:
        from cliprank.pipeline import run as runner
    app = FastAPI(title="ClipRank", docs_url=None, redoc_url=None)
    jobs: dict[str, Job] = {}
    work: queue.Queue[Job] = queue.Queue()

    def worker() -> None:
        while True:
            job = work.get()
            with job.lock:
                job.status, job.stage = "running", "download"

            def progress(stage: str, frac: float | None, job=job) -> None:
                with job.lock:
                    job.stage, job.progress = stage, frac

            try:
                result = runner(job.video_id, runs_root, job.settings, progress)
                with job.lock:
                    job.status, job.stage, job.progress, job.result = "done", "done", 1.0, result
            except Exception as e:  # report any failure to the page instead of dying
                traceback.print_exc()
                with job.lock:
                    job.status, job.error = "error", f"{type(e).__name__}: {e}"
            finally:
                work.task_done()

    threading.Thread(target=worker, daemon=True, name="cliprank-worker").start()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.post("/api/jobs")
    def create_job(req: JobRequest) -> dict:
        video_id = parse_youtube_id(req.url)
        if video_id is None:
            raise HTTPException(400, "Paste a YouTube video link (watch, youtu.be or shorts).")
        if req.layout not in LAYOUTS:
            raise HTTPException(400, f"layout must be one of {LAYOUTS}")
        job = Job(id=uuid.uuid4().hex[:12], video_id=video_id,
                  settings=Settings(top=req.top, layout=req.layout))
        jobs[job.id] = job
        work.put(job)
        return job.public()

    def get(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict:
        return get(job_id).public()

    @app.get("/api/jobs/{job_id}/clips/{rank}")
    def clip_file(job_id: str, rank: int) -> FileResponse:
        job = get(job_id)
        clips = (job.result or {}).get("clips", [])
        clip = next((c for c in clips if c["rank"] == rank), None)
        if clip is None:
            raise HTTPException(404, "no such clip")
        # The path comes from our own result, never from the request.
        path = runs_root / job.video_id / clip["file"]
        if not path.is_file():
            raise HTTPException(404, "clip file missing")
        return FileResponse(path, media_type="video/mp4",
                            filename=f"{job.video_id}_clip_{rank:02d}.mp4")

    # --- /voice: record commentary for clips that wait for it -------------------------------
    voice_lock = threading.Lock()   # one render and upload at a time

    def store():
        from cliprank.store import Store
        return Store(runs_root / "autopilot.db")

    def waiting(post_id: int) -> dict:
        post = store().post(post_id)
        if post is None or post["status"] != "needs-voice":
            raise HTTPException(404, "this clip is not waiting for a voice note")
        return post

    def upload_channel(channel: str) -> dict:
        from datetime import datetime, timezone
        from cliprank.autopilot import _upload_queue
        from cliprank.channels import load_channels
        cfg = load_channels(config)[channel]
        summary = {"uploaded": 0, "failed": 0}
        logs: list[str] = []
        _upload_queue(cfg, store(), datetime.now(timezone.utc), False, logs.append, uploader, summary)
        return {"uploaded": summary["uploaded"], "failed": summary["failed"], "log": logs[-3:]}

    @app.get("/voice", response_class=HTMLResponse)
    def voice_page() -> str:
        return (STATIC / "voice.html").read_text(encoding="utf-8")

    @app.get("/api/voice")
    def voice_list() -> list[dict]:
        return [{"id": p["id"], "channel": p["channel"], "publish_at": p["publish_at"], "title": p["title"],
                 "quote": p["description"].split("\n", 1)[0], "video": f"/api/voice/{p['id']}/video"}
                for p in store().waiting_for_voice()]

    @app.get("/api/voice/{post_id}/video")
    def voice_video(post_id: int) -> FileResponse:
        path = Path(waiting(post_id)["file"])      # from our own database, never from the request
        if not path.is_file():
            raise HTTPException(404, "clip file missing")
        return FileResponse(path, media_type="video/mp4")

    @app.post("/api/voice/{post_id}")
    async def voice_save(post_id: int, request: Request) -> dict:
        post = waiting(post_id)
        kind = (request.headers.get("content-type") or "").split(";")[0].strip()
        if kind not in VOICE_TYPES:
            raise HTTPException(415, f"send an audio recording ({', '.join(sorted(VOICE_TYPES))})")
        body = await request.body()
        if not body or len(body) > MAX_VOICE_BYTES:
            raise HTTPException(413, "the recording is empty or too big")
        clip = Path(post["file"])
        voice_file = clip.with_name(f"{clip.stem}.voice.{VOICE_TYPES[kind]}")
        voice_file.write_bytes(body)

        def work() -> dict:
            from cliprank import voice
            read = voice_reader or voice.read_voice
            render = voice_renderer or voice.render_with_voice
            with voice_lock:
                try:
                    out = render(clip, read(voice_file))
                except ValueError as e:
                    raise HTTPException(400, str(e))
                store().release(post_id, str(out))
                return {"status": "queued", "file": out.name, **upload_channel(post["channel"])}
        import anyio
        return await anyio.to_thread.run_sync(work)

    @app.post("/api/voice/{post_id}/without")
    def voice_without(post_id: int) -> dict:
        post = waiting(post_id)
        with voice_lock:
            store().release(post_id)
            return {"status": "queued", **upload_channel(post["channel"])}

    @app.post("/api/voice/{post_id}/skip")
    def voice_skip(post_id: int) -> dict:
        waiting(post_id)
        store().expire(post_id)
        return {"status": "expired"}

    return app


def serve(runs_root: Path = Path("runs"), port: int = 8000, config: Path = Path("channels.toml")) -> None:
    import uvicorn

    print(f"ClipRank on http://127.0.0.1:{port}  (voice notes: http://127.0.0.1:{port}/voice)  Ctrl+C to stop")
    uvicorn.run(create_app(runs_root, config=config), host="127.0.0.1", port=port, log_level="warning")
