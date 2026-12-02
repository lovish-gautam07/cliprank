"""The whole pipeline: source -> transcript -> candidates -> scores -> picks -> rendered clips.

Writes runs/<id>/clips/clip_NN.mp4 and runs/<id>/clips.json (what was picked and why,
plus how long each stage took).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from cliprank.audio import load_audio
from cliprank.candidates import (MAX_CLIP_S, MIN_CLIP_S, drop_promo, drop_used, intro_cutoff, make_candidates,
                                 pick_top)
from cliprank.features import candidate_features, rms_db_frames
from cliprank.fetch import ProgressFn, Source, fetch
from cliprank.render import font_for, make_title, padded_bounds, render_clip
from cliprank.score import heatmap_scores, rule_scores
from cliprank.transcript import Transcript, split_sentences, transcribe

SCORERS = ("auto", "rules", "heatmap")


@dataclass
class Settings:
    top: int = 5
    layout: str = "smartfull"
    style: str = "none"          # "cartoon": ffmpeg cartoon filter (render.CARTOON)
    scorer: str = "auto"
    min_s: float = MIN_CLIP_S
    max_s: float = MAX_CLIP_S
    skip_intro: bool = True
    model: str | None = None
    language: str | None = None
    max_height: int = 1080
    exclude: list = field(default_factory=list)   # [start, end] stretches already posted: never reuse them
    clip_prefix: str = "clip"                       # clip file names: clips/<prefix>_01.mp4


class NothingLeft(RuntimeError):
    """Every good stretch of this video is already in an earlier clip."""


def _noop(stage: str, frac: float | None) -> None:
    pass


def choose_scorer(requested: str, source: Source) -> str:
    if requested not in SCORERS:
        raise ValueError(f"scorer must be one of {SCORERS}")
    if requested == "heatmap" and not source.heatmap:
        raise ValueError("this video has no replay heatmap; use --scorer rules")
    if requested == "auto":
        return "heatmap" if source.heatmap else "rules"
    return requested


def run(source_arg: str, runs_root: Path = Path("runs"), settings: Settings | None = None,
        progress: ProgressFn | None = None) -> dict:
    s = settings or Settings()
    progress = progress or _noop
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    progress("download", None)
    source, run_dir = fetch(source_arg, runs_root, s.max_height, progress)
    timings["fetch"] = time.perf_counter() - t0
    scorer = choose_scorer(s.scorer, source)

    t0 = time.perf_counter()
    progress("transcribe", 0.0)
    samples = load_audio(source.video_path)
    transcript = transcribe(samples, cache_dir=run_dir, model_name=s.model, language=s.language,
                            progress=progress)
    timings["transcribe"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    progress("rank", None)
    sentences = split_sentences(transcript.words)
    skip = intro_cutoff(source.duration_s) if s.skip_intro else 0.0
    cands = make_candidates(sentences, s.min_s, s.max_s, skip_before=skip)
    if not cands and skip:
        skip = 0.0  # a short video may have nothing after the intro cut-off
        cands = make_candidates(sentences, s.min_s, s.max_s)
    cands = drop_promo(cands, sentences)
    if s.exclude:
        # Leave out anything touching a stretch already posted (1 s margin), so reusing a long
        # video never repeats a moment.
        cands = drop_used(cands, s.exclude)
        if not cands:
            raise NothingLeft("no unused stretch of speech left in this video")
    if not cands:
        raise RuntimeError(f"no {s.min_s:g}-{s.max_s:g} s stretch of speech found in this video")
    feats = candidate_features(cands, sentences, rms_db_frames(samples))
    scores = heatmap_scores(cands, source.heatmap) if scorer == "heatmap" else rule_scores(feats)
    heat = heatmap_scores(cands, source.heatmap) if source.heatmap else None
    picks = pick_top(cands, scores, s.top)
    timings["rank"] = time.perf_counter() - t0

    clips = []
    for rank, idx in enumerate(picks, start=1):
        c = cands[idx]
        start, end = padded_bounds(transcript.words, c.start, c.end, source.duration_s)
        clips.append({
            "rank": rank,
            "file": f"clips/{s.clip_prefix}_{rank:02d}.mp4",
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(end - start, 2),
            "score": round(float(scores[idx]), 4),
            "replay_heat": round(float(heat[idx]), 4) if heat is not None else None,
            "title": make_title(sentences[c.first:c.last + 1]),
            "text": " ".join(x.text for x in sentences[c.first:c.last + 1]),
            "features": {k: round(float(v[idx]), 4) for k, v in feats.items()},
        })

    result = {
        "source": {k: v for k, v in asdict(source).items() if k != "heatmap"},
        "has_heatmap": bool(source.heatmap),
        "language": transcript.language,
        "model": transcript.model,
        "scorer": scorer,
        "intro_skipped_s": round(skip, 1),
        "candidates": len(cands),
        "settings": asdict(s),
        "clips": clips,
    }
    render_all(run_dir, result, transcript, progress, timings)
    return result


def render_all(run_dir: Path, result: dict, transcript: Transcript, progress: ProgressFn,
               timings: dict[str, float] | None = None) -> None:
    """Render every clip listed in result['clips'] and write clips.json (also used by re-render)."""
    timings = {} if timings is None else timings
    t0 = time.perf_counter()
    layout = result["settings"]["layout"]
    style = result["settings"].get("style", "none")   # clips.json from before styles existed
    font = font_for(transcript.language)
    clips = result["clips"]
    for n, clip in enumerate(clips):
        progress("render", n / len(clips))
        render_clip(result["source"]["video_path"], run_dir / clip["file"], clip["start"], clip["end"],
                    transcript.words, clip["title"], transcript.language, layout, font, style)
    progress("render", 1.0)
    timings["render"] = time.perf_counter() - t0
    result["timings_s"] = {**result.get("timings_s", {}), **{k: round(v, 1) for k, v in timings.items()}}
    (run_dir / "clips.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))


def rerender(clips_json: Path, layout: str | None = None, progress: ProgressFn | None = None,
             style: str | None = None) -> dict:
    """Re-render after hand-editing titles, start or end times in clips.json."""
    run_dir = clips_json.parent
    result = json.loads(clips_json.read_text())
    if layout:
        result["settings"]["layout"] = layout
    if style:
        result["settings"]["style"] = style
    transcript = Transcript.from_json((run_dir / f"transcript.{result['model']}.json").read_text())
    for clip in result["clips"]:
        clip["duration"] = round(clip["end"] - clip["start"], 2)
    render_all(run_dir, result, transcript, progress or _noop)
    return result


def summary(result: dict) -> str:
    src = result["source"]
    lines = [f"{src['title']}  ({src['duration_s'] / 60:.1f} min, {result['language']}, "
             f"Whisper {result['model']}, scorer: {result['scorer']}, {result['candidates']} candidates)"]
    for c in result["clips"]:
        m0, s0 = divmod(c["start"], 60)
        heat = f"  replay {c['replay_heat']:.2f}" if c["replay_heat"] is not None else ""
        lines.append(f"  {c['rank']}. {int(m0)}:{s0:04.1f}  {c['duration']:4.1f} s{heat}  {c['file']}  "
                     f"\"{c['title']}\"")
    t = result.get("timings_s", {})
    lines.append("  time: " + ", ".join(f"{k} {v:.0f} s" for k, v in t.items()))
    return "\n".join(lines)

