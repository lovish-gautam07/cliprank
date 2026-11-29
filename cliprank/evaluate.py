"""Measure how well a scorer picks the moments viewers replay.

Two steps:

    cliprank eval-prepare --file data/eval/videos.txt   # download audio, transcribe, save features
    cliprank eval                                       # score, pick, compare, bootstrap

`eval-prepare` needs the network and hours of CPU. It writes the replay heatmaps and one
feature table per video under data/eval/ (committed), so `eval` reruns in seconds without
any audio. Audio and transcripts stay on the local disk (not committed).
"""

from __future__ import annotations

import csv
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from cliprank.audio import load_audio
from cliprank.candidates import Candidate, intro_cutoff, make_candidates, pick_top
from cliprank.features import FEATURE_NAMES, candidate_features, rms_db_frames
from cliprank.score import RULE_WEIGHTS, heatmap_scores, position_scores, rule_scores
from cliprank.transcript import split_sentences, transcribe

EVAL_ROOT = Path("data/eval")


def read_video_list(path: Path) -> list[str]:
    ids = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.append(line)
    return ids


def _log_failure(root: Path, video_id: str, stage: str, error: str) -> None:
    path = root / "failures.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["video", "stage", "error", "time"])
        w.writerow([video_id, stage, error.strip()[:300],
                    datetime.now(timezone.utc).isoformat(timespec="seconds")])


def _download(video_id: str, root: Path) -> dict:
    """Small audio-only download plus the metadata (heatmap) in one request."""
    import yt_dlp

    opts = {
        "format": "bestaudio[abr<=64]/worstaudio",
        "outtmpl": str(root / "audio" / "%(id)s.%(ext)s"),
        "retries": 5,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(video_id, download=True)
        if not info.get("channel") or not info.get("license"):
            # Some download responses leave these out (seen once); ask again without downloading.
            again = ydl.extract_info(video_id, download=False, process=False)
            info = {**info, **{k: again.get(k) for k in ("channel", "license") if again.get(k)}}
    return {
        "id": info["id"],
        "channel": info.get("channel"),
        "title": info.get("title"),
        "duration_s": info.get("duration"),
        "view_count": info.get("view_count"),
        "license": info.get("license"),
        "audio": str(Path(ydl.prepare_filename(info))),
        "buckets": [[b["start_time"], b["end_time"], b["value"]] for b in info.get("heatmap") or []],
    }


def prepare(ids: list[str], root: Path = EVAL_ROOT) -> None:
    root.mkdir(parents=True, exist_ok=True)
    meta_path = root / "heatmaps.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    # Phase 1: downloads, spaced out so YouTube is less likely to block us.
    for n, vid in enumerate(ids):
        if vid in meta and Path(meta[vid]["audio"]).exists():
            continue
        if n:
            time.sleep(random.uniform(20, 60))
        try:
            meta[vid] = _download(vid, root)
        except Exception as e:  # yt-dlp raises many types; log and move on
            _log_failure(root, vid, "download", str(e))
            print(f"FAIL download {vid}: {e}", flush=True)
            continue
        if not meta[vid]["buckets"]:
            _log_failure(root, vid, "heatmap", "no heatmap returned")
        meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        print(f"audio  {vid} ({n + 1}/{len(ids)})", flush=True)

    # Phase 2: transcription and features (CPU only, can take hours).
    (root / "features").mkdir(exist_ok=True)
    for n, vid in enumerate(ids):
        out = root / "features" / f"{vid}.parquet"
        if vid not in meta or not meta[vid]["buckets"] or out.exists():
            continue
        try:
            samples = load_audio(meta[vid]["audio"])
            cache = root / "transcripts" / vid
            cache.mkdir(parents=True, exist_ok=True)
            tr = transcribe(samples, cache_dir=cache)
            table = feature_table(tr.words, samples, meta[vid]["duration_s"], meta[vid]["buckets"])
            table.to_parquet(out, index=False)
            meta[vid].update(language=tr.language, model=tr.model, transcribe_s=tr.transcribe_s,
                             words=len(tr.words), candidates=len(table))
            meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
            print(f"feat   {vid} ({n + 1}/{len(ids)}): {tr.language}/{tr.model}, {len(tr.words)} words, "
                  f"{len(table)} candidates, {tr.transcribe_s} s", flush=True)
        except Exception as e:
            _log_failure(root, vid, "features", repr(e))
            print(f"FAIL features {vid}: {e!r}", flush=True)


def feature_table(words, samples, duration_s, buckets) -> pd.DataFrame:
    """One row per candidate: position, every feature, and the true mean replay value."""
    sentences = split_sentences(words)
    cands = make_candidates(sentences, skip_before=intro_cutoff(duration_s))
    feats = candidate_features(cands, sentences, rms_db_frames(samples))
    table = pd.DataFrame({
        "start": [c.start for c in cands],
        "end": [c.end for c in cands],
        "first": [c.first for c in cands],
        "last": [c.last for c in cands],
        **{name: feats[name] for name in FEATURE_NAMES},
        "heat": heatmap_scores(cands, buckets) if cands else [],
    })
    return table.astype({"first": "int32", "last": "int32"})


# --- metrics ----------------------------------------------------------------------------

K = 3                      # clips picked per video
N_PEAKS = 3                # true peaks = the 3 highest replay buckets after the intro cut-off
RANDOM_DRAWS = 1000
BOOTSTRAP = 2000
GRADE_CUTS = [(0.05, 4), (0.15, 3), (0.30, 2), (0.50, 1)]   # top 5% -> 4, next 10% -> 3, ...


def true_peaks(buckets, duration_s: float, n: int = N_PEAKS) -> list[tuple[float, float]]:
    """The n highest-valued buckets that start after the intro cut-off (ties: earlier first)."""
    cut = intro_cutoff(duration_s)
    eligible = [b for b in buckets if b[0] >= cut]
    best = sorted(eligible, key=lambda b: (-b[2], b[0]))[:n]
    return [(b[0], b[1]) for b in best]


def grades(heat: np.ndarray) -> np.ndarray:
    """Integer grade 0..4 per candidate from its within-video rank by mean replay value."""
    n = len(heat)
    order = np.argsort(-heat, kind="stable")
    rank_frac = np.empty(n)
    rank_frac[order] = (np.arange(n) + 1) / n
    g = np.zeros(n, dtype=int)
    for cut, grade in reversed(GRADE_CUTS):
        g[rank_frac <= cut] = grade
    return g


def hit(chosen: list[Candidate], peaks: list[tuple[float, float]]) -> float:
    return float(any(c.start < p1 and p0 < c.end for c in chosen for p0, p1 in peaks))


def ndcg(chosen_grades, all_grades, k: int = K) -> float:
    gains = lambda g: (2.0 ** np.asarray(g, dtype=float)) - 1.0
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains(chosen_grades)[:k] * disc[:len(chosen_grades[:k])]).sum())
    ideal = np.sort(gains(all_grades))[::-1][:k]
    idcg = float((ideal * disc[:len(ideal)]).sum())
    return dcg / idcg if idcg > 0 else 0.0


def method_scores(table: pd.DataFrame, cands: list[Candidate]) -> dict[str, np.ndarray]:
    feats = {name: table[name].to_numpy() for name in FEATURE_NAMES}
    out = {
        "rules (all features)": rule_scores(feats),
        "position (earliest first)": position_scores(cands),
        "heatmap (oracle)": table["heat"].to_numpy(),
    }
    for name, w in RULE_WEIGHTS.items():  # one-feature ablations, same sign as in the rule scorer
        out[f"only {name}"] = np.sign(w) * table[name].to_numpy()
    return out


def evaluate_video(table: pd.DataFrame, buckets, duration_s: float,
                   rng: np.random.Generator) -> dict[str, dict[str, float]]:
    cands = [Candidate(r.start, r.end, int(r.first), int(r.last)) for r in table.itertuples()]
    peaks = true_peaks(buckets, duration_s)
    g = grades(table["heat"].to_numpy())
    res = {}
    for name, scores in method_scores(table, cands).items():
        idx = pick_top(cands, scores, K)
        res[name] = {"hit": hit([cands[i] for i in idx], peaks), "ndcg": ndcg(g[idx], g),
                     "clip_s": float(np.mean([cands[i].duration for i in idx]))}
    draws = {"hit": [], "ndcg": [], "clip_s": []}
    for _ in range(RANDOM_DRAWS):
        idx = pick_top(cands, rng.random(len(cands)), K)
        draws["hit"].append(hit([cands[i] for i in idx], peaks))
        draws["ndcg"].append(ndcg(g[idx], g))
        draws["clip_s"].append(np.mean([cands[i].duration for i in idx]))
    res["random (1000 draws)"] = {k: float(np.mean(v)) for k, v in draws.items()}
    return res


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, groups: np.ndarray | None = None,
                 n: int = BOOTSTRAP) -> tuple[float, float]:
    """95% percentile interval of the mean, resampling videos (or whole groups, e.g. channels)."""
    values = np.asarray(values, dtype=float)
    if groups is None:
        groups = np.arange(len(values))
    labels = np.unique(groups)
    members = [np.flatnonzero(groups == lab) for lab in labels]
    means = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(labels), len(labels))
        means[b] = np.concatenate([values[members[p]] for p in pick]).mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def load_eval_set(root: Path) -> tuple[dict, list[str]]:
    meta = json.loads((root / "heatmaps.json").read_text())
    ids = [vid for vid in meta if (root / "features" / f"{vid}.parquet").exists()]
    return meta, sorted(ids)


def run_eval(root: Path = EVAL_ROOT, seed: int = 0) -> dict:
    meta, ids = load_eval_set(root)
    rng = np.random.default_rng(seed)
    per_video = {}
    for vid in ids:
        table = pd.read_parquet(root / "features" / f"{vid}.parquet")
        if len(table) < K:
            continue
        per_video[vid] = evaluate_video(table, meta[vid]["buckets"], meta[vid]["duration_s"], rng)
    vids = list(per_video)
    channels = np.array([meta[v].get("channel") or "unknown" for v in vids])
    methods = list(next(iter(per_video.values())))
    summary = {}
    for m in methods:
        row = {}
        for metric in ("hit", "ndcg", "clip_s"):
            vals = np.array([per_video[v][m][metric] for v in vids])
            row[metric] = float(vals.mean())
            if metric != "clip_s":
                row[f"{metric}_ci"] = bootstrap_ci(vals, rng)
        summary[m] = row
    paired = {}
    for base in ("random (1000 draws)", "position (earliest first)"):
        for metric in ("hit", "ndcg"):
            diff = np.array([per_video[v]["rules (all features)"][metric] - per_video[v][base][metric]
                             for v in vids])
            paired[f"rules - {base}, {metric}"] = {
                "mean": float(diff.mean()),
                "ci_videos": bootstrap_ci(diff, rng),
                "ci_channels": bootstrap_ci(diff, rng, groups=channels),
            }
    langs = {v: meta[v].get("language") for v in vids}
    return {"n_videos": len(vids), "n_channels": len(set(channels)), "seed": seed,
            "languages": dict(pd.Series(langs).value_counts()), "summary": summary,
            "paired": paired, "per_video": per_video}


def format_results(res: dict) -> str:
    lines = [f"N = {res['n_videos']} videos from {res['n_channels']} channels "
             f"(languages: {', '.join(f'{k} {v}' for k, v in res['languages'].items())}); "
             f"k = {K} clips per video, true peaks = top {N_PEAKS} replay buckets after the intro cut-off; "
             f"95% bootstrap intervals over videos ({BOOTSTRAP} resamples, seed {res['seed']}).", "",
             "| method | Hit@3 | 95% CI | NDCG@3 | 95% CI | mean clip s |",
             "|---|---|---|---|---|---|"]
    for name, r in res["summary"].items():
        lines.append(f"| {name} | {r['hit']:.2f} | {r['hit_ci'][0]:.2f} to {r['hit_ci'][1]:.2f} | "
                     f"{r['ndcg']:.3f} | {r['ndcg_ci'][0]:.3f} to {r['ndcg_ci'][1]:.3f} | {r['clip_s']:.1f} |")
    lines += ["", "| paired difference | mean | 95% CI (videos) | 95% CI (channels) |", "|---|---|---|---|"]
    for name, r in res["paired"].items():
        lines.append(f"| {name} | {r['mean']:+.3f} | {r['ci_videos'][0]:+.3f} to {r['ci_videos'][1]:+.3f} | "
                     f"{r['ci_channels'][0]:+.3f} to {r['ci_channels'][1]:+.3f} |")
    return "\n".join(lines)


def main(root: Path = EVAL_ROOT, seed: int = 0) -> int:
    res = run_eval(root, seed)
    text = format_results(res)
    print(text)
    (root / "results.md").write_text(text + "\n")
    (root / "results.json").write_text(json.dumps(res, indent=1, default=str))
    return 0
