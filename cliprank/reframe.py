"""Smart crop for the "smart" layout: find where the action is in each shot and crop there.

A 4:5 window keeps about 45% of a 16:9 frame's width, so a centre crop often cuts off the speaker
or the moving object. Instead the clip is sampled at 4 frames a second, split into shots where
the picture changes sharply, and each shot gets one crop position: the window that holds the most
motion between frames (plus a little edge detail, so still shots go to the drawing or text).
One position per shot, not a moving camera, keeps the crop steady.

Only ffmpeg and numpy: no face detector or model to download.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass

import numpy as np

SAMPLE_FPS = 4
SAMPLE_W = 320
CUT = 28.0          # mean grey-level change between samples that counts as a new shot (0-255)
CENTRE_BIAS = 0.15  # an even spread of action keeps the window near the middle


@dataclass
class Shot:
    start: float    # seconds from the clip start
    end: float
    centre: float   # x centre of the crop window, as a fraction of the frame width


def frame_size(src: str) -> tuple[int, int]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "json", src], capture_output=True, text=True, check=True)
    s = json.loads(out.stdout)["streams"][0]
    return int(s["width"]), int(s["height"])


def sample(src: str, start: float, dur: float) -> np.ndarray:
    """Grey frames at SAMPLE_FPS, SAMPLE_W wide: array (n, h, w)."""
    w, h = frame_size(src)
    sh = max(2, round(SAMPLE_W * h / w / 2) * 2)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", src,
                          "-vf", f"fps={SAMPLE_FPS},scale={SAMPLE_W}:{sh},format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, sh, SAMPLE_W).astype(np.float32)


def shot_bounds(frames: np.ndarray, cut: float = CUT) -> list[tuple[int, int]]:
    """[start, end) sample indices of each shot."""
    if len(frames) == 0:
        return []
    change = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    edges = [0] + [i + 1 for i, v in enumerate(change) if v > cut] + [len(frames)]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def focus(frames: np.ndarray, frac_w: float) -> float:
    """x centre (0..1) of the window, frac_w of the width wide, that holds the most action."""
    if frac_w >= 1.0:
        return 0.5
    motion = np.abs(np.diff(frames, axis=0)).sum(axis=0) if len(frames) > 1 else np.zeros(frames.shape[1:])
    edges = np.pad(np.abs(np.diff(frames.mean(axis=0), axis=1)), ((0, 0), (0, 1)))
    energy = motion / (motion.max() + 1e-6) + 0.3 * edges / (edges.max() + 1e-6)
    col = energy.sum(axis=0)
    win = max(1, int(round(frac_w * len(col))))
    inside = np.convolve(col, np.ones(win), mode="valid")       # action inside each window position
    bias = 1 - CENTRE_BIAS * np.abs(np.linspace(-1, 1, len(inside)))
    x0 = int(np.argmax(inside * bias))
    return (x0 + win / 2) / len(col)


def plan(src: str, start: float, dur: float, aspect: float = 4 / 5) -> list[Shot]:
    """One crop position per shot for a window of the given width/height ratio."""
    w, h = frame_size(src)
    frac_w = min(1.0, aspect * h / w)
    frames = sample(src, start, dur)
    shots = [Shot(a / SAMPLE_FPS, b / SAMPLE_FPS, round(focus(frames[a:b], frac_w), 3))
             for a, b in shot_bounds(frames)]
    return shots or [Shot(0.0, dur, 0.5)]


def crop_x(shots: list[Shot]) -> str:
    """ffmpeg crop x expression: the window's left edge, per shot, kept inside the frame."""
    def at(c: float) -> str:
        return f"max(0,min(iw-ow,{c}*iw-ow/2))"
    expr = at(shots[-1].centre)
    for s in reversed(shots[:-1]):
        expr = f"if(lt(t,{s.end:.2f}),{at(s.centre)},{expr})"
    return expr
