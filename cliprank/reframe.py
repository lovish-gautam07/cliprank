"""Smart crop for the "smart" layout: find where the action is in each shot and crop there.

A 4:5 window keeps about 45% of a 16:9 frame's width (9:16: about 32%), so a centre crop often cuts off the speaker
or the moving object. Instead the clip is sampled at 4 frames a second, split into shots where
the picture changes sharply, and within each shot the window goes where the most motion between
frames is (plus a little edge detail, so still shots go to the drawing or text). The window jumps
at a cut and pans slowly when the action moves, as a camera operator would.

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
STEP_S, WINDOW_S = 1.0, 2.0   # measure the action over 2 s windows, every second
DEADZONE = 0.05    # ignore moves smaller than 5% of the frame width


@dataclass
class Key:
    t: float          # seconds from the clip start
    centre: float     # x centre of the crop window, as a fraction of the frame width
    cut: bool = False # a new shot starts here: jump to it instead of panning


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
    # Then centre the window on the action inside it, so a speaker sits in the middle of the
    # picture instead of just inside its edge.
    part = col[x0:x0 + win]
    mass = float((np.arange(x0, x0 + win) * part).sum() / part.sum()) if part.sum() > 0 else x0 + win / 2
    centre = min(max(mass, win / 2), len(col) - win / 2)
    return centre / len(col)


def _median3(xs: list[float]) -> list[float]:
    if len(xs) < 3:
        return list(xs)
    return [xs[0]] + [float(np.median(xs[i - 1:i + 2])) for i in range(1, len(xs) - 1)] + [xs[-1]]


def track(frames: np.ndarray, frac_w: float) -> list[Key]:
    """Window centres through the clip: a jump at each cut, slow pans within a shot.

    Within a shot the action is measured over 2 s windows every second, smoothed with a running
    median, and moves smaller than DEADZONE are ignored so the picture does not wobble.
    """
    step, win = int(STEP_S * SAMPLE_FPS), int(WINDOW_S * SAMPLE_FPS)
    keys: list[Key] = []
    for a, b in shot_bounds(frames):
        ts, cs = [], []
        for i in range(a, b, step):
            seg = frames[i:min(i + win, b)]
            if len(seg) < 2 and cs:
                break
            ts.append((i + len(seg) / 2) / SAMPLE_FPS)
            cs.append(focus(seg, frac_w))
        held = []
        for c in _median3(cs):
            held.append(c if not held or abs(c - held[-1]) > DEADZONE else held[-1])
        keys.append(Key(a / SAMPLE_FPS, round(held[0], 3), cut=True))
        keys += [Key(round(t, 2), round(c, 3)) for t, c in zip(ts, held)]
    return keys


def plan(src: str, start: float, dur: float, aspect: float = 4 / 5) -> list[Key]:
    """Where the crop window (width/height = aspect) should be, through the clip."""
    w, h = frame_size(src)
    keys = track(sample(src, start, dur), min(1.0, aspect * h / w))
    return keys or [Key(0.0, 0.5, cut=True)]


def crop_x(keys: list[Key]) -> str:
    """ffmpeg crop x expression: the window's left edge over time, kept inside the frame.

    Between two keys of one shot the centre moves in a straight line (a pan); before a cut it
    holds still, then jumps.
    """
    centre = f"{keys[-1].centre}"
    for k0, k1 in reversed(list(zip(keys, keys[1:]))):
        if k1.cut or k1.centre == k0.centre or k1.t <= k0.t:
            piece = f"{k0.centre}"
        else:
            piece = f"{k0.centre}+({k1.centre - k0.centre:.3f})*(t-{k0.t})/{k1.t - k0.t:.2f}"
        centre = f"if(lt(t,{k1.t}),{piece},{centre})"
    return f"max(0,min(iw-ow,({centre})*iw-ow/2))"
