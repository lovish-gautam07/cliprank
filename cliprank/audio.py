"""Load any audio/video file as 16 kHz mono float32 samples, using ffmpeg.

Used by transcription and by the audio features, so both see exactly the same samples.
"""

import subprocess

import numpy as np

SAMPLE_RATE = 16_000


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
           "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)
