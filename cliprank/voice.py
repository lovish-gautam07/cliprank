"""Voice-over for commentary channels: your own words over the start of each clip.

A clip from a channel with `commentary = true` waits (status needs-voice) until you record a few
seconds about it on the /voice page of `cliprank serve`. The clip is then rendered again from its
source with your recording mixed in: the source's sound drops to 18% while you speak, your words
are captioned with a blue highlight, and the source's own captions continue after you. This adds
the creator's own contribution that YouTube's reused-content policy looks for.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from cliprank.audio import SAMPLE_RATE, load_audio
from cliprank.render import font_for, render_clip
from cliprank.transcript import Transcript, Word

LEAD_S = 0.3          # the voice-over starts this long into the clip
MIN_S, MAX_S = 1.0, 15.0


@dataclass
class VoiceOver:
    path: Path
    seconds: float
    words: list[Word]
    language: str


def read_voice(path: Path, model_name: str | None = None) -> VoiceOver:
    """Length and word timings of a recording (any format ffmpeg reads)."""
    from cliprank.transcript import transcribe
    samples = load_audio(str(path))
    seconds = len(samples) / SAMPLE_RATE
    if seconds < MIN_S:
        raise ValueError(f"the recording is {seconds:.1f} s; say at least a sentence")
    if seconds > MAX_S:
        raise ValueError(f"the recording is {seconds:.0f} s; keep it under {MAX_S:.0f} s")
    t = transcribe(samples, cache_dir=None, model_name=model_name)
    return VoiceOver(path, seconds, list(t.words), t.language)


def render_note(clip_file: Path) -> dict:
    """What the autopilot wrote next to the clip so it can be rendered again (autopilot.write_render_note)."""
    note = Path(clip_file).with_suffix(".render.json")
    if not note.exists():
        raise ValueError(f"{note.name} is missing, so this clip cannot get a voice-over")
    return json.loads(note.read_text())


def voiced_path(clip_file: Path) -> Path:
    clip_file = Path(clip_file)
    return clip_file.with_name(clip_file.stem + "_voice.mp4")


def render_with_voice(clip_file: Path, voice: VoiceOver) -> Path:
    """Render the clip again from its source with the voice-over. Returns the new file."""
    note = render_note(clip_file)
    run_dir = Path(note["run_dir"])
    transcript = Transcript.from_json((run_dir / f"transcript.{note['model']}.json").read_text())
    if voice.seconds > note["end"] - note["start"] - 2.0:
        raise ValueError("the recording is longer than the clip; keep it short")
    language = note.get("language") or transcript.language
    return render_clip(note["source"], voiced_path(clip_file), note["start"], note["end"], transcript.words,
                       note["title"], language, note["layout"], font_for(language), note["style"],
                       voice_file=str(voice.path), voice_words=voice.words, voice_lead=LEAD_S,
                       voice_s=voice.seconds)
