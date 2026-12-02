"""Cut one 9:16 clip with ffmpeg: word-by-word captions and a hook title burned in.

Layouts (1080x1920 output):
- blur: the full frame in the middle over a blurred, darkened copy of itself (nothing cropped)
- crop: the centre of the frame scaled to fill 9:16 (good for one speaker in the middle)

Captions come from Whisper's word timings: up to 3 words on screen, the spoken word in yellow.
Output has no watermark and its metadata is stripped (-map_metadata -1).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Sequence

from cliprank.features import hook_strength
from cliprank.transcript import Sentence, Word

W, H = 1080, 1920
YELLOW = "&H0000D7FF&"  # ASS colours are &HAABBGGRR
LATIN_FONT = "Arial Black"
DEVANAGARI_FONT = "Kohinoor Devanagari"
LAYOUTS = ("blur", "crop", "smart", "smartfull")

# Vertical positions (top of the text block, in pixels) per layout.
POSITIONS = {
    "blur": {"title": 300, "caption": 1330},  # 16:9 frame sits at about y 616..1224
    "crop": {"title": 200, "caption": 1300},
    "smart": {"title": 110, "caption": 1380},  # 4:5 frame at y 300..1650; captions above Shorts' bottom UI
    "smartfull": {"title": 220, "caption": 1250, "cap_size": 92},  # full screen; clear of Shorts' UI
}
SMART_W, SMART_H, SMART_Y = 1080, 1350, 300


def font_for(language: str) -> str:
    return LATIN_FONT if language == "en" else DEVANAGARI_FONT


def padded_bounds(words: Sequence[Word], start: float, end: float, duration: float,
                  pre: float = 0.15, post: float = 0.35) -> tuple[float, float]:
    """Add a little air around the clip without reaching into the neighbouring words."""
    prev_end = max((w.end for w in words if w.end <= start), default=None)
    next_start = min((w.start for w in words if w.start >= end), default=None)
    # Stop halfway to the neighbouring word; with no neighbour, only the video's edges limit it.
    lo = (prev_end + start) / 2 if prev_end is not None else 0.0
    hi = (end + next_start) / 2 if next_start is not None else duration
    new_start = max(start - pre, lo, 0.0)
    new_end = min(end + post, hi, duration)
    return new_start, new_end


MIN_TITLE_WORDS = 4   # "Do you agree?" says nothing about the clip
# Where a sentence can be cut and still read as a complete thought: punctuation, or before a
# word that starts a new clause ("caught on CCTV, which is ..." -> "caught on CCTV").
CLAUSE_BREAK = re.compile(r"\s*[,;:—–]\s+|\s+(?=(?:which|but|and|so|because|while|whereas)\s)", re.I)


def fit_title(text: str, max_words: int) -> str | None:
    """The sentence, or the longest leading clause of it, if it has 3..max_words words."""
    text = text.strip().rstrip(".,;:।")
    if MIN_TITLE_WORDS <= len(text.split()) <= max_words:
        return text
    heads = [text[:m.start()].rstrip(".,;:।") for m in CLAUSE_BREAK.finditer(text)]
    heads = [h for h in heads if MIN_TITLE_WORDS <= len(h.split()) <= max_words]
    return max(heads, key=len) if heads else None


def make_title(sentences: Sequence[Sentence], max_words: int = 9) -> str:
    """Pick a hook from the clip's first three sentences, as a complete thought where possible.

    Sentences are tried from most to least hook-like; the first that fits whole, or whose first
    clause fits, wins. Only if none fits is the best one cut off with an ellipsis.
    This is extraction, not writing: the title is always the speaker's own words.
    """
    if not sentences:
        return ""
    ranked = sorted(sentences[:3], key=hook_strength, reverse=True)  # stable: earliest on ties
    for s in ranked:
        title = fit_title(s.text, max_words)
        if title:
            return title
    best = next((s for s in ranked if len(s.text.split()) >= MIN_TITLE_WORDS), ranked[0])
    words = best.text.split()
    if len(words) <= max_words:
        return best.text.rstrip(".,;:।")
    return " ".join(words[:max_words - 1]).rstrip(".,;:।") + "…"


def ass_escape(text: str) -> str:
    """Make text safe inside an ASS Dialogue line ({ } start override tags, \\ starts escapes)."""
    return re.sub(r"\s+", " ", text.replace("\\", "/").replace("{", "(").replace("}", ")")).strip()


def ass_time(t: float) -> str:
    t = max(t, 0.0)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def caption_chunks(words: Sequence[Word], max_words: int = 3, max_span: float = 1.6,
                   max_gap: float = 0.5) -> list[list[Word]]:
    chunks: list[list[Word]] = []
    for w in words:
        cur = chunks[-1] if chunks else None
        if (cur is None or len(cur) >= max_words or w.end - cur[0].start > max_span
                or w.start - cur[-1].end > max_gap or cur[-1].text.endswith((".", "?", "!", ",", "।"))):
            chunks.append([w])
        else:
            cur.append(w)
    return chunks


def build_ass(words: Sequence[Word], clip_start: float, clip_end: float, title: str,
              font: str, layout: str = "blur") -> str:
    """ASS subtitle file for one clip. Times in `words` are source-video seconds."""
    pos = POSITIONS[layout]
    dur = clip_end - clip_start
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{pos.get('cap_size', 76)},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,1,0,0,0,100,100,0,0,1,6,2,8,70,70,{pos['caption']},1
Style: Title,{font},80,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,6,0,8,60,60,{pos['title']},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    if title:
        lines.append(f"Dialogue: 0,{ass_time(0)},{ass_time(dur)},Title,,0,0,0,,{ass_escape(title)}")
    inside = [w for w in words if w.start >= clip_start - 1e-6 and w.end <= clip_end + 1e-6]
    chunks = caption_chunks(inside)
    for ci, chunk in enumerate(chunks):
        next_chunk_start = chunks[ci + 1][0].start if ci + 1 < len(chunks) else clip_end
        chunk_end = min(chunk[-1].end + 0.3, next_chunk_start)
        for wi, w in enumerate(chunk):
            t0 = w.start
            t1 = chunk[wi + 1].start if wi + 1 < len(chunk) else chunk_end
            text = " ".join(
                f"{{\\c{YELLOW}}}{ass_escape(x.text)}{{\\r}}" if xi == wi else ass_escape(x.text)
                for xi, x in enumerate(chunk))
            lines.append(f"Dialogue: 1,{ass_time(t0 - clip_start)},{ass_time(t1 - clip_start)},Cap,,0,0,0,,{text}")
    return head + "\n".join(lines) + "\n"


STYLES = ("none", "cartoon")

# A cartoon look from ffmpeg filters alone. The well-known cartoon AI models (AnimeGAN v2/v3,
# White-box Cartoonization) are free for non-commercial use only, so they are not used here.
# Flat colour: denoise, two bilateral passes and a median, then brightness cut into 6 bands
# (posterizing luma only keeps colours from shifting) and stronger saturation.
# Ink lines: edge detection on a smoothed grey copy, thickened twice, multiplied over the colour.
# tmedian takes the median of 3 frames on both layers, so bands and lines flicker less.
CARTOON = ("hqdn3d=4:3:6:4,format=yuv444p,split[ca][cb];"
           "[ca]bilateral=sigmaS=12:sigmaR=0.25,bilateral=sigmaS=12:sigmaR=0.25,median=radius=2,"
           "tmedian=radius=1,lutyuv=y='trunc(val/40)*40+20',eq=saturation=1.6:contrast=1.15,"
           "format=gbrp[cflat];"
           "[cb]format=gray,smartblur=3:-0.8,tmedian=radius=1,edgedetect=low=0.15:high=0.35,negate,"
           "erosion,erosion,format=gbrp[cink];"
           "[cflat][cink]blend=all_mode=multiply,format=yuv420p")


def filter_graph(layout: str, ass_name: str, dur: float, style: str = "none",
                 crop_x: str = "(iw-ow)/2") -> str:
    """crop_x: the smart layout's window position (reframe.crop_x); centred by default."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    src, pre = "[0:v]", ""
    if style == "cartoon":
        # In the blur layout the frame is shown W wide, so cartoonize at that size: 3x fewer
        # pixels than 1080p and the same look on screen (23 s clip: 37 s instead of 110 s, M5).
        size = f"scale={W}:-2," if layout == "blur" else ""
        pre, src = f"[0:v]{size}{CARTOON}[toon];", "[toon]"
    if layout == "blur":
        video = (f"{pre}{src}split[bg][fg];"
                 f"[bg]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
                 f"boxblur=30:3,eq=brightness=-0.25[bgb];"
                 f"[fg]scale={W}:{H}:force_original_aspect_ratio=decrease[fgs];"
                 f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2-40,fps=30,subtitles=filename={ass_name}[vo]")
    elif layout == "smart":
        # A 4:5 window that follows the action (reframe.py), shown big over the blurred frame.
        video = (f"{pre}{src}split[bg][fg];"
                 f"[bg]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
                 f"boxblur=30:3,eq=brightness=-0.25[bgb];"
                 f"[fg]crop=w='min(iw,ih*4/5)':h=ih:x='{crop_x}':y=0,"
                 f"scale={SMART_W}:{SMART_H}:force_original_aspect_ratio=decrease[fgs];"
                 f"[bgb][fgs]overlay=(W-w)/2:{SMART_Y},fps=30,subtitles=filename={ass_name}[vo]")
    elif layout == "smartfull":
        # A 9:16 window that follows the action: the clip fills the whole screen.
        video = (f"{pre}{src}crop=w='min(iw,ih*9/16)':h=ih:x='{crop_x}':y=0,"
                 f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
                 f"fps=30,subtitles=filename={ass_name}[vo]")
    else:
        video = (f"{pre}{src}scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
                 f"fps=30,subtitles=filename={ass_name}[vo]")
    fade_out = max(dur - 0.15, 0.0)
    audio = (f"[0:a]afade=t=in:d=0.05,afade=t=out:st={fade_out:.3f}:d=0.15,"
             f"loudnorm=I=-14:TP=-1.5:LRA=11[ao]")
    return video + ";" + audio


def ffmpeg_command(src: str, out_name: str, start: float, end: float, ass_name: str,
                   layout: str = "blur", style: str = "none", crop_x: str = "(iw-ow)/2") -> list[str]:
    dur = end - start
    return ["ffmpeg", "-y", "-nostdin", "-v", "error",
            "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", src,
            "-filter_complex", filter_graph(layout, ass_name, dur, style, crop_x),
            "-map", "[vo]", "-map", "[ao]",
            "-c:v", "libx264", "-crf", "21", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
            "-movflags", "+faststart", "-map_metadata", "-1", out_name]


def render_clip(src: str | Path, out_path: Path, start: float, end: float, words: Sequence[Word],
                title: str, language: str, layout: str = "blur", font: str | None = None,
                style: str = "none") -> Path:
    """Write out_path (.mp4) and its .ass captions next to it."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path = out_path.with_suffix(".ass")
    ass_path.write_text(build_ass(words, start, end, title, font or font_for(language), layout),
                        encoding="utf-8")
    # Run inside the output folder so the subtitles filter gets a plain file name
    # (full paths would need filtergraph escaping for ':' and '\\').
    src = str(Path(src).resolve())
    crop_x = "(iw-ow)/2"
    if layout in ("smart", "smartfull"):
        from cliprank.reframe import crop_x as keys_to_x, plan
        crop_x = keys_to_x(plan(src, start, end - start, 4 / 5 if layout == "smart" else 9 / 16))
    cmd = ffmpeg_command(src, out_path.name, start, end, ass_path.name, layout, style, crop_x)
    subprocess.run(cmd, check=True, cwd=out_path.parent, capture_output=True)
    return out_path

