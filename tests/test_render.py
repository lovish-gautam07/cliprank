import json
import subprocess

import pytest

from cliprank.render import (ass_escape, ass_time, build_ass, caption_chunks, ffmpeg_command, filter_graph,
                             fit_title, make_title, padded_bounds, render_clip)
from cliprank.transcript import Sentence, Word


def words(text, start=0.0, step=0.3):
    return [Word(start + i * step, start + i * step + 0.25, t) for i, t in enumerate(text.split())]


def test_ass_time_format():
    assert ass_time(0) == "0:00:00.00"
    assert ass_time(61.257) == "0:01:01.26"
    assert ass_time(3725.5) == "1:02:05.50"
    assert ass_time(-1) == "0:00:00.00"


def test_ass_escape_neutralises_override_tags():
    assert ass_escape("a {\\b1} b\\N c\n d") == "a (/b1) b/N c d"


def test_chunks_have_at_most_three_words_and_break_at_punctuation():
    chunks = caption_chunks(words("one two three four five. six seven"))
    assert [len(c) for c in chunks] == [3, 2, 2]
    assert chunks[1][-1].text == "five."


def test_chunks_break_on_a_pause():
    ws = words("a b") + words("c d", start=5.0)
    assert [[w.text for w in c] for c in caption_chunks(ws)] == [["a", "b"], ["c", "d"]]


def test_ass_has_title_and_one_highlighted_event_per_word():
    ws = words("hello big world again", start=10.0)
    ass = build_ass(ws, clip_start=10.0, clip_end=12.0, title="My {title}", font="Arial Black")
    events = [l for l in ass.splitlines() if l.startswith("Dialogue: 1")]
    assert len(events) == 4
    assert "Title,,0,0,0,,My (title)" in ass
    # Times are relative to the clip start, and each event highlights exactly one word.
    assert events[0].startswith("Dialogue: 1,0:00:00.00,")
    assert all(e.count("\\c&H0000D7FF&") == 1 for e in events)


def test_words_outside_the_clip_are_not_captioned():
    ws = words("before inside after", start=0.0, step=2.0)
    ass = build_ass(ws, clip_start=1.9, clip_end=2.5, title="", font="Arial Black")
    events = [l for l in ass.splitlines() if l.startswith("Dialogue")]
    assert len(events) == 1 and "inside" in events[0]


def test_padding_does_not_reach_neighbouring_words():
    ws = [Word(0.0, 1.0, "a"), Word(1.1, 2.0, "b"), Word(2.1, 3.0, "c")]
    start, end = padded_bounds(ws, 1.1, 2.0, duration=10.0)
    assert 1.0 < start < 1.1 and 2.0 < end < 2.1


def test_padding_stays_inside_the_video():
    ws = [Word(0.05, 1.0, "a")]
    assert padded_bounds(ws, 0.05, 1.0, duration=1.1) == pytest.approx((0.0, 1.1))


def test_title_prefers_a_hook_and_shortens_long_lines():
    plain = Sentence(words("the weather was nice."))
    hook = Sentence(words("why do you never save money?"))
    assert make_title([plain, hook]) == "why do you never save money?"
    long = Sentence(words("this is a very long opening sentence that keeps going and going."))
    assert make_title([long]) == "this is a very long opening sentence that…"
    assert make_title([]) == ""


def test_title_cuts_at_a_clause_instead_of_mid_phrase():
    s = Sentence(words("The whole movement was caught on CCTV, which is rather shocking to watch "
                       "and occurred at 8 .41pm."))
    assert make_title([s]) == "The whole movement was caught on CCTV"


def test_title_prefers_a_complete_sentence_over_a_cut_one():
    long = Sentence(words("This curve had a reduction of speed down to 80 kilometers an hour or "
                          "111 miles per hour for the next stretch."))
    short = Sentence(words("There the driver misses their normal braking point."))
    assert make_title([long, short]) == "There the driver misses their normal braking point"


def test_title_skips_a_bare_three_word_question():
    agree = Sentence(words("Do you agree?"))
    story = Sentence(words("It is the 28th of January 2006."))
    assert make_title([agree, story]) == "It is the 28th of January 2006"


def test_fit_title_skips_fragments_too_short_or_too_long():
    assert fit_title("The disaster.", 9) is None
    assert fit_title("Romeo and Juliet were never meant to survive the final act of the play", 9) is None
    assert fit_title("It is the 24th of July, 2013.", 9) == "It is the 24th of July, 2013"


def test_ffmpeg_command_seeks_and_strips_metadata():
    cmd = ffmpeg_command("/v/src.mp4", "clip_01.mp4", 12.0, 42.5, "clip_01.ass", "crop")
    assert cmd[cmd.index("-ss") + 1] == "12.000" and cmd[cmd.index("-t") + 1] == "30.500"
    assert "-map_metadata" in cmd and cmd[-1] == "clip_01.mp4"
    with pytest.raises(ValueError):
        ffmpeg_command("/v/src.mp4", "x.mp4", 0, 1, "x.ass", "zoom")


def test_cartoon_style_runs_before_the_layout():
    g = filter_graph("blur", "c.ass", 10.0, "cartoon")
    assert g.startswith("[0:v]scale=1080:-2,hqdn3d") and "[toon]split[bg][fg]" in g and "edgedetect" in g
    assert "[toon]" not in filter_graph("blur", "c.ass", 10.0)
    with pytest.raises(ValueError):
        filter_graph("blur", "c.ass", 10.0, "anime")


@pytest.mark.parametrize("layout, style", [("blur", "none"), ("crop", "none"), ("smart", "none"), ("smartfull", "none"),
                                           ("blur", "cartoon"), ("crop", "cartoon")])
def test_render_makes_a_vertical_clip(tiny_video, tmp_path, layout, style):
    out = render_clip(tiny_video, tmp_path / "out" / "clip_01.mp4", 1.0, 3.0,
                      words("testing one two three", start=1.0, step=0.4), "Test title", "en", layout,
                      style=style)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration",
         "-of", "json", str(out)], capture_output=True, text=True, check=True).stdout)
    video = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1920)
    assert any(s["codec_type"] == "audio" for s in probe["streams"])
    assert float(probe["format"]["duration"]) == pytest.approx(2.0, abs=0.15)
    assert out.with_suffix(".ass").exists()
