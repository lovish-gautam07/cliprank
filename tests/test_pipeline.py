import json

import pytest

from cliprank import pipeline
from cliprank.cli import main as cli_main
from cliprank.fetch import Source
from cliprank.pipeline import Settings, choose_scorer, rerender, run
from cliprank.transcript import Transcript, Word


def fake_transcript(*args, cache_dir=None, **kwargs):
    # Four short "sentences" across the 4-second test video.
    texts = ["Why does this work?", "Because we tested it.", "And then it rendered.", "The end."]
    words, t = [], 0.1
    for text in texts:
        for token in text.split():
            words.append(Word(t, t + 0.2, token))
            t += 0.25
        t += 0.2
    tr = Transcript(language="en", model="small", words=words)
    if cache_dir:
        (cache_dir / "transcript.small.json").write_text(tr.to_json())
    return tr


def test_choose_scorer():
    with_heat = Source("a", "/x.mp4", "t", 100, heatmap=[[0, 1, 0.5]])
    without = Source("b", "/x.mp4", "t", 100)
    assert choose_scorer("auto", with_heat) == "heatmap"
    assert choose_scorer("auto", without) == "rules"
    assert choose_scorer("rules", with_heat) == "rules"
    with pytest.raises(ValueError):
        choose_scorer("heatmap", without)


def test_run_end_to_end_on_a_local_file(tiny_video, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "transcribe", fake_transcript)
    settings = Settings(top=2, min_s=0.5, max_s=1.5, layout="crop")
    result = run(str(tiny_video), tmp_path / "runs", settings)

    run_dir = tmp_path / "runs" / "local-my-test-video"
    saved = json.loads((run_dir / "clips.json").read_text())
    assert saved["scorer"] == "rules" and not saved["has_heatmap"]
    assert saved["intro_skipped_s"] == 2.0     # capped at half of the 4 s video
    assert 1 <= len(saved["clips"]) <= 2
    assert all(clip["start"] >= 2.0 - 0.15 for clip in saved["clips"])
    for clip in saved["clips"]:
        assert (run_dir / clip["file"]).exists()
        assert 0.5 <= clip["duration"] <= 2.1
    assert set(saved["timings_s"]) == {"fetch", "transcribe", "rank", "render"}
    assert result["clips"] == saved["clips"]


def test_rerender_uses_edited_titles(tiny_video, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "transcribe", fake_transcript)
    run(str(tiny_video), tmp_path / "runs", Settings(top=1, min_s=0.5, max_s=1.5, layout="crop"))
    clips_json = tmp_path / "runs" / "local-my-test-video" / "clips.json"
    data = json.loads(clips_json.read_text())
    data["clips"][0]["title"] = "My own title"
    clips_json.write_text(json.dumps(data))
    rerender(clips_json)
    ass = (clips_json.parent / "clips" / "clip_01.ass").read_text()
    assert "My own title" in ass


def test_cli_reports_bad_input(tmp_path, capsys):
    assert cli_main(["run", "definitely not a link", "--out", str(tmp_path)]) == 2
    assert "not a local file or a YouTube link" in capsys.readouterr().err
