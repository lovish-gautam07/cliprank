import json

import pytest

from cliprank.fetch import fetch, parse_youtube_id, slugify

ID = "dQw4w9WgXcQ"


@pytest.mark.parametrize("text", [
    ID,
    f"https://www.youtube.com/watch?v={ID}",
    f"https://www.youtube.com/watch?v={ID}&t=42s&list=PL123",
    f"https://m.youtube.com/watch?feature=share&v={ID}",
    f"https://youtu.be/{ID}?si=abc",
    f"youtu.be/{ID}",
    f"https://www.youtube.com/shorts/{ID}",
    f"https://www.youtube.com/embed/{ID}",
    f"https://www.youtube.com/live/{ID}?feature=share",
])
def test_parse_youtube_id_accepts_common_forms(text):
    assert parse_youtube_id(text) == ID


@pytest.mark.parametrize("text", [
    "",
    "hello",
    "https://vimeo.com/123456789",
    f"https://evil.example.com/watch?v={ID}",
    f"https://youtube.com.evil.example/watch?v={ID}",
    "https://www.youtube.com/watch?v=short",
    "https://www.youtube.com/@somechannel",
])
def test_parse_youtube_id_rejects_other_input(text):
    assert parse_youtube_id(text) is None


def test_slugify():
    assert slugify("My Test Video (final) v2") == "my-test-video-final-v2"
    assert slugify("!!!") == "video"


def test_local_file_gets_its_own_run_folder(tiny_video, tmp_path):
    source, run_dir = fetch(str(tiny_video), tmp_path / "runs")
    assert run_dir.name == "local-my-test-video"
    assert source.heatmap is None
    assert source.duration_s == pytest.approx(4.0, abs=0.1)
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["video_path"] == str(tiny_video.resolve())


def test_bad_input_raises(tmp_path):
    with pytest.raises(ValueError):
        fetch("not a link", tmp_path / "runs")
