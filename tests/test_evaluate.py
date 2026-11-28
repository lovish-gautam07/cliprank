import json

import numpy as np
import pandas as pd
import pytest

from cliprank.candidates import Candidate
from cliprank.evaluate import (bootstrap_ci, evaluate_video, format_results, grades, hit, ndcg,
                               read_video_list, run_eval, true_peaks)
from cliprank.features import FEATURE_NAMES


def heatmap(values, duration):
    step = duration / len(values)
    return [[i * step, (i + 1) * step, v] for i, v in enumerate(values)]


def test_true_peaks_ignore_the_intro():
    # 600 s video -> cut-off 60 s; bucket 0..60 has the highest value but must be ignored.
    buckets = heatmap([1.0, 0.2, 0.9, 0.3, 0.8, 0.1, 0.7, 0.0, 0.0, 0.0], 600)
    assert true_peaks(buckets, 600) == [(120, 180), (240, 300), (360, 420)]


def test_grades_follow_the_quantile_cuts():
    g = grades(np.linspace(1, 0, 100))
    assert [int((g == k).sum()) for k in (4, 3, 2, 1, 0)] == [5, 10, 15, 20, 50]
    assert g[0] == 4 and g[-1] == 0


def test_hit_needs_a_real_overlap():
    peaks = [(100, 110)]
    assert hit([Candidate(90, 101, 0, 0)], peaks) == 1.0
    assert hit([Candidate(110, 140, 0, 0)], peaks) == 0.0   # touching is not overlapping
    assert hit([], peaks) == 0.0


def test_ndcg_bounds():
    all_g = np.array([4, 3, 0, 0, 1])
    assert ndcg(np.array([4, 3, 1]), all_g) == pytest.approx(1.0)
    assert ndcg(np.array([0, 0, 0]), all_g) == 0.0
    assert 0 < ndcg(np.array([1, 0, 4]), all_g) < 1


def synthetic_table(n=60, seed=0):
    """Back-to-back 30 s candidates after a 100 s intro; heat rises with 'energy'."""
    rng = np.random.default_rng(seed)
    start = 100 + 30.0 * np.arange(n)
    data = {"start": start, "end": start + 30, "first": np.arange(n), "last": np.arange(n)}
    for name in FEATURE_NAMES:
        data[name] = rng.normal(size=n)
    data["heat"] = 1 / (1 + np.exp(-data["energy"]))
    return pd.DataFrame(data), 100 + 30.0 * n


def test_a_feature_that_drives_the_heat_matches_the_oracle():
    table, duration = synthetic_table()
    buckets = [[r.start, r.end, r.heat] for r in table.itertuples()]
    res = evaluate_video(table, buckets, duration, np.random.default_rng(0))
    assert res["heatmap (oracle)"]["ndcg"] == pytest.approx(1.0)
    assert res["only energy"]["ndcg"] == pytest.approx(1.0)
    assert res["only energy"]["hit"] == 1.0
    assert res["random (1000 draws)"]["ndcg"] < 0.5


def test_bootstrap_ci():
    rng = np.random.default_rng(0)
    assert bootstrap_ci(np.full(10, 0.3), rng) == pytest.approx((0.3, 0.3))
    lo, hi = bootstrap_ci(np.arange(100, dtype=float), rng)
    assert lo < 49.5 < hi
    # With two groups the resampled means can only be 0, 0.5 or 1.
    lo, hi = bootstrap_ci(np.array([0.0, 0.0, 1.0, 1.0]), rng, groups=np.array(["a", "a", "b", "b"]))
    assert (lo, hi) == (0.0, 1.0)


def test_run_eval_end_to_end(tmp_path):
    (tmp_path / "features").mkdir()
    meta = {}
    for i, vid in enumerate(["vidAAAAAAAA", "vidBBBBBBBB"]):
        table, duration = synthetic_table(seed=i)
        table.to_parquet(tmp_path / "features" / f"{vid}.parquet", index=False)
        meta[vid] = {"channel": f"ch{i}", "duration_s": duration, "language": "en",
                     "buckets": [[r.start, r.end, r.heat] for r in table.itertuples()]}
    (tmp_path / "heatmaps.json").write_text(json.dumps(meta))
    res = run_eval(tmp_path, seed=1)
    assert res["n_videos"] == 2 and res["n_channels"] == 2
    assert "rules - random (1000 draws), ndcg" in res["paired"]
    text = format_results(res)
    assert "| heatmap (oracle) | 1.00 |" in text


def test_read_video_list_skips_comments(tmp_path):
    f = tmp_path / "v.txt"
    f.write_text("# header\nabcdefghijk  # note\n\n  lmnopqrstuv\n")
    assert read_video_list(f) == ["abcdefghijk", "lmnopqrstuv"]
