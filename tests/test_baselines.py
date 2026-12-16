"""Tests for reference baselines and peak diagnostics."""
from __future__ import annotations

import numpy as np

from src.baselines import baseline_records, baseline_row, baseline_table
from src.diagnostics import chance_fraction


def _records():
    return [
        {
            "video": "v1.mp4",
            "query": "q1",
            "split": "dev",
            "ground_truth": [10.0, 20.0],
            "prediction": [10.0, 20.0],
            "iou": 1.0,
        },
        {
            "video": "v2.mp4",
            "query": "q2",
            "split": "test",
            "ground_truth": [0.0, 5.0],
            "prediction": [0.0, 5.0],
            "iou": 1.0,
        },
    ]


def test_whole_baseline_uses_video_duration() -> None:
    durations = {"v1.mp4": 100.0, "v2.mp4": 50.0}
    draws = baseline_records(_records(), "whole", durations)
    assert len(draws) == 1
    # v1 prediction [0, 100] vs GT [10, 20] -> IoU 10 / 100
    assert draws[0][0]["prediction"] == [0.0, 100.0]
    assert abs(draws[0][0]["iou"] - 0.1) < 1e-9
    # v2 prediction [0, 50] vs GT [0, 5] -> IoU 5 / 50
    assert abs(draws[0][1]["iou"] - 0.1) < 1e-9


def test_centre_baseline_uses_median_gt_length() -> None:
    durations = {"v1.mp4": 100.0, "v2.mp4": 50.0}
    draws = baseline_records(_records(), "centre", durations)
    # median GT length = (10 + 5) / 2 = 7.5
    assert draws[0][0]["prediction"] == [46.25, 53.75]
    assert draws[0][1]["prediction"] == [21.25, 28.75]


def test_random_baseline_is_seeded_and_in_bounds() -> None:
    durations = {"v1.mp4": 100.0, "v2.mp4": 50.0}
    a = baseline_records(_records(), "random", durations, seed=7, n_draws=3)
    b = baseline_records(_records(), "random", durations, seed=7, n_draws=3)
    assert a == b
    assert len(a) == 3
    for draw in a:
        for record in draw:
            start, end = record["prediction"]
            assert 0.0 <= start <= end <= durations[record["video"]] + 1e-9
            assert abs((end - start) - 7.5) < 1e-9


def test_baseline_row_splits_are_separate() -> None:
    durations = {"v1.mp4": 100.0, "v2.mp4": 50.0}
    dev = baseline_row(_records(), "whole", durations, "dev", n_resamples=50)
    test = baseline_row(_records(), "whole", durations, "test", n_resamples=50)
    assert dev["n_queries"] == 1 and test["n_queries"] == 1
    assert dev["mIoU"] == 0.1 and test["mIoU"] == 0.1
    # A single video per split collapses the interval to the point value.
    assert dev["mIoU_ci_lo"] == dev["mIoU"] == dev["mIoU_ci_hi"]
    assert test["mIoU_ci_lo"] == test["mIoU"] == test["mIoU_ci_hi"]


def test_baseline_table_has_six_rows() -> None:
    durations = {"v1.mp4": 100.0, "v2.mp4": 50.0}
    rows = baseline_table(_records(), durations, n_draws=5, n_resamples=20)
    assert [(r["method"], r["split"]) for r in rows] == [
        ("random", "dev"),
        ("random", "test"),
        ("whole", "dev"),
        ("whole", "test"),
        ("centre", "dev"),
        ("centre", "test"),
    ]


def test_chance_fraction_exact_counts() -> None:
    timestamps = np.arange(0.0, 20.0, 1.0)  # 20 sampled timestamps
    assert chance_fraction(timestamps, 0.0, 9.0) == 0.5
    assert chance_fraction(timestamps, 5.5, 7.2) == 2 / 20
    assert chance_fraction(timestamps, 30.0, 40.0) == 0.0
    assert chance_fraction([], 0.0, 5.0) == 0.0
