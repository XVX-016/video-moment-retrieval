"""Tests for the cluster bootstrap helpers."""
from __future__ import annotations

import numpy as np

from src.bootstrap import cluster_bootstrap, paired_bootstrap


def _records():
    # Two videos, three queries each, with distinct ground-truth segments.
    out = []
    for video, base in (("a.mp4", 10.0), ("b.mp4", 40.0)):
        for i in range(3):
            start = base + i * 5.0
            end = start + 2.0
            out.append(
                {
                    "video": video,
                    "query": f"q{i}",
                    "split": "dev",
                    "ground_truth": [start, end],
                    "prediction": [start, end],  # perfect
                    "iou": 1.0,
                }
            )
    return out


def test_seed_reproducibility():
    records = _records()
    a = cluster_bootstrap(records, n_resamples=200, seed=7)
    b = cluster_bootstrap(records, n_resamples=200, seed=7)
    assert a == b


def test_single_video_collapses_interval():
    records = [r for r in _records() if r["video"] == "a.mp4"]
    ci = cluster_bootstrap(records, n_resamples=100, seed=1)
    for metric, vals in ci.items():
        assert vals["ci_lo"] == vals["point"]
        assert vals["ci_hi"] == vals["point"]


def test_perfect_predictions_known_interval():
    records = _records()
    ci = cluster_bootstrap(records, n_resamples=100, seed=1)
    for metric in ("R@1@0.3", "R@1@0.5", "R@1@0.7", "mIoU"):
        assert ci[metric]["point"] == 1.0
        assert ci[metric]["ci_lo"] == 1.0
        assert ci[metric]["ci_hi"] == 1.0


def test_paired_reproducibility():
    records = _records()
    # candidate shifts every prediction one second late -> lower IoU
    cand = []
    for r in records:
        c = dict(r)
        c["prediction"] = [r["ground_truth"][0] + 1.0, r["ground_truth"][1] + 1.0]
        cand.append(c)
    a = paired_bootstrap(records, cand, n_resamples=100, seed=3)
    b = paired_bootstrap(records, cand, n_resamples=100, seed=3)
    assert a == b
    assert a["mIoU"]["ci_hi"] < 0  # candidate is worse
