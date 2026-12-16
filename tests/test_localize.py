"""Tests for smoothing, temporal IoU and segment localisation."""
from __future__ import annotations

import numpy as np
import pytest

import src.pipeline as pipeline
from src.localize import locate, mean_curves, smooth, temporal_iou

# locate defaults for tests: 1 fps, ratio 0.5, no length limits.
DEFAULTS = dict(fps=1.0, threshold_ratio=0.5, top_k=3, nms_iou=0.5, min_len=0.0, max_len=1000.0)


def curve_with_peaks(length: int, peaks: dict[int, float], base: float = 0.1) -> np.ndarray:
    """Return a low base curve with raised peaks (dictionary index -> value)."""
    curve = np.full(length, base, dtype=np.float32)
    for index, value in peaks.items():
        curve[index] = value
    return curve


def test_smooth_flat_curve_stays_flat() -> None:
    out = smooth([0.2] * 10, window=3)
    assert np.allclose(out, 0.2)


def test_smooth_reduces_spike_and_keeps_length_and_edges() -> None:
    scores = [0.5, 0.0, 0.0, 0.0, 0.0]
    out = smooth(scores, window=3)
    assert out.shape == (5,)
    assert out[0] == pytest.approx((0.5 + 0.5 + 0.0) / 3)
    assert out[1] == pytest.approx((0.5 + 0.0 + 0.0) / 3)
    assert out[0] > out[1]


def test_smooth_window_one_and_invalid() -> None:
    scores = [0.1, 0.3, 0.2]
    assert np.allclose(smooth(scores, 1), scores)
    with pytest.raises(ValueError):
        smooth(scores, 0)


def test_mean_curves_averages_and_validates() -> None:
    out = mean_curves([[1.0, 0.0], [0.0, 1.0]])
    assert np.allclose(out, [0.5, 0.5])
    assert out.dtype == np.float32
    assert np.allclose(mean_curves([[2.0, 4.0]]), [2.0, 4.0])
    with pytest.raises(ValueError):
        mean_curves([])
    with pytest.raises(ValueError):
        mean_curves([[1.0, 2.0], [1.0]])


def test_temporal_iou_cases() -> None:
    assert temporal_iou(0, 2, 5, 7) == 0.0
    assert temporal_iou(2, 6, 2, 6) == 1.0
    # containment: [2, 4] inside [0, 6] -> 2 / 6
    assert temporal_iou(2, 4, 0, 6) == pytest.approx(2 / 6)
    assert temporal_iou(0, 3, 1, 4) == pytest.approx(2 / 4)


def test_single_peak() -> None:
    curve = np.full(60, 0.05, dtype=np.float32)
    curve[20:28] = 0.5
    segments = locate(curve, **{**DEFAULTS, "top_k": 1})
    assert len(segments) == 1
    start, end, score = segments[0]
    assert score == pytest.approx(0.5)
    assert start == pytest.approx(20.0)
    assert end == pytest.approx(28.0)


def test_two_peaks_ranked_by_score() -> None:
    curve = curve_with_peaks(60, {10: 0.4, 40: 0.7}, base=0.05)
    curve[11] = 0.6
    curve[41] = 0.9
    segments = locate(curve, **{**DEFAULTS, "top_k": 2, "min_len": 2.0})
    assert len(segments) == 2
    assert segments[0][2] >= segments[1][2]
    assert segments[0][2] == pytest.approx(0.9)
    assert segments[1][2] == pytest.approx(0.6)
    # highest peak comes from the second bump around 40 s
    assert segments[0][0] <= 41.0 <= segments[0][1]


def test_flat_curve_returns_empty() -> None:
    assert locate(np.full(30, 0.12), **DEFAULTS) == []
    assert locate([], **DEFAULTS) == []


def test_peak_at_left_edge_is_clipped() -> None:
    curve = curve_with_peaks(20, {0: 0.8}, base=0.05)
    segments = locate(curve, **{**DEFAULTS, "top_k": 1, "min_len": 5.0})
    assert len(segments) == 1
    start, end, score = segments[0]
    assert start == 0.0
    assert end >= 0.0 and end <= 20.0
    assert end - start == pytest.approx(5.0)
    assert score == pytest.approx(0.8)


def test_peak_at_right_edge_is_clipped() -> None:
    curve = curve_with_peaks(20, {19: 0.8}, base=0.05)
    segments = locate(curve, **{**DEFAULTS, "top_k": 1, "min_len": 5.0})
    assert len(segments) == 1
    start, end, score = segments[0]
    assert end == pytest.approx(20.0)
    assert start == pytest.approx(15.0)
    assert 0.0 <= start < end


def test_min_and_max_length() -> None:
    narrow = curve_with_peaks(40, {20: 0.9}, base=0.05)
    short = locate(narrow, **{**DEFAULTS, "top_k": 1, "min_len": 6.0})
    assert short[0][1] - short[0][0] == pytest.approx(6.0)

    wide = np.full(100, 0.05, dtype=np.float32)
    wide[10:80] = 0.8
    capped = locate(wide, **{**DEFAULTS, "top_k": 1, "min_len": 2.0, "max_len": 20.0})
    assert capped[0][1] - capped[0][0] == pytest.approx(20.0)


def test_all_segments_within_bounds() -> None:
    curve = curve_with_peaks(50, {0: 0.9, 25: 0.7, 49: 0.8}, base=0.05)
    segments = locate(
        curve, **{**DEFAULTS, "top_k": 3, "min_len": 6.0, "max_len": 15.0}
    )
    assert len(segments) == 3
    for start, end, score in segments:
        assert 0.0 <= start < end <= 50.0
        assert 6.0 - 1e-6 <= end - start <= 15.0 + 1e-6
    scores = [item[2] for item in segments]
    assert scores == sorted(scores, reverse=True)


def test_invalid_arguments() -> None:
    curve = [0.1, 0.5, 0.1]
    with pytest.raises(ValueError):
        locate(curve, **{**DEFAULTS, "fps": 0})
    with pytest.raises(ValueError):
        locate(curve, **{**DEFAULTS, "min_len": 5.0, "max_len": 2.0})
    with pytest.raises(ValueError):
        locate(curve, **{**DEFAULTS, "threshold_ratio": 1.5})
    with pytest.raises(ValueError):
        locate([0.1, float("nan"), 0.2], **DEFAULTS)


def test_pipeline_search_smooths_and_locates(monkeypatch: pytest.MonkeyPatch) -> None:
    curve = np.full(60, 0.05, dtype=np.float32)
    curve[20:26] = 0.6
    monkeypatch.setattr(pipeline, "score_curve", lambda video, query, config: curve)
    config = {
        "fps": 1,
        "smooth_window": 3,
        "threshold_ratio": 0.5,
        "top_k": 2,
        "nms_iou": 0.5,
        "min_len": 2.0,
        "max_len": 30.0,
    }
    segments = pipeline.search("video.mp4", "a person", config)
    assert len(segments) >= 1
    start, end, score = segments[0]
    assert start <= 20.0 and end >= 26.0
    assert score == pytest.approx(0.6, abs=0.1)
