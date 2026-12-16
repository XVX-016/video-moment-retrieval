"""Turn a score curve into ranked time segments."""
from __future__ import annotations

from typing import Sequence

import numpy as np

# Curves flatter than this are treated as having no peak.
_FLAT_EPS = 1e-6


def smooth(scores: Sequence[float], window: int) -> np.ndarray:
    """Smooth the score curve with a moving average of ``window`` samples.

    Edge samples are repeated so peaks at the start or end are not pulled down.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    array = np.asarray(scores, dtype=np.float32)
    if array.size == 0 or window == 1:
        return array.copy()
    left = (window - 1) // 2
    right = window - 1 - left
    padded = np.pad(array, (left, right), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def mean_curves(curves: Sequence[Sequence[float]]) -> np.ndarray:
    """Average several score curves of equal length (E7 mean-clauses variant)."""
    if not curves:
        raise ValueError("at least one curve is required")
    arrays = [np.asarray(curve, dtype=np.float32) for curve in curves]
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("curves must be one-dimensional")
    length = arrays[0].shape[0]
    if any(array.shape[0] != length for array in arrays):
        raise ValueError("all curves must have the same length")
    return np.mean(np.stack(arrays, axis=0), axis=0).astype(np.float32)


def temporal_iou(
    a_start: float, a_end: float, b_start: float, b_end: float
) -> float:
    """Return temporal intersection-over-union of two [start, end] segments."""
    intersection = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = (a_end - a_start) + (b_end - b_start) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def _fit_length(
    start: float, end: float, center: float, min_len: float, max_len: float, bound: float
) -> tuple[float, float]:
    """Resize a segment around ``center`` to [min_len, max_len] and clip to bounds."""
    length = end - start
    if length < min_len:
        start = center - min_len / 2.0
        end = center + min_len / 2.0
    elif length > max_len:
        start = center - max_len / 2.0
        end = center + max_len / 2.0
    if start < 0:
        end = min(bound, end - start)
        start = 0.0
    if end > bound:
        start = max(0.0, start - (end - bound))
        end = bound
    return start, end


def locate(
    scores: Sequence[float],
    fps: float,
    threshold_ratio: float,
    top_k: int,
    nms_iou: float,
    min_len: float,
    max_len: float,
) -> list[tuple[float, float, float]]:
    """Return top-k (start, end, score) segments for a score curve.

    Repeats up to ``top_k`` times: find the highest remaining peak, expand to
    the contiguous region above ``peak - threshold_ratio * (peak - mean)``,
    mask that region out and apply temporal NMS against accepted segments.
    A near-flat curve has no peak and returns an empty list.
    """
    if fps <= 0:
        raise ValueError("fps must be > 0")
    if min_len < 0 or max_len <= 0 or min_len > max_len:
        raise ValueError("require 0 <= min_len <= max_len and max_len > 0")
    if not 0.0 <= threshold_ratio <= 1.0:
        raise ValueError("threshold_ratio must be between 0 and 1")
    curve = np.asarray(scores, dtype=np.float32)
    n = len(curve)
    if n == 0 or top_k <= 0:
        return []
    if not np.all(np.isfinite(curve)):
        raise ValueError("scores must be finite")
    if float(curve.max() - curve.min()) < _FLAT_EPS:
        return []

    mean = float(curve.mean())
    bound = n / fps
    work = curve.copy()
    accepted: list[tuple[float, float, float]] = []
    for _ in range(top_k):
        peak_idx = int(np.argmax(work))
        peak = float(work[peak_idx])
        if not np.isfinite(peak) or peak <= mean:
            break
        level = peak - threshold_ratio * (peak - mean)
        left = peak_idx
        while left > 0 and work[left - 1] >= level:
            left -= 1
        right = peak_idx
        while right < n - 1 and work[right + 1] >= level:
            right += 1
        work[left : right + 1] = -np.inf
        start, end = _fit_length(
            left / fps, (right + 1) / fps, peak_idx / fps, min_len, max_len, bound
        )
        if end <= start:
            continue
        if any(temporal_iou(start, end, s, e) > nms_iou for s, e, _ in accepted):
            continue
        accepted.append((float(start), float(end), peak))
    accepted.sort(key=lambda item: item[2], reverse=True)
    return accepted
