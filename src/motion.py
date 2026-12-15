"""Frame-differencing motion gating."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

# Small grayscale thumbnails used for fast frame comparison.
_GATE_SIZE = (64, 36)


def _fingerprint(frame: np.ndarray) -> np.ndarray:
    """Return a small grayscale float thumbnail of an RGB frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, _GATE_SIZE, interpolation=cv2.INTER_AREA)
    return small.astype(np.float32)


def frame_difference(prev: np.ndarray, curr: np.ndarray) -> float:
    """Return mean absolute difference between two frames' thumbnails."""
    return float(np.mean(np.abs(_fingerprint(curr) - _fingerprint(prev))))


def gate_frames(
    frames: Sequence[np.ndarray], threshold: float
) -> tuple[list[int], float]:
    """Keep frames whose mean absolute difference from the last kept frame
    (on downscaled grayscale thumbnails) is at least ``threshold``.

    The first frame is always kept. Returns (kept_indices, percent_dropped).
    """
    if not frames:
        return [], 0.0
    kept: list[int] = [0]
    last = _fingerprint(frames[0])
    for index in range(1, len(frames)):
        current = _fingerprint(frames[index])
        diff = float(np.mean(np.abs(current - last)))
        if diff >= threshold:
            kept.append(index)
            last = current
    dropped_pct = 100.0 * (1.0 - len(kept) / len(frames))
    return kept, dropped_pct
