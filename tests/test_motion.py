"""Tests for frame-difference motion gating."""
from __future__ import annotations

import numpy as np

from src.motion import frame_difference, gate_frames


def solid_frame(value: int, size: tuple[int, int] = (64, 48)) -> np.ndarray:
    return np.full((size[1], size[0], 3), value, dtype=np.uint8)


def test_static_frames_are_dropped() -> None:
    frames = [solid_frame(100) for _ in range(10)]
    kept, dropped = gate_frames(frames, threshold=0.5)
    assert kept == [0]
    assert dropped == 90.0


def test_changing_frames_are_kept() -> None:
    frames = [solid_frame(100 + i * 20) for i in range(5)]
    kept, dropped = gate_frames(frames, threshold=0.5)
    assert kept == [0, 1, 2, 3, 4]
    assert dropped == 0.0


def test_large_diff_from_last_kept() -> None:
    # Small drift below threshold accumulates until it crosses the threshold.
    frames = [solid_frame(100), solid_frame(100), solid_frame(200), solid_frame(200)]
    kept, dropped = gate_frames(frames, threshold=10.0)
    assert kept == [0, 2]
    assert dropped == 50.0


def test_empty_input() -> None:
    kept, dropped = gate_frames([], threshold=1.0)
    assert kept == []
    assert dropped == 0.0


def test_frame_difference_zero_for_identical() -> None:
    a = solid_frame(120)
    assert frame_difference(a, a) == 0.0
