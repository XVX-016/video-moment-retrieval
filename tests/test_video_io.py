"""Tests for frame sampling and clip trimming."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.annotations import video_metadata
from src.video_io import sample_frames, trim_clip


def make_video(path: Path, fps: float, n_frames: int, size: tuple[int, int] = (64, 48)) -> None:
    """Write a synthetic video whose frame value encodes the frame index."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), min(255, 10 + i * 10), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_sample_frames_timestamps_and_rgb(tmp_path: Path) -> None:
    video = tmp_path / "sample.mp4"
    make_video(video, fps=5.0, n_frames=10)  # 2 seconds
    samples = list(sample_frames(str(video), fps=2.0))
    timestamps = [t for t, _ in samples]
    assert len(timestamps) == 4
    for k, t in enumerate(timestamps):
        assert abs(t - k / 2.0) <= 1.0 / 2.0 + 1e-6
    for _, frame in samples:
        assert frame.ndim == 3 and frame.shape[2] == 3
        # Grey frames stay roughly neutral after video compression.
        pixel = frame[0, 0].astype(int)
        assert abs(pixel[0] - pixel[1]) <= 5 and abs(pixel[1] - pixel[2]) <= 5
    # Later samples come from later (brighter) source frames.
    means = [float(frame.mean()) for _, frame in samples]
    assert means == sorted(means) and means[-1] > means[0]


def test_sample_frames_integer_fps(tmp_path: Path) -> None:
    video = tmp_path / "sample.mp4"
    make_video(video, fps=5.0, n_frames=15)  # 3 seconds
    timestamps = [t for t, _ in sample_frames(str(video), fps=1.0)]
    assert timestamps == pytest.approx([0.0, 1.0, 2.0], abs=1e-6)


def test_sample_frames_invalid(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(sample_frames(str(tmp_path / "missing.mp4"), fps=1.0))
    video = tmp_path / "sample.mp4"
    make_video(video, fps=5.0, n_frames=5)
    with pytest.raises(ValueError):
        list(sample_frames(str(video), fps=0))


def test_trim_clip_duration(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    make_video(video, fps=10.0, n_frames=100)  # 10 seconds
    out = tmp_path / "clips" / "trim.mp4"
    trim_clip(str(video), 2.0, 5.5, str(out))
    assert out.exists()
    meta = video_metadata(out)
    assert abs(meta["duration"] - 3.5) <= 0.2
    assert meta["width"] == 64 and meta["height"] == 48


def test_trim_clip_invalid(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    make_video(video, fps=5.0, n_frames=5)
    with pytest.raises(ValueError):
        trim_clip(str(video), 2.0, 1.0, str(tmp_path / "x.mp4"))
    with pytest.raises(ValueError):
        trim_clip(str(video), -1.0, 1.0, str(tmp_path / "x.mp4"))
