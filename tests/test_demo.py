"""Tests for the Gradio demo helpers."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import src.demo as demo


def make_video(path: Path, n_frames: int = 10, fps: float = 5.0) -> None:
    size = (64, 48)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for _ in range(n_frames):
        writer.write(np.full((size[1], size[0], 3), 120, dtype=np.uint8))
    writer.release()


def test_validate_inputs_missing_video() -> None:
    assert demo.validate_inputs(None, "a person") == "Please upload a video first."
    assert demo.validate_inputs("", "a person") == "Please upload a video first."


def test_validate_inputs_missing_file(tmp_path: Path) -> None:
    message = demo.validate_inputs(str(tmp_path / "missing.mp4"), "a person")
    assert message is not None and "not found" in message


def test_validate_inputs_non_video_extension(tmp_path: Path) -> None:
    text = tmp_path / "notes.txt"
    text.write_text("hello")
    message = demo.validate_inputs(str(text), "a person")
    assert message is not None and "not a video" in message


def test_validate_inputs_unreadable_video(tmp_path: Path) -> None:
    fake = tmp_path / "broken.mp4"
    fake.write_bytes(b"not a real video")
    message = demo.validate_inputs(str(fake), "a person")
    assert message is not None and "cannot be read" in message


def test_validate_inputs_empty_query(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    make_video(video)
    message = demo.validate_inputs(str(video), "   ")
    assert message is not None and "type a query" in message


def test_validate_inputs_valid(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    make_video(video)
    assert demo.validate_inputs(str(video), "a person") is None


def test_plot_segments_and_empty_plot() -> None:
    timestamps = np.arange(10, dtype=np.float32)
    curve = np.linspace(0.1, 0.5, 10, dtype=np.float32)
    fig = demo.plot_segments(timestamps, curve, [(2.0, 5.0, 0.5)], "title")
    assert len(fig.axes) == 1
    assert fig.axes[0].get_title() == "title"
    demo.plt.close(fig)
    empty = demo.empty_plot("nothing")
    assert len(empty.axes) == 1
    demo.plt.close(empty)


def test_run_query_packages_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "v.mp4"
    make_video(video)
    indexed = {
        "timestamps": np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        "cache_hit": True,
    }
    curve = np.array([0.1, 0.1, 0.6, 0.6, 0.1], dtype=np.float32)
    monkeypatch.setattr(demo, "index", lambda path, config: indexed)
    monkeypatch.setattr(demo, "score_curve", lambda path, query, config: curve)

    trimmed: list[tuple[float, float]] = []

    def fake_trim(video_path: str, start: float, end: float, out_path: str) -> None:
        trimmed.append((start, end))
        Path(out_path).write_bytes(b"clip")

    monkeypatch.setattr(demo, "trim_clip", fake_trim)
    config = {
        "fps": 1,
        "smooth_window": 1,
        "threshold_ratio": 0.5,
        "nms_iou": 0.5,
        "min_len": 0.0,
        "max_len": 100.0,
    }
    result = demo.run_query(str(video), "a person", top_k=2, config=config, out_dir=str(tmp_path / "clips"))
    assert result["cache_hit"] is True
    assert len(result["clips"]) == len(result["segments"]) >= 1
    assert len(result["table"]) == len(result["segments"])
    assert trimmed == [(s, e) for s, e, _ in result["segments"]]
    assert Path(result["clips"][0]).exists()
    demo.plt.close(result["figure"])
