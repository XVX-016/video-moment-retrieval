"""Tests for the Gradio demo helpers."""
from __future__ import annotations

import json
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


def make_color_video(path: Path, n_frames: int = 10, fps: float = 5.0) -> None:
    """Write a 2-second video: first half red, second half blue (BGR input)."""
    size = (64, 48)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for index in range(n_frames):
        color = (0, 0, 255) if index < n_frames // 2 else (255, 0, 0)
        writer.write(np.full((size[1], size[0], 3), color, dtype=np.uint8))
    writer.release()


def test_extract_frame_returns_rgb_frame_at_time(tmp_path: Path) -> None:
    video = tmp_path / "colors.mp4"
    make_color_video(video)
    early = demo.extract_frame(video, 0.2)
    assert early is not None
    assert early.shape == (48, 64, 3)
    assert early.dtype == np.uint8
    # Frame 1 is red in BGR input -> red channel dominates after RGB conversion.
    assert int(early[:, :, 0].mean()) > 150 and int(early[:, :, 2].mean()) < 100
    late = demo.extract_frame(video, 1.4)
    assert late is not None
    # Frame 7 is blue in BGR input -> blue channel dominates after RGB conversion.
    assert int(late[:, :, 2].mean()) > 150 and int(late[:, :, 0].mean()) < 100


def test_extract_frame_clamps_and_handles_bad_path(tmp_path: Path) -> None:
    video = tmp_path / "colors.mp4"
    make_color_video(video)
    past_end = demo.extract_frame(video, 99.0)
    assert past_end is not None
    assert int(past_end[:, :, 2].mean()) > 150
    negative = demo.extract_frame(video, -5.0)
    assert negative is not None
    assert int(negative[:, :, 0].mean()) > 150
    assert demo.extract_frame(tmp_path / "missing.mp4", 1.0) is None
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    assert demo.extract_frame(broken, 1.0) is None


def test_load_demo_excluded_formats_and_missing(tmp_path: Path) -> None:
    assert demo.load_demo_excluded(tmp_path / "missing.json") == set()
    as_list = tmp_path / "list.json"
    as_list.write_text(json.dumps(["a.mp4", "dir/b.mp4"]), encoding="utf-8")
    assert demo.load_demo_excluded(as_list) == {"a.mp4", "b.mp4"}
    as_object = tmp_path / "object.json"
    as_object.write_text(json.dumps({"excluded": ["c.mp4"]}), encoding="utf-8")
    assert demo.load_demo_excluded(as_object) == {"c.mp4"}


def test_demo_video_choices_filters_excluded(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("a.mp4", "b.mp4", "c.avi"):
        (raw / name).write_bytes(b"video")
    (raw / "notes.txt").write_text("not a video")
    excluded = tmp_path / "excluded.json"
    excluded.write_text(
        json.dumps({"excluded": ["b.mp4", "not_present.mp4"]}), encoding="utf-8"
    )
    assert demo.demo_video_choices(raw, excluded) == ["a.mp4", "c.avi"]
    assert demo.demo_video_choices(tmp_path / "missing", excluded) == []


def test_resolve_demo_video_prefers_upload_and_checks_choice(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("a.mp4", "b.mp4"):
        (raw / name).write_bytes(b"video")
    excluded = tmp_path / "excluded.json"
    excluded.write_text(json.dumps({"excluded": ["b.mp4"]}), encoding="utf-8")
    assert demo.resolve_demo_video("/tmp/upload.mp4", "a.mp4", raw, excluded) == "/tmp/upload.mp4"
    assert demo.resolve_demo_video(None, "a.mp4", raw, excluded) == str(raw / "a.mp4")
    assert demo.resolve_demo_video(None, "b.mp4", raw, excluded) is None
    assert demo.resolve_demo_video(None, None, raw, excluded) is None


def test_segment_peak_time_inside_and_nearest() -> None:
    timestamps = np.arange(5, dtype=np.float32)
    curve = np.array([0.1, 0.2, 0.9, 0.5, 0.4], dtype=np.float32)
    assert demo.segment_peak_time(timestamps, curve, 1.0, 3.0) == 2.0
    assert demo.segment_peak_time(timestamps, curve, 3.0, 4.0) == 3.0
    assert demo.segment_peak_time(timestamps, curve, 4.5, 5.5) == 4.0
    assert demo.segment_peak_time([], [], 1.0, 3.0) == 2.0
    with pytest.raises(ValueError):
        demo.segment_peak_time([0.0, 1.0], [0.1], 0.0, 1.0)


def test_run_query_reports_indexing_progress_only_when_uncached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "v.mp4"
    make_video(video)
    indexed = {
        "timestamps": np.array([0.0, 1.0], dtype=np.float32),
        "cache_hit": False,
    }
    curve = np.array([0.1, 0.9], dtype=np.float32)
    monkeypatch.setattr(demo, "index", lambda path, config: indexed)
    monkeypatch.setattr(demo, "score_curve", lambda path, query, config: curve)
    monkeypatch.setattr(
        demo, "trim_clip", lambda v, s, e, out: Path(out).write_bytes(b"clip")
    )
    config = {
        "fps": 1,
        "smooth_window": 1,
        "threshold_ratio": 0.5,
        "nms_iou": 0.5,
        "min_len": 0.0,
        "max_len": 100.0,
    }
    messages: list[str] = []
    monkeypatch.setattr(demo, "is_cached", lambda path, cfg: False)
    demo.run_query(
        str(video),
        "q",
        1,
        config,
        out_dir=str(tmp_path / "clips"),
        progress=lambda fraction, desc: messages.append(desc),
    )
    assert any("Indexing video" in message for message in messages)

    messages.clear()
    monkeypatch.setattr(demo, "is_cached", lambda path, cfg: True)
    demo.run_query(
        str(video),
        "q",
        1,
        config,
        out_dir=str(tmp_path / "clips2"),
        progress=lambda fraction, desc: messages.append(desc),
    )
    assert not any("Indexing video" in message for message in messages)
    assert any("cached" in message.lower() for message in messages)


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
    assert len(result["frames"]) == len(result["segments"])
    assert result["frames"][0] is not None
    assert len(result["peak_times"]) == len(result["segments"])
    assert trimmed == [(s, e) for s, e, _ in result["segments"]]
    assert Path(result["clips"][0]).exists()
    demo.plt.close(result["figure"])
