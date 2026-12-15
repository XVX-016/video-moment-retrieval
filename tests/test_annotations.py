"""Tests for annotation validation using a tiny synthetic video."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.annotations import (
    load_annotations,
    save_annotations,
    scan_videos,
    total_size_gb,
    validate_annotations,
    validate_entry,
    video_metadata,
)


@pytest.fixture()
def tiny_video(tmp_path: Path) -> Path:
    """Create a 64x48, 5 fps, 1-second video."""
    raw = tmp_path / "raw"
    raw.mkdir()
    path = raw / "tiny.mp4"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 48)
    )
    for _ in range(5):
        frame = np.full((48, 64, 3), 100, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_video_metadata(tiny_video: Path) -> None:
    meta = video_metadata(tiny_video)
    assert meta["fps"] == pytest.approx(5.0, abs=0.1)
    assert meta["width"] == 64
    assert meta["height"] == 48
    assert meta["duration"] == pytest.approx(1.0, abs=0.25)


def test_scan_videos(tiny_video: Path) -> None:
    videos = scan_videos(tiny_video.parent)
    assert [v["video"] for v in videos] == ["tiny.mp4"]
    assert total_size_gb(tiny_video.parent) > 0


def test_valid_entry(tiny_video: Path) -> None:
    videos = {v["video"]: v for v in scan_videos(tiny_video.parent)}
    entry = {
        "video": "tiny.mp4",
        "query": "a person walks",
        "start": 0.2,
        "end": 0.8,
        "split": "dev",
    }
    assert validate_entry(entry, videos) == []


@pytest.mark.parametrize(
    "override, expected",
    [
        ({"video": "missing.mp4"}, "not found"),
        ({"query": "   "}, "empty query"),
        ({"split": "train"}, "invalid split"),
        ({"start": 0.8, "end": 0.2}, "start"),
        ({"start": -0.1, "end": 0.5}, "start must be >= 0"),
        ({"start": 0.2, "end": 5.0}, "exceeds duration"),
    ],
)
def test_invalid_entries(
    tiny_video: Path, override: dict, expected: str
) -> None:
    videos = {v["video"]: v for v in scan_videos(tiny_video.parent)}
    entry = {
        "video": "tiny.mp4",
        "query": "a person walks",
        "start": 0.2,
        "end": 0.8,
        "split": "dev",
        **override,
    }
    errors = validate_entry(entry, videos)
    assert any(expected in e for e in errors), errors


def test_validate_annotations_counts_and_roundtrip(tiny_video: Path, tmp_path: Path) -> None:
    entries = [
        {"video": "tiny.mp4", "query": "walk", "start": 0.0, "end": 0.5, "split": "dev"},
        {"video": "tiny.mp4", "query": "stand", "start": 0.1, "end": 0.9, "split": "test"},
        {"video": "tiny.mp4", "query": "run", "start": 0.1, "end": 0.9, "split": "test"},
    ]
    out = tmp_path / "queries.json"
    save_annotations(entries, out)
    assert load_annotations(out) == entries

    report = validate_annotations(entries, tiny_video.parent)
    assert report.ok, report.errors
    assert report.entry_count == 3
    assert report.dev_count == 1
    assert report.test_count == 2
    assert report.video_count == 1
