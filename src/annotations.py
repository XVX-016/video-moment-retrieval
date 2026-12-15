"""Annotation loading, video scanning and validation."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
VALID_SPLITS = {"dev", "test"}


def video_metadata(path: str | Path) -> dict[str, Any]:
    """Return duration, fps, width and height of a video file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    duration = frame_count / fps if fps > 0 else 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"duration": duration, "fps": fps, "width": width, "height": height}


def scan_videos(raw_dir: str | Path) -> list[dict[str, Any]]:
    """Return metadata for every video in ``raw_dir``, sorted by name."""
    raw_path = Path(raw_dir)
    videos: list[dict[str, Any]] = []
    if not raw_path.is_dir():
        return videos
    for path in sorted(raw_path.iterdir()):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            try:
                meta = video_metadata(path)
            except ValueError:
                continue
            videos.append({"video": path.name, "path": str(path), **meta})
    return videos


def total_size_gb(raw_dir: str | Path) -> float:
    """Return the total size in GB of files in ``raw_dir``."""
    raw_path = Path(raw_dir)
    if not raw_path.is_dir():
        return 0.0
    size = sum(p.stat().st_size for p in raw_path.rglob("*") if p.is_file())
    return size / 1_000_000_000


def load_annotations(path: str | Path) -> list[dict[str, Any]]:
    """Load the annotation list from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Annotations file must contain a JSON list")
    return data


def save_annotations(entries: list[dict[str, Any]], path: str | Path) -> None:
    """Write the annotation list to a JSON file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


def validate_entry(
    entry: dict[str, Any],
    videos: dict[str, dict[str, Any]],
) -> list[str]:
    """Return a list of problems for one annotation entry (empty if valid)."""
    errors: list[str] = []
    video = entry.get("video")
    if not isinstance(video, str) or not video.strip():
        errors.append("missing video name")
    elif video not in videos:
        errors.append(f"video not found: {video}")

    query = entry.get("query")
    if not isinstance(query, str) or not query.strip():
        errors.append("empty query")

    split = entry.get("split")
    if split not in VALID_SPLITS:
        errors.append(f"invalid split: {split!r}")

    start = entry.get("start")
    end = entry.get("end")
    if isinstance(start, bool) or not isinstance(start, (int, float)):
        errors.append("start must be a number")
    if isinstance(end, bool) or not isinstance(end, (int, float)):
        errors.append("end must be a number")
    if (
        isinstance(start, (int, float))
        and not isinstance(start, bool)
        and isinstance(end, (int, float))
        and not isinstance(end, bool)
    ):
        if start < 0:
            errors.append("start must be >= 0")
        if start >= end:
            errors.append(f"start ({start}) must be < end ({end})")
        if video in videos and end > videos[video]["duration"] + 1e-6:
            errors.append(
                f"end ({end}) exceeds duration ({videos[video]['duration']:.2f})"
            )
    return errors


@dataclass
class ValidationReport:
    """Summary of validating all annotation entries."""

    errors: list[str] = field(default_factory=list)
    entry_count: int = 0
    dev_count: int = 0
    test_count: int = 0
    video_count: int = 0
    total_size_gb: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_annotations(
    entries: list[dict[str, Any]],
    raw_dir: str | Path,
) -> ValidationReport:
    """Validate all entries against the videos in ``raw_dir``."""
    videos = {v["video"]: v for v in scan_videos(raw_dir)}
    report = ValidationReport(
        entry_count=len(entries),
        video_count=len(videos),
        total_size_gb=total_size_gb(raw_dir),
    )
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            report.errors.append(f"entry {index}: not an object")
            continue
        for problem in validate_entry(entry, videos):
            report.errors.append(f"entry {index} ({entry.get('video')}): {problem}")
        if entry.get("split") == "dev":
            report.dev_count += 1
        elif entry.get("split") == "test":
            report.test_count += 1
    return report
