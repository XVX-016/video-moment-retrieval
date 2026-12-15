"""Video decoding, frame sampling and clip trimming."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def _ffmpeg_exe() -> str:
    """Return an ffmpeg executable path (PATH first, then imageio-ffmpeg)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg or the imageio-ffmpeg package."
        ) from exc


def sample_frames(video_path: str, fps: float) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp_seconds, rgb_frame) pairs sampled at ``fps``.

    Timestamps are the actual source timestamps of the yielded frames.
    """
    if fps <= 0:
        raise ValueError("fps must be > 0")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_idx = 0
    next_sample = 0  # index of the next target sample: time = next_sample / fps
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = frame_idx / native_fps if native_fps > 0 else float(frame_idx)
            if timestamp + 1e-9 >= next_sample / fps:
                yield timestamp, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                next_sample += 1
            frame_idx += 1
    finally:
        cap.release()


def trim_clip(video_path: str, start: float, end: float, out_path: str) -> None:
    """Write the [start, end] segment of ``video_path`` to ``out_path`` with ffmpeg."""
    if start < 0:
        raise ValueError("start must be >= 0")
    if end <= start:
        raise ValueError("end must be > start")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration = end - start
    command = [
        _ffmpeg_exe(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(out),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()}")
