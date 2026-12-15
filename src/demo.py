"""Helpers for the Gradio demo: input checks, plotting and query packaging."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Callable

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.annotations import VIDEO_EXTENSIONS  # noqa: E402
from src.embed import embed_images, embed_text  # noqa: E402
from src.localize import locate, smooth  # noqa: E402
from src.pipeline import index, score_curve  # noqa: E402
from src.video_io import trim_clip  # noqa: E402

MAX_TOP_K = 5
TABLE_HEADERS = ["Rank", "Start (s)", "End (s)", "Score"]
ProgressFn = Callable[[float, str], None]


def validate_inputs(video_path: str | None, query: str | None) -> str | None:
    """Return a friendly error message, or None when inputs are valid."""
    if not video_path:
        return "Please upload a video first."
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        return "The uploaded video file was not found. Please upload it again."
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return "This file is not a video. Please upload an MP4, AVI, MOV, MKV or WEBM file."
    cap = cv2.VideoCapture(str(path))
    opened = cap.isOpened()
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if opened else 0
    cap.release()
    if not opened or frames <= 0:
        return "This file cannot be read as a video. Please upload a valid video file."
    if not query or not query.strip():
        return "Please type a query, for example: a person carrying a bag near the gate."
    return None


def plot_segments(
    timestamps: np.ndarray,
    curve: np.ndarray,
    segments: list[tuple[float, float, float]],
    title: str,
) -> "plt.Figure":
    """Return a score-vs-time figure with each predicted segment shaded."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(timestamps, curve, color="#1f77b4", linewidth=1.6)
    for position, (start, end, score) in enumerate(segments, start=1):
        ax.axvspan(
            start,
            end,
            color="#ff7f0e",
            alpha=0.2 + 0.1 * (position == 1),
            label=f"#{position} {start:.0f}-{end:.0f}s (score {score:.3f})",
        )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cosine similarity")
    ax.set_title(title)
    if segments:
        ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def empty_plot(message: str) -> "plt.Figure":
    """Return a placeholder figure with a short message."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()
    fig.tight_layout()
    return fig


def run_query(
    video_path: str,
    query: str,
    top_k: int,
    config: dict[str, Any],
    out_dir: str | None = None,
    progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Index, score, localise and trim clips for one query on one video."""
    report = progress or (lambda fraction, desc: None)
    report(0.05, "Indexing video (a new video takes longer; repeat videos use the cache)...")
    indexed = index(video_path, config)
    report(0.45, "Scoring the query over time...")
    curve = score_curve(video_path, query, config)
    smoothed = smooth(curve, int(config["smooth_window"]))
    segments = locate(
        smoothed,
        fps=float(config["fps"]),
        threshold_ratio=float(config["threshold_ratio"]),
        top_k=int(top_k),
        nms_iou=float(config["nms_iou"]),
        min_len=float(config["min_len"]),
        max_len=float(config["max_len"]),
    )
    clips_dir = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="cctv_demo_"))
    clips_dir.mkdir(parents=True, exist_ok=True)
    clips: list[str] = []
    for position, (start, end, _score) in enumerate(segments, start=1):
        report(0.45 + 0.5 * position / max(len(segments), 1), f"Trimming clip {position}...")
        clip_path = clips_dir / f"clip_{position}.mp4"
        trim_clip(video_path, start, end, str(clip_path))
        clips.append(str(clip_path))
    report(1.0, "Done.")
    table = [
        [position, round(start, 2), round(end, 2), round(score, 4)]
        for position, (start, end, score) in enumerate(segments, start=1)
    ]
    timestamps = np.asarray(indexed["timestamps"], dtype=np.float32)
    figure = plot_segments(timestamps, curve, segments, title=f"{Path(video_path).name} - {query}")
    return {
        "clips": clips,
        "table": table,
        "figure": figure,
        "segments": segments,
        "cache_hit": bool(indexed["cache_hit"]),
        "duration": float(timestamps[-1] + 1.0 / float(config["fps"])) if len(timestamps) else 0.0,
    }
