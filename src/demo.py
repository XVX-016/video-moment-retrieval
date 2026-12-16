"""Helpers for the Gradio demo: input checks, plotting and query packaging."""
from __future__ import annotations

import json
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
from src.pipeline import _cache_dir, _load_cache, index, score_curve  # noqa: E402
from src.video_io import trim_clip  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = ROOT / "data" / "raw"
DEFAULT_EXCLUDED_PATH = ROOT / "data" / "annotations" / "demo_excluded.json"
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


def is_cached(video_path: str, config: dict[str, Any]) -> bool:
    """Return True when the embedding cache for this video and config exists."""
    try:
        folder, _ = _cache_dir(str(video_path), config)
        return _load_cache(folder, config) is not None
    except (OSError, KeyError, TypeError):
        return False


def load_demo_excluded(path: str | Path = DEFAULT_EXCLUDED_PATH) -> set[str]:
    """Read the excluded demo clip names from a JSON file.

    Accepts either a JSON list of file names or an object with an ``excluded``
    list. A missing file means no exclusions.
    """
    excluded_path = Path(path)
    if not excluded_path.exists():
        return set()
    data = json.loads(excluded_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("excluded", [])
    if not isinstance(data, list):
        raise ValueError(
            "demo excluded file must be a list or an object with an 'excluded' list"
        )
    return {Path(str(name)).name for name in data}


def demo_video_choices(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    excluded_path: str | Path = DEFAULT_EXCLUDED_PATH,
) -> list[str]:
    """Return sorted video file names in ``raw_dir`` that are demo-available."""
    raw = Path(raw_dir)
    if not raw.is_dir():
        return []
    excluded = load_demo_excluded(excluded_path)
    return sorted(
        path.name
        for path in raw.iterdir()
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and path.name not in excluded
    )


def resolve_demo_video(
    uploaded_path: str | None,
    selected_name: str | None,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    excluded_path: str | Path = DEFAULT_EXCLUDED_PATH,
) -> str | None:
    """Return the video path to use: uploaded video first, then dropdown choice."""
    if uploaded_path:
        return str(uploaded_path)
    if not selected_name:
        return None
    if selected_name not in demo_video_choices(raw_dir, excluded_path):
        return None
    return str(Path(raw_dir) / selected_name)


def plot_segments(
    timestamps: np.ndarray,
    curve: np.ndarray,
    segments: list[tuple[float, float, float]],
    title: str,
) -> "plt.Figure":
    """Return a score-vs-time figure with each predicted segment shaded."""
    timestamps = np.asarray(timestamps, dtype=float)
    curve = np.asarray(curve, dtype=float)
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


def segment_peak_time(
    timestamps: np.ndarray | list[float],
    curve: np.ndarray | list[float],
    start: float,
    end: float,
) -> float:
    """Return the timestamp with the highest score inside [start, end].

    If no sampled timestamp falls inside the segment, return the timestamp
    nearest to the segment midpoint.
    """
    ts = np.asarray(timestamps, dtype=float)
    scores = np.asarray(curve, dtype=float)
    if ts.shape != scores.shape:
        raise ValueError("timestamps and curve must have equal length")
    if ts.size == 0:
        return float((start + end) / 2.0)
    mask = (ts >= float(start)) & (ts <= float(end))
    if mask.any():
        inside_indices = np.flatnonzero(mask)
        best = inside_indices[int(np.argmax(scores[mask]))]
        return float(ts[best])
    middle = (float(start) + float(end)) / 2.0
    return float(ts[int(np.argmin(np.abs(ts - middle)))])


def extract_frame(
    video_path: str | Path, time_s: float
) -> np.ndarray | None:
    """Extract the video frame nearest to ``time_s`` seconds as RGB via OpenCV.

    Returns an RGB uint8 array, or None when the file cannot be read.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    target = max(0.0, float(time_s))
    frame_index = int(round(target * fps)) if fps > 0 else 0
    if frame_count > 0:
        frame_index = min(max(frame_index, 0), frame_count - 1)
    else:
        frame_index = max(frame_index, 0)

    if frame_index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    if not ok or frame is None:
        # Fallback: decode from the start and keep the last frame up to frame_index.
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame = None
        read_index = 0
        while True:
            ok2, candidate = cap.read()
            if not ok2 or candidate is None:
                break
            frame = candidate
            if read_index >= frame_index:
                break
            read_index += 1
    cap.release()
    if frame is None:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def run_query(
    video_path: str,
    query: str,
    top_k: int,
    config: dict[str, Any],
    out_dir: str | None = None,
    progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Index, score, localise, extract peak frames and trim clips."""
    report = progress or (lambda fraction, desc: None)
    cached = is_cached(video_path, config)
    if cached:
        report(0.05, "Using cached embeddings; scoring the query...")
    else:
        report(0.05, "Indexing video (new video; this can take a while)...")
    indexed = index(video_path, config)
    report(0.45, "Scoring the query over time...")
    curve = np.asarray(score_curve(video_path, query, config), dtype=float)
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
    timestamps = np.asarray(indexed["timestamps"], dtype=float)
    clips_dir = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="cctv_demo_"))
    clips_dir.mkdir(parents=True, exist_ok=True)
    clips: list[str] = []
    frames: list[np.ndarray | None] = []
    peak_times: list[float] = []
    for position, (start, end, _score) in enumerate(segments, start=1):
        report(0.45 + 0.5 * position / max(len(segments), 1), f"Trimming clip {position}...")
        clip_path = clips_dir / f"clip_{position}.mp4"
        trim_clip(video_path, start, end, str(clip_path))
        peak_time = segment_peak_time(timestamps, curve, start, end)
        frames.append(extract_frame(video_path, peak_time))
        peak_times.append(peak_time)
        clips.append(str(clip_path))
    report(1.0, "Done.")
    table = [
        [position, round(start, 2), round(end, 2), round(score, 4)]
        for position, (start, end, score) in enumerate(segments, start=1)
    ]
    figure = plot_segments(timestamps, curve, segments, title=f"{Path(video_path).name} - {query}")
    return {
        "clips": clips,
        "frames": frames,
        "peak_times": peak_times,
        "table": table,
        "figure": figure,
        "segments": segments,
        "cache_hit": bool(indexed["cache_hit"]),
        "duration": float(timestamps[-1] + 1.0 / float(config["fps"])) if len(timestamps) else 0.0,
    }
