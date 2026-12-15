"""Indexing and search pipeline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.embed import embed_images, embed_text
from src.localize import locate, smooth
from src.motion import gate_frames
from src.video_io import sample_frames

# Config values that change the cached embeddings.
_CACHE_CONFIG_KEYS = ("fps", "model", "use_motion_gating", "motion_threshold")


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_key(video_hash: str, config: dict[str, Any]) -> str:
    """Return a cache key from the video hash and embedding-related config."""
    payload = {"video_hash": video_hash}
    for key in _CACHE_CONFIG_KEYS:
        payload[key] = config[key]
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def hold_scores(
    kept_indices: np.ndarray, kept_scores: np.ndarray, n_timestamps: int
) -> np.ndarray:
    """Hold each kept score over the following gated (dropped) frames.

    ``kept_indices`` must be sorted and start at 0. Returns an array of length
    ``n_timestamps``.
    """
    kept = [int(i) for i in kept_indices]
    scores = np.asarray(kept_scores, dtype=np.float32)
    if len(kept) != len(scores):
        raise ValueError("kept_indices and kept_scores must have equal length")
    if n_timestamps == 0:
        return np.zeros((0,), dtype=np.float32)
    if not kept or kept[0] != 0:
        raise ValueError("kept_indices must start with 0")
    full = np.empty((n_timestamps,), dtype=np.float32)
    for position, index in enumerate(kept):
        next_index = kept[position + 1] if position + 1 < len(kept) else n_timestamps
        full[index:next_index] = scores[position]
    return full


def _cache_dir(video_path: str, config: dict[str, Any]) -> tuple[Path, str]:
    """Return the cache directory for a video and the cache key."""
    key = cache_key(file_sha256(video_path), config)
    return Path(config["cache_dir"]) / key, key


def _load_cache(folder: Path) -> dict[str, Any] | None:
    """Load cached arrays, or return None when the cache does not exist."""
    files = {
        "embeddings": folder / "embeddings.npy",
        "timestamps": folder / "timestamps.npy",
        "kept_indices": folder / "kept_indices.npy",
    }
    if not all(path.exists() for path in files.values()):
        return None
    return {name: np.load(path) for name, path in files.items()}


def _save_cache(
    folder: Path, indexed: dict[str, Any], video_path: str, key: str, config: dict[str, Any]
) -> None:
    """Write embeddings, timestamps and kept indices to ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "embeddings.npy", indexed["embeddings"])
    np.save(folder / "timestamps.npy", indexed["timestamps"])
    np.save(folder / "kept_indices.npy", indexed["kept_indices"])
    meta = {
        "key": key,
        "video": Path(video_path).name,
        "config": {key_: config[key_] for key_ in _CACHE_CONFIG_KEYS},
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))


def index(video_path: str, config: dict[str, Any]) -> dict[str, Any]:
    """Sample, gate and embed a video; cache embeddings and timestamps to disk.

    Returns a dict with ``embeddings``, ``timestamps``, ``kept_indices``,
    ``key``, ``cache_hit`` and ``dropped_pct``. A cache hit does no frame
    decoding and no embedding.
    """
    video_path = str(video_path)
    folder, key = _cache_dir(video_path, config)
    cached = _load_cache(folder)
    if cached is not None:
        cached.update({"key": key, "cache_hit": True, "dropped_pct": 0.0})
        return cached

    samples = list(sample_frames(video_path, float(config["fps"])))
    timestamps = np.array([timestamp for timestamp, _ in samples], dtype=np.float32)
    frames = [frame for _, frame in samples]
    dropped_pct = 0.0
    if config["use_motion_gating"]:
        kept, dropped_pct = gate_frames(frames, float(config["motion_threshold"]))
        kept_indices = np.array(kept, dtype=np.int64)
        kept_frames = [frames[i] for i in kept]
    else:
        kept_indices = np.arange(len(frames), dtype=np.int64)
        kept_frames = frames
    embeddings = embed_images(
        kept_frames, str(config["model"]), int(config["batch_size"])
    )
    indexed = {
        "embeddings": embeddings,
        "timestamps": timestamps,
        "kept_indices": kept_indices,
    }
    _save_cache(folder, indexed, video_path, key, config)
    indexed.update({"key": key, "cache_hit": False, "dropped_pct": dropped_pct})
    return indexed


def score_curve(video_path: str, query: str, config: dict[str, Any]) -> np.ndarray:
    """Return a per-timestamp similarity array for ``query`` on ``video_path``.

    Scores of kept frames are held over gated (dropped) frames.
    """
    indexed = index(video_path, config)
    text_embedding = embed_text(
        query, str(config["model"]), template=config["prompt_template"]
    )
    kept_scores = indexed["embeddings"] @ text_embedding
    return hold_scores(
        indexed["kept_indices"], kept_scores, len(indexed["timestamps"])
    )


def search(video_path: str, query: str, config: dict[str, Any]) -> list[tuple[float, float, float]]:
    """Return ranked (start, end, score) segments for ``query`` on ``video_path``."""
    curve = score_curve(video_path, query, config)
    smoothed = smooth(curve, int(config["smooth_window"]))
    return locate(
        smoothed,
        fps=float(config["fps"]),
        threshold_ratio=float(config["threshold_ratio"]),
        top_k=int(config["top_k"]),
        nms_iou=float(config["nms_iou"]),
        min_len=float(config["min_len"]),
        max_len=float(config["max_len"]),
    )
