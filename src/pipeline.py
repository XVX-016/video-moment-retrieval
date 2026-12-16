"""Indexing and search pipeline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.embed import (
    background_subtract,
    detect_crops,
    embed_images,
    embed_text,
    first_clause,
    model_for_config,
    split_clauses,
    tile_image,
)
from src.localize import locate, mean_curves, smooth
from src.motion import gate_frames
from src.video_io import sample_frames

# Config values that change the cached embeddings.
_CACHE_CONFIG_KEYS = (
    "fps",
    "model",
    "use_motion_gating",
    "motion_threshold",
    "use_tiling",
    "use_detector_crops",
    "detector_model",
    "detector_conf",
    "detector_imgsz",
    "max_crops_per_frame",
)

_CACHE_FILES = {
    "embeddings": "embeddings.npy",
    "timestamps": "timestamps.npy",
    "kept_indices": "kept_indices.npy",
}
_OPTIONAL_CACHE_FILES = {
    "tile_embeddings": "tile_embeddings.npy",
    "crop_embeddings": "crop_embeddings.npy",
    "crop_frame_indices": "crop_frame_indices.npy",
}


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
    model_name = model_for_config(config)[0]
    for key in _CACHE_CONFIG_KEYS:
        payload[key] = model_name if key == "model" else config[key]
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


def _required_cache_files(config: dict[str, Any]) -> list[str]:
    """Return cache array names that must exist for this config."""
    names = list(_CACHE_FILES)
    if config["use_tiling"]:
        names.append("tile_embeddings")
    if config["use_detector_crops"]:
        names.extend(["crop_embeddings", "crop_frame_indices"])
    return names


def _load_cache(folder: Path, config: dict[str, Any]) -> dict[str, Any] | None:
    """Load cached arrays, or return None when the cache does not exist."""
    paths = {**_CACHE_FILES, **_OPTIONAL_CACHE_FILES}
    if not all((folder / paths[name]).exists() for name in _required_cache_files(config)):
        return None
    loaded: dict[str, Any] = {}
    for name, filename in paths.items():
        path = folder / filename
        if path.exists():
            loaded[name] = np.load(path)
    return loaded


def _save_cache(
    folder: Path, indexed: dict[str, Any], video_path: str, key: str, config: dict[str, Any]
) -> None:
    """Write embeddings, timestamps and kept indices to ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {**_CACHE_FILES, **_OPTIONAL_CACHE_FILES}
    for name, filename in paths.items():
        if name in indexed:
            np.save(folder / filename, indexed[name])
    meta = {
        "key": key,
        "video": Path(video_path).name,
        "config": {key_: config[key_] for key_ in _CACHE_CONFIG_KEYS},
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))


def _tile_embeddings(
    frames: list[np.ndarray], config: dict[str, Any], dim: int
) -> np.ndarray:
    """Embed 2x2 tiles of each frame -> array (n_frames, 4, dim)."""
    tiles = [tile for frame in frames for tile in tile_image(frame)]
    if not tiles:
        return np.zeros((0, 4, dim), dtype=np.float32)
    model_name, batch_size = model_for_config(config)
    embedded = embed_images(tiles, model_name, batch_size)
    return embedded.reshape(len(frames), 4, -1)


def _crop_embeddings(
    frames: list[np.ndarray], config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Embed detected crops -> (crop embeddings, frame indices)."""
    crops_per_frame = detect_crops(
        frames,
        str(config["detector_model"]),
        float(config["detector_conf"]),
        int(config["detector_imgsz"]),
        int(config["max_crops_per_frame"]),
    )
    crops: list[np.ndarray] = []
    frame_indices: list[int] = []
    for index, frame_crops in enumerate(crops_per_frame):
        for crop in frame_crops:
            crops.append(crop)
            frame_indices.append(index)
    if not crops:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    model_name, batch_size = model_for_config(config)
    embedded = embed_images(crops, model_name, batch_size)
    return embedded, np.array(frame_indices, dtype=np.int64)


def index(video_path: str, config: dict[str, Any]) -> dict[str, Any]:
    """Sample, gate and embed a video; cache embeddings and timestamps to disk.

    Returns a dict with ``embeddings``, ``timestamps``, ``kept_indices``,
    ``key``, ``cache_hit`` and ``dropped_pct``, plus optional tile and crop
    arrays when the matching experiment flag is on. A cache hit does no frame
    decoding and no embedding.
    """
    video_path = str(video_path)
    folder, key = _cache_dir(video_path, config)
    cached = _load_cache(folder, config)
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
    model_name, batch_size = model_for_config(config)
    embeddings = embed_images(kept_frames, model_name, batch_size)
    indexed: dict[str, Any] = {
        "embeddings": embeddings,
        "timestamps": timestamps,
        "kept_indices": kept_indices,
    }
    if config["use_tiling"]:
        indexed["tile_embeddings"] = _tile_embeddings(
            kept_frames, config, embeddings.shape[1]
        )
    if config["use_detector_crops"]:
        crop_emb, crop_indices = _crop_embeddings(kept_frames, config)
        if crop_emb.size == 0:
            crop_emb = np.zeros((0, embeddings.shape[1]), dtype=np.float32)
        indexed["crop_embeddings"] = crop_emb
        indexed["crop_frame_indices"] = crop_indices
    _save_cache(folder, indexed, video_path, key, config)
    indexed.update({"key": key, "cache_hit": False, "dropped_pct": dropped_pct})
    return indexed


def _query_embeddings(query: str, config: dict[str, Any]) -> list[np.ndarray]:
    """Return one text embedding per query clause (E7 query shortening)."""
    mode = config.get("query_shortening")
    if mode in (None, False, "", "none"):
        texts = [query]
    elif mode == "first_clause":
        texts = [first_clause(query)]
    elif mode == "mean_clauses":
        texts = split_clauses(query) or [query]
    else:
        raise ValueError(f"unknown query_shortening mode: {mode}")
    model_name = model_for_config(config)[0]
    template = config.get("prompt_template")
    return [embed_text(text, model_name, template=template) for text in texts]


def score_curve(video_path: str, query: str, config: dict[str, Any]) -> np.ndarray:
    """Return a per-timestamp similarity array for ``query`` on ``video_path``.

    Applies the enabled experiment flags (tiling, detector crops, background
    subtraction, prompt template, query shortening). Scores of kept frames are
    held over gated (dropped) frames.
    """
    indexed = index(video_path, config)
    text_embeddings = _query_embeddings(query, config)
    frame_embeddings = indexed["embeddings"]
    if config["use_background_subtraction"]:
        frame_embeddings = background_subtract(frame_embeddings)
    curves: list[np.ndarray] = []
    for text_embedding in text_embeddings:
        kept_scores = frame_embeddings @ text_embedding
        if config["use_tiling"]:
            tile_embeddings = indexed["tile_embeddings"]
            if len(tile_embeddings):
                tile_scores = np.max(tile_embeddings @ text_embedding, axis=1)
                kept_scores = np.maximum(kept_scores, tile_scores)
        if config["use_detector_crops"]:
            crop_embeddings = indexed["crop_embeddings"]
            if len(crop_embeddings):
                crop_scores = crop_embeddings @ text_embedding
                frame_max = np.full(len(kept_scores), -np.inf, dtype=np.float32)
                np.maximum.at(
                    frame_max, indexed["crop_frame_indices"], crop_scores
                )
                has_crops = np.isfinite(frame_max)
                kept_scores = kept_scores.copy()
                kept_scores[has_crops] = np.maximum(
                    kept_scores[has_crops], frame_max[has_crops]
                )
        curves.append(kept_scores)
    kept_scores = curves[0] if len(curves) == 1 else mean_curves(curves)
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
