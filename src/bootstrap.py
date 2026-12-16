"""Cluster bootstrap for moment-retrieval metrics.

Resamples *videos* (not queries) with replacement so that queries stay grouped
inside their video. Returns percentile confidence intervals.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.evaluate import IOU_THRESHOLDS, BOOTSTRAP_METRICS as METRICS
from src.metrics import mean_iou, recall_at_iou
N_RESAMPLES = 2000
SEED = 42


def _metric_values(records: list[dict[str, Any]], idx: list[int]) -> dict[str, float]:
    predictions = [
        None if records[i]["prediction"] is None else (records[i]["prediction"][0], records[i]["prediction"][1])
        for i in idx
    ]
    truths = [(records[i]["ground_truth"][0], records[i]["ground_truth"][1]) for i in idx]
    out: dict[str, float] = {}
    for threshold in IOU_THRESHOLDS:
        out[f"R@1@{threshold:.1f}"] = recall_at_iou(predictions, truths, threshold)
    out["mIoU"] = mean_iou(predictions, truths)
    return out


def _video_indices(records: list[dict[str, Any]]) -> tuple[list[str], dict[str, list[int]]]:
    videos = sorted({str(r["video"]) for r in records})
    return videos, {v: [i for i, r in enumerate(records) if str(r["video"]) == v] for v in videos}


def cluster_bootstrap(
    records: list[dict[str, Any]],
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
    ci: float = 0.95,
) -> dict[str, dict[str, float]]:
    """Return point estimate + percentile CI for each metric (cluster by video)."""
    videos, vid_indices = _video_indices(records)
    n_videos = len(videos)
    rng = np.random.default_rng(seed)

    boot: dict[str, list[float]] = {m: [] for m in METRICS}
    for _ in range(n_resamples):
        chosen = rng.choice(videos, size=n_videos, replace=True)
        idx: list[int] = []
        for v in chosen:
            idx.extend(vid_indices[v])
        vals = _metric_values(records, idx)
        for m in METRICS:
            boot[m].append(vals[m])

    full_idx = list(range(len(records)))
    point = _metric_values(records, full_idx)

    alpha = (1.0 - ci) / 2.0
    result: dict[str, dict[str, float]] = {}
    for m in METRICS:
        arr = np.asarray(boot[m], dtype=float)
        result[m] = {
            "point": float(point[m]),
            "ci_lo": float(np.percentile(arr, alpha * 100.0)),
            "ci_hi": float(np.percentile(arr, (1.0 - alpha) * 100.0)),
        }
    return result


def paired_bootstrap(
    records_base: list[dict[str, Any]],
    records_candidate: list[dict[str, Any]],
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
    ci: float = 0.95,
) -> dict[str, dict[str, float]]:
    """Paired (candidate - baseline) difference per metric, same resampled videos."""
    videos, vid_indices = _video_indices(records_base)
    n_videos = len(videos)
    rng = np.random.default_rng(seed)

    boot_diff: dict[str, list[float]] = {m: [] for m in METRICS}
    for _ in range(n_resamples):
        chosen = rng.choice(videos, size=n_videos, replace=True)
        idx: list[int] = []
        for v in chosen:
            idx.extend(vid_indices[v])
        base_vals = _metric_values(records_base, idx)
        cand_vals = _metric_values(records_candidate, idx)
        for m in METRICS:
            boot_diff[m].append(cand_vals[m] - base_vals[m])

    base_point = _metric_values(records_base, list(range(len(records_base))))
    cand_point = _metric_values(records_candidate, list(range(len(records_candidate))))

    alpha = (1.0 - ci) / 2.0
    result: dict[str, dict[str, float]] = {}
    for m in METRICS:
        arr = np.asarray(boot_diff[m], dtype=float)
        result[m] = {
            "point_diff": float(cand_point[m] - base_point[m]),
            "ci_lo": float(np.percentile(arr, alpha * 100.0)),
            "ci_hi": float(np.percentile(arr, (1.0 - alpha) * 100.0)),
        }
    return result


def cluster_bootstrap_mean(
    records: list[dict[str, Any]],
    values: Sequence[float],
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
    ci: float = 0.95,
) -> dict[str, float]:
    """Return point estimate + percentile CI for the mean of per-query values.

    Resamples videos with replacement (queries stay grouped inside their video).
    """
    if len(records) != len(values):
        raise ValueError("records and values must have equal length")
    if not records:
        return {"point": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    array = np.asarray(values, dtype=float)
    videos, vid_indices = _video_indices(records)
    n_videos = len(videos)
    rng = np.random.default_rng(seed)

    boot: list[float] = []
    for _ in range(n_resamples):
        chosen = rng.choice(videos, size=n_videos, replace=True)
        total = 0.0
        count = 0
        for video in chosen:
            idx = vid_indices[video]
            total += float(array[idx].sum())
            count += len(idx)
        boot.append(total / count if count else 0.0)

    alpha = (1.0 - ci) / 2.0
    boot_arr = np.asarray(boot, dtype=float)
    return {
        "point": float(array.mean()),
        "ci_lo": float(np.percentile(boot_arr, alpha * 100.0)),
        "ci_hi": float(np.percentile(boot_arr, (1.0 - alpha) * 100.0)),
    }
