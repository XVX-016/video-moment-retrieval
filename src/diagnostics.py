"""Diagnostics for score-curve peaks and segment lengths."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.bootstrap import cluster_bootstrap_mean
from src.evaluate import SPLITS


def chance_fraction(
    timestamps: Sequence[float], start: float, end: float
) -> float:
    """Exact chance that a uniform random sampled timestamp falls in [start, end].

    The peak-in-GT diagnostic picks a sampled timestamp. If the peak were equally
    likely at any sampled timestamp, the probability of falling inside the
    labelled segment is the count of sampled timestamps in [start, end] divided
    by the total number of sampled timestamps for that video.
    """
    array = np.asarray(timestamps, dtype=float)
    if array.size == 0:
        return 0.0
    inside = (array >= float(start)) & (array <= float(end))
    return float(inside.sum()) / float(array.size)


def _summary(
    records: list[dict[str, Any]],
    peak_flags: Sequence[float],
    chance_values: Sequence[float],
    peak_times: Sequence[float],
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    if not records:
        return {"n_queries": 0}
    peak_res = cluster_bootstrap_mean(
        records, peak_flags, n_resamples=n_resamples, seed=seed
    )
    chance_res = cluster_bootstrap_mean(
        records, chance_values, n_resamples=n_resamples, seed=seed
    )
    return {
        "n_queries": len(records),
        "peak_in_gt_fraction": peak_res["point"],
        "peak_in_gt_ci_lo": peak_res["ci_lo"],
        "peak_in_gt_ci_hi": peak_res["ci_hi"],
        "chance_level": chance_res["point"],
        "chance_level_ci_lo": chance_res["ci_lo"],
        "chance_level_ci_hi": chance_res["ci_hi"],
        "peak_time_mean": float(np.mean(peak_times)),
    }


def peak_diagnostic(
    records: list[dict[str, Any]],
    config: dict[str, Any],
    raw_dir: str | Path,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Peak-in-GT fraction, exact discrete chance level, and segment lengths.

    For each query, the peak is the sampled timestamp with the highest raw
    similarity score. The chance level is the exact fraction of sampled
    timestamps that fall inside the labelled segment (uniform-peak null).
    """
    from src.pipeline import index, score_curve

    raw = Path(raw_dir)
    per_query: list[dict[str, Any]] = []
    peak_flags: list[float] = []
    chance_values: list[float] = []
    peak_times: list[float] = []
    pred_lengths: list[float] = []
    gt_lengths: list[float] = []
    for record in records:
        video_path = str(raw / str(record["video"]))
        curve = score_curve(video_path, str(record["query"]), config)
        indexed = index(video_path, config)
        timestamps = np.asarray(indexed["timestamps"], dtype=float)
        peak_time = float(timestamps[int(np.argmax(curve))])
        start, end = float(record["ground_truth"][0]), float(record["ground_truth"][1])
        inside = bool(start <= peak_time <= end)
        chance = chance_fraction(timestamps, start, end)
        peak_flags.append(1.0 if inside else 0.0)
        chance_values.append(chance)
        peak_times.append(peak_time)
        gt_lengths.append(end - start)
        prediction = record.get("prediction")
        if prediction is not None:
            pred_lengths.append(float(prediction[1]) - float(prediction[0]))
        per_query.append(
            {
                "video": record["video"],
                "query": record["query"],
                "split": record["split"],
                "peak_time": peak_time,
                "peak_in_gt": inside,
                "gt_length": end - start,
                "n_timestamps": int(len(timestamps)),
                "n_timestamps_in_gt": int(round(chance * len(timestamps))),
                "chance": chance,
            }
        )

    overall = _summary(
        records, peak_flags, chance_values, peak_times, n_resamples, seed
    )
    by_split: dict[str, Any] = {}
    for split in SPLITS:
        indices = [i for i, r in enumerate(records) if r["split"] == split]
        split_records = [records[i] for i in indices]
        by_split[split] = _summary(
            split_records,
            [peak_flags[i] for i in indices],
            [chance_values[i] for i in indices],
            [peak_times[i] for i in indices],
            n_resamples,
            seed,
        )

    return {
        "n_queries": len(records),
        **overall,
        "by_split": by_split,
        "pred_length_mean": float(np.mean(pred_lengths)) if pred_lengths else 0.0,
        "pred_length_median": float(np.median(pred_lengths)) if pred_lengths else 0.0,
        "gt_length_mean": float(np.mean(gt_lengths)) if gt_lengths else 0.0,
        "gt_length_median": float(np.median(gt_lengths)) if gt_lengths else 0.0,
        "peak_definition": "argmax of the raw similarity curve over sampled timestamps",
        "chance_definition": "mean over queries of (sampled timestamps inside GT / total sampled timestamps)",
        "per_query": per_query,
    }
