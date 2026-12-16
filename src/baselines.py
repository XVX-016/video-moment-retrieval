"""Reference baselines (random, whole-video, centre) and shared helpers."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from src.annotations import video_metadata
from src.bootstrap import cluster_bootstrap_mean
from src.evaluate import IOU_THRESHOLDS, SPLITS
from src.metrics import temporal_iou


def video_durations(
    records: list[dict[str, Any]], raw_dir: str | Path
) -> dict[str, float]:
    """Return the real duration in seconds for each video in ``records``.

    Uses OpenCV metadata from ``raw_dir``. Falls back to the largest ground-truth
    end time when the video file cannot be read.
    """
    fallback: dict[str, float] = {}
    for record in records:
        video = str(record["video"])
        end = float(record["ground_truth"][1])
        fallback[video] = max(fallback.get(video, 0.0), end)
    durations: dict[str, float] = {}
    raw = Path(raw_dir)
    for video, fallback_duration in fallback.items():
        try:
            duration = float(video_metadata(raw / video)["duration"])
        except Exception:
            duration = fallback_duration
        durations[video] = duration if duration > 0 else fallback_duration
    return durations


def median_gt_length(records: list[dict[str, Any]]) -> float:
    """Median ground-truth segment length over the records."""
    lengths = [
        float(r["ground_truth"][1]) - float(r["ground_truth"][0]) for r in records
    ]
    return float(np.median(lengths)) if lengths else 0.0


def _with_prediction(
    record: dict[str, Any], prediction: tuple[float, float]
) -> dict[str, Any]:
    truth = (float(record["ground_truth"][0]), float(record["ground_truth"][1]))
    pred = (float(prediction[0]), float(prediction[1]))
    new_record = dict(record)
    new_record["prediction"] = [pred[0], pred[1]]
    new_record["iou"] = float(temporal_iou(pred, truth))
    new_record["score"] = 0.0
    return new_record


def baseline_records(
    records: list[dict[str, Any]],
    method: str,
    durations: dict[str, float],
    seed: int = 0,
    n_draws: int = 100,
) -> list[list[dict[str, Any]]]:
    """Return a list of prediction-record lists for a reference baseline.

    ``method`` is one of ``"whole"``, ``"centre"`` or ``"random"``. The random
    baseline draws ``n_draws`` independent placements per query; each draw is a
    full record list. The random segment length is the median ground-truth
    length of ``records``.
    """
    length = median_gt_length(records)
    if method == "whole":
        out = [
            _with_prediction(r, (0.0, durations[str(r["video"])])) for r in records
        ]
        return [out]
    if method == "centre":
        out = []
        for r in records:
            dur = durations[str(r["video"])]
            start = max(0.0, dur / 2.0 - length / 2.0)
            end = min(dur, start + length)
            out.append(_with_prediction(r, (start, end)))
        return [out]
    if method == "random":
        draws = []
        for draw in range(n_draws):
            rng = np.random.default_rng(seed + draw)
            out = []
            for r in records:
                dur = durations[str(r["video"])]
                if dur <= length:
                    start, end = 0.0, dur
                else:
                    start = float(rng.uniform(0.0, dur - length))
                    end = start + length
                out.append(_with_prediction(r, (start, end)))
            draws.append(out)
        return draws
    raise ValueError(f"unknown baseline method: {method}")


def baseline_row(
    records: list[dict[str, Any]],
    method: str,
    durations: dict[str, float],
    split: str,
    seed: int = 42,
    n_draws: int = 100,
    n_resamples: int = 2000,
) -> dict[str, Any]:
    """Summary row (point metrics + cluster-bootstrap CI) for one baseline + split."""
    split_records = [r for r in records if r["split"] == split]
    draws = baseline_records(
        split_records, method, durations, seed=seed, n_draws=n_draws
    )
    if not split_records:
        return {"method": method, "split": split, "n_queries": 0}
    n = len(split_records)
    iou_sum = np.zeros(n, dtype=float)
    hit_sum = {threshold: np.zeros(n, dtype=float) for threshold in IOU_THRESHOLDS}
    for draw in draws:
        for i, record in enumerate(draw):
            iou = float(record["iou"])
            iou_sum[i] += iou
            for threshold in IOU_THRESHOLDS:
                if iou >= threshold - 1e-9:
                    hit_sum[threshold][i] += 1.0
    n_draws_used = float(len(draws))
    row: dict[str, Any] = {"method": method, "split": split, "n_queries": n}
    for threshold in IOU_THRESHOLDS:
        values = hit_sum[threshold] / n_draws_used
        result = cluster_bootstrap_mean(
            split_records, values, n_resamples=n_resamples, seed=seed
        )
        name = f"R@1@{threshold:.1f}"
        row[name] = result["point"]
        row[f"{name}_ci_lo"] = result["ci_lo"]
        row[f"{name}_ci_hi"] = result["ci_hi"]
    iou_result = cluster_bootstrap_mean(
        split_records, iou_sum / n_draws_used, n_resamples=n_resamples, seed=seed
    )
    row["mIoU"] = iou_result["point"]
    row["mIoU_ci_lo"] = iou_result["ci_lo"]
    row["mIoU_ci_hi"] = iou_result["ci_hi"]
    return row


def baseline_table(
    records: list[dict[str, Any]],
    durations: dict[str, float],
    splits: tuple[str, ...] = SPLITS,
    seed: int = 42,
    n_draws: int = 100,
    n_resamples: int = 2000,
) -> list[dict[str, Any]]:
    """Rows for random, whole-video and centre baselines on each split."""
    rows: list[dict[str, Any]] = []
    for method in ("random", "whole", "centre"):
        for split in splits:
            rows.append(
                baseline_row(
                    records,
                    method,
                    durations,
                    split,
                    seed=seed,
                    n_draws=n_draws,
                    n_resamples=n_resamples,
                )
            )
    return rows


def category_from_video(video: str) -> str:
    """Return the UCA category from the video name (leading letters before digits)."""
    match = re.match(r"[A-Za-z]+", Path(str(video)).name)
    return match.group(0) if match else "unknown"
