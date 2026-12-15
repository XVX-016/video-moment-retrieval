"""Evaluation helpers: run search over annotations and compute per-split metrics."""
from __future__ import annotations

import subprocess
from pathlib import Path

from src.metrics import mean_iou, recall_at_iou, temporal_iou
from src.pipeline import search

IOU_THRESHOLDS = (0.3, 0.5, 0.7)
SPLITS = ("dev", "test")
ROOT = Path(__file__).resolve().parent.parent


def git_commit() -> str:
    """Return the short git commit hash, or 'unknown' outside a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception:
        return "unknown"
    return result.stdout.strip()


def evaluate_entries(
    entries: list[dict[str, object]], raw_dir: Path, config: dict[str, object]
) -> list[dict[str, object]]:
    """Run search for every annotation entry and return per-query records."""
    records: list[dict[str, object]] = []
    for entry in entries:
        video_path = str(raw_dir / str(entry["video"]))
        segments = search(video_path, str(entry["query"]), config)
        top = segments[0] if segments else None
        prediction = None if top is None else [float(top[0]), float(top[1])]
        truth = [float(entry["start"]), float(entry["end"])]
        iou = (
            0.0
            if prediction is None
            else temporal_iou((prediction[0], prediction[1]), (truth[0], truth[1]))
        )
        records.append(
            {
                "video": entry["video"],
                "query": entry["query"],
                "split": entry["split"],
                "ground_truth": truth,
                "prediction": prediction,
                "score": None if top is None else float(top[2]),
                "iou": iou,
                "top_k": [[float(s), float(e), float(sc)] for s, e, sc in segments],
            }
        )
    return records


def summarise(records: list[dict[str, object]], split: str) -> dict[str, object]:
    """Return one metric row (n_queries, R@1 at each threshold, mIoU) for a split."""
    rows = [r for r in records if r["split"] == split]
    predictions = [
        None if r["prediction"] is None else (r["prediction"][0], r["prediction"][1])
        for r in rows
    ]
    truths = [(r["ground_truth"][0], r["ground_truth"][1]) for r in rows]
    row: dict[str, object] = {"split": split, "n_queries": len(rows)}
    for threshold in IOU_THRESHOLDS:
        row[f"R@1@{threshold:.1f}"] = recall_at_iou(predictions, truths, threshold)
    row["mIoU"] = mean_iou(predictions, truths)
    return row
