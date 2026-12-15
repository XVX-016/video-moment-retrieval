"""Run an evaluation on data/annotations/queries.json and save metrics, predictions and meta."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import load_annotations  # noqa: E402
from src.metrics import mean_iou, recall_at_iou, temporal_iou  # noqa: E402
from src.pipeline import search  # noqa: E402

IOU_THRESHOLDS = (0.3, 0.5, 0.7)
SPLITS = ("dev", "test")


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
        iou = 0.0 if prediction is None else temporal_iou(
            (prediction[0], prediction[1]), (truth[0], truth[1])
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
    """Return metric row for one split."""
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


def write_outputs(
    name: str,
    records: list[dict[str, object]],
    rows: list[dict[str, object]],
    config: dict[str, object],
    results_dir: Path,
) -> tuple[Path, Path, Path]:
    """Write CSV table, per-query predictions and metadata to ``results_dir``."""
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{name}.csv"
    predictions_path = results_dir / f"{name}_predictions.json"
    meta_path = results_dir / f"{name}_meta.json"

    fieldnames = ["split", "n_queries"] + [
        f"R@1@{threshold:.1f}" for threshold in IOU_THRESHOLDS
    ] + ["mIoU"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (f"{row[key]:.4f}" if isinstance(row[key], float) else row[key])
                    for key in fieldnames
                }
            )
    predictions_path.write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )
    meta = {
        "name": name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "config": config,
        "iou_thresholds": list(IOU_THRESHOLDS),
        "n_queries": len(records),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return csv_path, predictions_path, meta_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="baseline", help="output file prefix")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument(
        "--annotations", default=str(ROOT / "data" / "annotations" / "queries.json")
    )
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    entries = load_annotations(args.annotations)
    records = evaluate_entries(entries, Path(args.raw_dir), config)
    rows = [summarise(records, split) for split in SPLITS]
    csv_path, predictions_path, meta_path = write_outputs(
        args.name, records, rows, config, Path(args.results_dir)
    )

    print(f"git commit: {git_commit()}")
    print(f"config: {json.dumps(config)}")
    header = ["split", "n_queries"] + [
        f"R@1@{threshold:.1f}" for threshold in IOU_THRESHOLDS
    ] + ["mIoU"]
    print("  ".join(f"{h:>10}" for h in header))
    for row in rows:
        cells = [
            str(row["split"]),
            str(row["n_queries"]),
            *(f"{row[f'R@1@{threshold:.1f}']:.3f}" for threshold in IOU_THRESHOLDS),
            f"{row['mIoU']:.3f}",
        ]
        print("  ".join(f"{cell:>10}" for cell in cells))
    print(f"saved: {csv_path}, {predictions_path}, {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
