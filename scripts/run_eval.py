"""Run an evaluation on data/annotations/queries.json and save metrics, predictions and meta."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import load_annotations  # noqa: E402
from src.evaluate import (  # noqa: E402
    BOOTSTRAP_METRICS,
    IOU_THRESHOLDS,
    SPLITS,
    evaluate_entries,
    git_commit,
    summarise,
    summarise_with_ci,
)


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
    ] + ["mIoU"] + [f"{m}_ci_lo" for m in BOOTSTRAP_METRICS] + [f"{m}_ci_hi" for m in BOOTSTRAP_METRICS]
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
        "bootstrap_resamples": 2000,
        "bootstrap_seed": 42,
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
    rows = [summarise_with_ci(records, split) for split in SPLITS]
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
