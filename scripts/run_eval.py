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
from src.baselines import baseline_table, video_durations  # noqa: E402
from src.diagnostics import peak_diagnostic  # noqa: E402
from src.evaluate import (  # noqa: E402
    BOOTSTRAP_METRICS,
    IOU_THRESHOLDS,
    SPLITS,
    evaluate_entries,
    git_commit,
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


def write_baselines(rows: list[dict[str, object]], results_dir: Path) -> Path:
    """Write the reference baseline table with cluster-bootstrap CIs."""
    baselines_path = results_dir / "baselines.csv"
    fieldnames = (
        ["method", "split", "n_queries"]
        + [f"R@1@{t:.1f}" for t in IOU_THRESHOLDS]
        + ["mIoU"]
        + [f"{m}_ci_lo" for m in BOOTSTRAP_METRICS]
        + [f"{m}_ci_hi" for m in BOOTSTRAP_METRICS]
    )
    with baselines_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (f"{row[key]:.4f}" if isinstance(row[key], float) else row[key])
                    for key in fieldnames
                    if key in row
                }
            )
    return baselines_path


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
    raw_dir = Path(args.raw_dir)
    results_dir = Path(args.results_dir)
    entries = load_annotations(args.annotations)
    records = evaluate_entries(entries, raw_dir, config)
    rows = [summarise_with_ci(records, split) for split in SPLITS]
    csv_path, predictions_path, meta_path = write_outputs(
        args.name, records, rows, config, results_dir
    )

    # Reference baselines (random / whole video / centre segment), per split.
    durations = video_durations(records, raw_dir)
    baseline_rows = baseline_table(records, durations, seed=42, n_draws=100)
    baselines_path = write_baselines(baseline_rows, results_dir)

    # Diagnostic on the model predictions.
    diag = peak_diagnostic(records, config, raw_dir)
    (results_dir / "baseline_diagnostics.json").write_text(
        json.dumps(diag, indent=2) + "\n", encoding="utf-8"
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
    print(f"baselines saved: {baselines_path}")
    print(f"diagnostic saved: {results_dir / 'baseline_diagnostics.json'}")
    print(
        f"peak-in-GT fraction: {diag['peak_in_gt_fraction']:.3f} "
        f"CI [{diag['peak_in_gt_ci_lo']:.3f}, {diag['peak_in_gt_ci_hi']:.3f}] "
        f"chance={diag['chance_level']:.3f} "
        f"CI [{diag['chance_level_ci_lo']:.3f}, {diag['chance_level_ci_hi']:.3f}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
