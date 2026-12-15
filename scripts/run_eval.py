"""Run an evaluation on data/annotations/queries.json and save metrics, predictions and meta."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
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
    summarise_with_ci,
)
from src.metrics import temporal_iou  # noqa: E402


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


def _video_durations(records):
    durations = {}
    for record in records:
        durations[record["video"]] = max(
            durations.get(record["video"], 0.0), float(record["ground_truth"][1])
        )
    return durations


def median_gt_length(records):
    """Median ground-truth segment length over the records."""
    lengths = [float(r["ground_truth"][1]) - float(r["ground_truth"][0]) for r in records]
    return float(np.median(lengths)) if lengths else 0.0


def _with_prediction(record, prediction):
    truth = (float(record["ground_truth"][0]), float(record["ground_truth"][1]))
    pred = (float(prediction[0]), float(prediction[1]))
    new_record = dict(record)
    new_record["prediction"] = [pred[0], pred[1]]
    new_record["iou"] = float(temporal_iou(pred, truth))
    new_record["score"] = 0.0
    return new_record


def baseline_records(records, method, seed=0, n_draws=100):
    """Return a list of prediction-record lists for a reference baseline.

    ``method`` is one of ``"whole"``, ``"centre"`` or ``"random"``. The random
    baseline averages over ``n_draws`` independent draws (each draw is a full
    set of per-query predictions).
    """
    durations = _video_durations(records)
    length = median_gt_length(records)
    if method == "whole":
        out = [
            _with_prediction(r, (0.0, durations[r["video"]])) for r in records
        ]
        return [out]
    if method == "centre":
        out = []
        for r in records:
            dur = durations[r["video"]]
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
                dur = durations[r["video"]]
                if dur <= length:
                    start = 0.0
                else:
                    start = float(rng.uniform(0.0, dur - length))
                out.append(_with_prediction(r, (start, start + length)))
            draws.append(out)
        return draws
    raise ValueError(f"unknown baseline method: {method}")


def baseline_summary(records_list, split):
    """Point metric averaged over draws + cluster bootstrap CI on the first draw."""
    from src.bootstrap import cluster_bootstrap
    from src.evaluate import summarise

    per_draw = [summarise(draw, split) for draw in records_list]
    # average the scalar metrics over draws
    point = {}
    keys = [f"R@1@{t:.1f}" for t in IOU_THRESHOLDS] + ["mIoU"]
    for key in keys:
        point[key] = float(np.mean([row[key] for row in per_draw]))
    ci = cluster_bootstrap(records_list[0], n_resamples=2000, seed=42)
    for key in keys:
        # attach CI columns under the metric name
        pass
    return point, ci


def diagnostic(records, config, raw_dir):
    """Fraction of queries whose score peak falls inside the GT segment, plus lengths."""
    from src.pipeline import index, score_curve

    peak_in_gt = 0
    pred_lengths = []
    gt_lengths = []
    for record in records:
        video_path = str(raw_dir / str(record["video"]))
        curve = score_curve(video_path, str(record["query"]), config)
        indexed = index(video_path, config)
        timestamps = indexed["timestamps"]
        peak_time = float(timestamps[int(np.argmax(curve))])
        start, end = record["ground_truth"]
        if start <= peak_time <= end:
            peak_in_gt += 1
        gt_lengths.append(float(end - start))
        prediction = record.get("prediction")
        if prediction is not None:
            pred_lengths.append(float(prediction[1]) - float(prediction[0]))
    n = len(records) or 1
    return {
        "n_queries": len(records),
        "peak_in_gt_fraction": peak_in_gt / n,
        "pred_length_mean": float(np.mean(pred_lengths)) if pred_lengths else 0.0,
        "pred_length_median": float(np.median(pred_lengths)) if pred_lengths else 0.0,
        "gt_length_mean": float(np.mean(gt_lengths)) if gt_lengths else 0.0,
        "gt_length_median": float(np.median(gt_lengths)) if gt_lengths else 0.0,
        "pred_lengths": pred_lengths,
        "gt_lengths": gt_lengths,
    }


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

    # Reference baselines (random / whole video / centre segment).
    results_dir = Path(args.results_dir)
    baseline_rows = []
    for method in ("random", "whole", "centre"):
        draws = baseline_records(records, method, seed=42, n_draws=100)
        for split in SPLITS:
            point, ci = baseline_summary(draws, split)
            split_records = [r for r in records if r["split"] == split]
            row = {"method": method, "split": split, "n_queries": len(split_records)}
            for threshold in IOU_THRESHOLDS:
                row[f"R@1@{threshold:.1f}"] = point[f"R@1@{threshold:.1f}"]
            row["mIoU"] = point["mIoU"]
            for metric in BOOTSTRAP_METRICS:
                row[f"{metric}_ci_lo"] = ci[metric]["ci_lo"]
                row[f"{metric}_ci_hi"] = ci[metric]["ci_hi"]
            baseline_rows.append(row)
    baselines_path = results_dir / "baselines.csv"
    fieldnames = ["method", "split", "n_queries"] + [
        f"R@1@{t:.1f}" for t in IOU_THRESHOLDS
    ] + ["mIoU"] + [f"{m}_ci_lo" for m in BOOTSTRAP_METRICS] + [
        f"{m}_ci_hi" for m in BOOTSTRAP_METRICS
    ]
    with baselines_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in baseline_rows:
            writer.writerow(
                {
                    key: (f"{row[key]:.4f}" if isinstance(row[key], float) else row[key])
                    for key in fieldnames
                }
            )

    # Diagnostic on the model predictions.
    diag = diagnostic(records, config, Path(args.raw_dir))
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
        f"pred_len_median={diag['pred_length_median']:.2f} "
        f"gt_len_median={diag['gt_length_median']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
