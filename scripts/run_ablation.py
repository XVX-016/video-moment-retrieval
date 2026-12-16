"""Run the ablation over the CCTV-specific flags and pick a final config on dev.

Candidates are evaluated on dev only and accepted when the paired cluster-bootstrap
95% interval of their dev mIoU difference versus baseline excludes zero (lower
bound > 0). The final combined config is evaluated once on all entries (dev and
test). The test split is not used for candidate selection.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import load_annotations  # noqa: E402
from src.breakdown import breakdown_meta, breakdown_rows  # noqa: E402
from src.bootstrap import paired_bootstrap  # noqa: E402
from src.diagnostics import peak_diagnostic  # noqa: E402
from src.embed import load_detector  # noqa: E402
from src.evaluate import (  # noqa: E402
    BOOTSTRAP_METRICS,
    IOU_THRESHOLDS,
    evaluate_entries,
    git_commit,
    summarise_with_ci,
)
from src.pipeline import index  # noqa: E402

# Single-flag experiments over the baseline config.
EXPERIMENTS: list[dict[str, object]] = [
    {"name": "baseline", "overrides": {}, "group": None},
    {"name": "E1_motion_gating", "overrides": {"use_motion_gating": True}, "group": None},
    {"name": "E2_tiling", "overrides": {"use_tiling": True}, "group": None},
    {"name": "E3_detector_crops", "overrides": {"use_detector_crops": True}, "group": None},
    {"name": "E4_prompt_template", "overrides": {"prompt_template": "a CCTV frame of {query}"}, "group": None},
    {"name": "E5_background_subtraction", "overrides": {"use_background_subtraction": True}, "group": None},
    {"name": "E7_first_clause", "overrides": {"query_shortening": "first_clause"}, "group": "query_shortening"},
    {"name": "E7_mean_clauses", "overrides": {"query_shortening": "mean_clauses"}, "group": "query_shortening"},
    {"name": "E6_larger_model", "overrides": {"use_larger_model": True}, "group": None},
]


def flags_text(overrides: dict[str, object]) -> str:
    """Return a compact text form of the experiment overrides."""
    if not overrides:
        return "none (baseline)"
    return "; ".join(f"{key}={value}" for key, value in overrides.items())


def index_time(
    entries: list[dict[str, object]], raw_dir: Path, config: dict[str, object]
) -> tuple[float, int]:
    """Return (total seconds, videos) to cold-index every video in ``entries``."""
    videos = sorted({str(entry["video"]) for entry in entries})
    with tempfile.TemporaryDirectory() as tmp:
        timed_config = {**config, "cache_dir": tmp}
        start = time.perf_counter()
        for video in videos:
            index(str(raw_dir / video), timed_config)
        elapsed = time.perf_counter() - start
    return elapsed, len(videos)


def metric_cells(row: dict[str, object], prefix: str) -> dict[str, object]:
    """Return metric columns for one split with a prefix."""
    cells: dict[str, object] = {}
    for threshold in IOU_THRESHOLDS:
        cells[f"{prefix}R@1@{threshold:.1f}"] = row[f"R@1@{threshold:.1f}"]
    cells[f"{prefix}mIoU"] = row["mIoU"]
    return cells


def add_ci_cells(row: dict[str, object], split_name: str, summary: dict[str, object]) -> None:
    """Copy cluster-bootstrap CI columns from ``summary`` into ``row``."""
    for metric in BOOTSTRAP_METRICS:
        row[f"{split_name}_{metric}_ci_lo"] = summary[f"{metric}_ci_lo"]
        row[f"{split_name}_{metric}_ci_hi"] = summary[f"{metric}_ci_hi"]


def dev_row(
    name: str,
    overrides: dict[str, object],
    entries_dev: list[dict[str, object]],
    raw_dir: Path,
    config: dict[str, object],
    baseline_dev: list[dict[str, object]] | None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate a config on dev only, with paired diff vs baseline and index time."""
    records = evaluate_entries(entries_dev, raw_dir, config)
    dev = summarise_with_ci(records, "dev")
    total_time, n_videos = index_time(entries_dev, raw_dir, config)
    row: dict[str, object] = {
        "setting": name,
        "flags": flags_text(overrides),
        "dev_n_queries": dev["n_queries"],
        **metric_cells(dev, "dev_"),
        "n_videos": n_videos,
        "indexing_time_total_s": total_time,
        "indexing_time_per_video_s": total_time / n_videos if n_videos else 0.0,
    }
    add_ci_cells(row, "dev", dev)
    if baseline_dev is not None:
        paired = paired_bootstrap(baseline_dev, records)
        row["dev_mIoU_diff"] = paired["mIoU"]["point_diff"]
        row["dev_mIoU_diff_ci_lo"] = paired["mIoU"]["ci_lo"]
        row["dev_mIoU_diff_ci_hi"] = paired["mIoU"]["ci_hi"]
    else:
        row["dev_mIoU_diff"] = 0.0
        row["dev_mIoU_diff_ci_lo"] = 0.0
        row["dev_mIoU_diff_ci_hi"] = 0.0
    return row, records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument(
        "--annotations", default=str(ROOT / "data" / "annotations" / "queries.json")
    )
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--out-config", default=str(ROOT / "configs" / "final.yaml"))
    args = parser.parse_args()

    base_config = yaml.safe_load(Path(args.config).read_text())
    entries = load_annotations(args.annotations)
    entries_dev = [entry for entry in entries if entry.get("split") == "dev"]
    raw_dir = Path(args.raw_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Warm up the embedding model and detector so timing is not dominated by loads.
    from src.embed import embed_text, load_model

    load_model(str(base_config["model"]))
    embed_text("warm up", str(base_config["model"]))
    load_detector(str(base_config["detector_model"]))

    print(f"git commit: {git_commit()}")
    print(f"candidates evaluated on dev only ({len(entries_dev)} queries); test run once for final config")

    rows: list[dict[str, object]] = []
    records_by_name: dict[str, list[dict[str, object]]] = {}
    timings: dict[str, tuple[float, int]] = {}

    # Baseline on dev.
    baseline_row, baseline_records = dev_row(
        "baseline", {}, entries_dev, raw_dir, base_config, None
    )
    rows.append(baseline_row)
    records_by_name["baseline"] = baseline_records
    timings[flags_text({})] = (
        float(baseline_row["indexing_time_total_s"]),
        int(baseline_row["n_videos"]),
    )
    print(
        f"{'baseline':<30} dev mIoU={baseline_row['dev_mIoU']:.3f} "
        f"dev R@1@0.5={baseline_row['dev_R@1@0.5']:.3f} "
        f"index={baseline_row['indexing_time_total_s']:.1f}s"
    )

    selection: list[dict[str, object]] = []
    for experiment in EXPERIMENTS[1:]:
        name = str(experiment["name"])
        overrides = dict(experiment["overrides"])
        config = {**base_config, **overrides}
        row, records = dev_row(
            name, overrides, entries_dev, raw_dir, config, baseline_records
        )
        rows.append(row)
        records_by_name[name] = records
        timings[flags_text(overrides)] = (
            float(row["indexing_time_total_s"]),
            int(row["n_videos"]),
        )
        diff = float(row["dev_mIoU_diff"])
        diff_lo = float(row["dev_mIoU_diff_ci_lo"])
        diff_hi = float(row["dev_mIoU_diff_ci_hi"])
        accepted = diff_lo > 0
        selection.append(
            {
                "tried": name,
                "candidate_flags": overrides,
                "group": experiment.get("group"),
                "dev_mIoU": row["dev_mIoU"],
                "dev_mIoU_diff": diff,
                "dev_mIoU_diff_ci_lo": diff_lo,
                "dev_mIoU_diff_ci_hi": diff_hi,
                "accepted": accepted,
                "combined": False,
            }
        )
        print(
            f"{name:<30} dev mIoU={row['dev_mIoU']:.3f} "
            f"dev R@1@0.5={row['dev_R@1@0.5']:.3f} "
            f"diff={diff:+.3f} CI=[{diff_lo:+.3f}, {diff_hi:+.3f}] "
            f"accepted={accepted} index={row['indexing_time_total_s']:.1f}s"
        )

    # Combine accepted flags. At most one variant per conflict group; keep the
    # accepted variant with the higher dev mIoU.
    chosen: dict[str, object] = {}
    grouped: dict[str, list[dict[str, object]]] = {}
    for entry in selection:
        if not entry["accepted"]:
            continue
        group = entry.get("group")
        if group is None:
            chosen.update(entry["candidate_flags"])  # type: ignore[arg-type]
            entry["combined"] = True
        else:
            grouped.setdefault(str(group), []).append(entry)
    for entries_in_group in grouped.values():
        best = max(
            entries_in_group,
            key=lambda item: (float(item["dev_mIoU"]), float(item["dev_mIoU_diff"])),
        )
        chosen.update(best["candidate_flags"])  # type: ignore[arg-type]
        best["combined"] = True

    final_config = {**base_config, **chosen}
    # Final evaluation: all entries (dev + test) once.
    final_records = evaluate_entries(entries, raw_dir, final_config)
    dev_summary = summarise_with_ci(final_records, "dev")
    test_summary = summarise_with_ci(final_records, "test")
    dev_final = [r for r in final_records if r["split"] == "dev"]
    test_final = [r for r in final_records if r["split"] == "test"]
    paired_dev = paired_bootstrap(baseline_records, dev_final)

    # Baseline test predictions were produced by the earlier baseline run; reuse
    # them for the paired test difference instead of running test candidates.
    baseline_test_records: list[dict[str, object]] = []
    baseline_test_path = results_dir / "baseline_predictions.json"
    if baseline_test_path.exists():
        stored = json.loads(baseline_test_path.read_text(encoding="utf-8"))
        baseline_test_records = [r for r in stored if r.get("split") == "test"]
    if baseline_test_records and len(baseline_test_records) == len(test_final):
        paired_test = paired_bootstrap(baseline_test_records, test_final)
    else:
        paired_test = None
        print("warning: baseline test predictions missing or mismatched; test diff left blank")

    # Fill test metrics for the baseline row from stored baseline predictions
    # (no new test evaluation is run for candidate settings).
    baseline_row_out = dict(baseline_row)
    if baseline_test_records:
        baseline_test_summary = summarise_with_ci(baseline_test_records, "test")
        baseline_row_out["test_n_queries"] = baseline_test_summary["n_queries"]
        baseline_row_out.update(metric_cells(baseline_test_summary, "test_"))
        add_ci_cells(baseline_row_out, "test", baseline_test_summary)
        baseline_row_out["test_mIoU_diff"] = 0.0
        baseline_row_out["test_mIoU_diff_ci_lo"] = 0.0
        baseline_row_out["test_mIoU_diff_ci_hi"] = 0.0
    rows[0] = baseline_row_out

    chosen_text = flags_text(chosen)
    if chosen_text in timings:
        final_time, final_videos = timings[chosen_text]
    else:
        final_time, final_videos = index_time(entries_dev, raw_dir, final_config)

    final_row: dict[str, object] = {
        "setting": "final_combination",
        "flags": chosen_text,
        "dev_n_queries": dev_summary["n_queries"],
        **metric_cells(dev_summary, "dev_"),
        "test_n_queries": test_summary["n_queries"],
        **metric_cells(test_summary, "test_"),
        "n_videos": final_videos,
        "indexing_time_total_s": final_time,
        "indexing_time_per_video_s": final_time / final_videos if final_videos else 0.0,
        "dev_mIoU_diff": paired_dev["mIoU"]["point_diff"],
        "dev_mIoU_diff_ci_lo": paired_dev["mIoU"]["ci_lo"],
        "dev_mIoU_diff_ci_hi": paired_dev["mIoU"]["ci_hi"],
    }
    add_ci_cells(final_row, "dev", dev_summary)
    add_ci_cells(final_row, "test", test_summary)
    if paired_test is not None:
        final_row["test_mIoU_diff"] = paired_test["mIoU"]["point_diff"]
        final_row["test_mIoU_diff_ci_lo"] = paired_test["mIoU"]["ci_lo"]
        final_row["test_mIoU_diff_ci_hi"] = paired_test["mIoU"]["ci_hi"]
    rows.append(final_row)

    print(
        f"{'final_combination':<30} dev mIoU={final_row['dev_mIoU']:.3f} "
        f"test mIoU={final_row['test_mIoU']:.3f} flags={chosen_text}"
    )

    fieldnames = [
        "setting",
        "flags",
        "dev_n_queries",
        *(f"dev_R@1@{threshold:.1f}" for threshold in IOU_THRESHOLDS),
        "dev_mIoU",
        *(f"dev_R@1@{threshold:.1f}_ci_lo" for threshold in IOU_THRESHOLDS),
        *(f"dev_R@1@{threshold:.1f}_ci_hi" for threshold in IOU_THRESHOLDS),
        "dev_mIoU_ci_lo",
        "dev_mIoU_ci_hi",
        "dev_mIoU_diff",
        "dev_mIoU_diff_ci_lo",
        "dev_mIoU_diff_ci_hi",
        "test_n_queries",
        *(f"test_R@1@{threshold:.1f}" for threshold in IOU_THRESHOLDS),
        "test_mIoU",
        *(f"test_R@1@{threshold:.1f}_ci_lo" for threshold in IOU_THRESHOLDS),
        *(f"test_R@1@{threshold:.1f}_ci_hi" for threshold in IOU_THRESHOLDS),
        "test_mIoU_ci_lo",
        "test_mIoU_ci_hi",
        "test_mIoU_diff",
        "test_mIoU_diff_ci_lo",
        "test_mIoU_diff_ci_hi",
        "n_videos",
        "indexing_time_total_s",
        "indexing_time_per_video_s",
    ]
    csv_path = results_dir / "ablation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out: dict[str, object] = {}
            for key in fieldnames:
                value = row.get(key)
                if value is None:
                    out[key] = ""
                elif isinstance(value, float):
                    out[key] = f"{value:.4f}"
                else:
                    out[key] = value
            writer.writerow(out)

    Path(args.out_config).write_text(yaml.safe_dump(final_config, sort_keys=False))

    # Final diagnostics and descriptive breakdown (all 94 queries).
    diag = peak_diagnostic(final_records, final_config, raw_dir)
    (results_dir / "final_diagnostics.json").write_text(
        json.dumps(diag, indent=2) + "\n", encoding="utf-8"
    )
    breakdown_items = [
        {
            "video": record["video"],
            "query": record["query"],
            "split": record["split"],
            "iou": record["iou"],
            "peak_in_gt": item["peak_in_gt"],
        }
        for record, item in zip(final_records, diag["per_query"])
    ]
    breakdown = breakdown_rows(breakdown_items)
    breakdown_fields = [
        "group_type",
        "group",
        "n_queries",
        "n_videos",
        "peak_in_gt_fraction",
        "R@1@0.5",
        "note",
    ]
    breakdown_path = results_dir / "breakdown.csv"
    with breakdown_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=breakdown_fields)
        writer.writeheader()
        for row in breakdown:
            writer.writerow(
                {
                    key: (f"{row[key]:.4f}" if isinstance(row[key], float) else row[key])
                    for key in breakdown_fields
                }
            )
    breakdown_meta_out = {
        **breakdown_meta(len(final_records)),
        "split": "all (dev + test)",
        "config": final_config,
    }
    (results_dir / "breakdown_meta.json").write_text(
        json.dumps(breakdown_meta_out, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"final peak-in-GT: {diag['peak_in_gt_fraction']:.3f} "
        f"CI [{diag['peak_in_gt_ci_lo']:.3f}, {diag['peak_in_gt_ci_hi']:.3f}] "
        f"chance={diag['chance_level']:.3f} "
        f"CI [{diag['chance_level_ci_lo']:.3f}, {diag['chance_level_ci_hi']:.3f}]"
    )
    print("breakdown (descriptive only):")
    for row in breakdown:
        print(
            f"  {row['group_type']:<10} {row['group']:<15} n={row['n_queries']:>2} "
            f"peak_in_gt={row['peak_in_gt_fraction']:.3f} R@1@0.5={row['R@1@0.5']:.3f}"
        )

    (results_dir / "final_predictions.json").write_text(
        json.dumps(final_records, indent=2) + "\n", encoding="utf-8"
    )
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "base_config": base_config,
        "experiments": EXPERIMENTS,
        "selection_split": "dev",
        "selection_rule": "paired cluster bootstrap 95% CI of dev mIoU diff vs baseline; accept if lower bound > 0",
        "selection_trace": selection,
        "conflict_rule": "at most one variant per conflict group (query_shortening); keep the accepted variant with higher dev mIoU",
        "final_flags": chosen,
        "final_config": final_config,
        "test_policy": "candidates evaluated on dev only; test evaluated once for final_combination",
        "indexing_time_scope": "dev-split videos",
        "baseline_test_source": str(baseline_test_path) if baseline_test_records else None,
        "breakdown_note": "descriptive only",
    }
    (results_dir / "ablation_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"saved: {csv_path}, {args.out_config}, final_predictions.json, "
        "ablation_meta.json, final_diagnostics.json, breakdown.csv, breakdown_meta.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
