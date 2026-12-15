"""Run the ablation over the CCTV-specific flags and pick a final config on dev."""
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
from src.embed import load_detector  # noqa: E402
from src.bootstrap import paired_bootstrap  # noqa: E402
from src.evaluate import IOU_THRESHOLDS, BOOTSTRAP_METRICS, evaluate_entries, git_commit, summarise, summarise_with_ci  # noqa: E402
from src.pipeline import index  # noqa: E402

# Single-flag experiments over the baseline config.
EXPERIMENTS: list[tuple[str, dict[str, object]]] = [
    ("baseline", {}),
    ("E1_motion_gating", {"use_motion_gating": True}),
    ("E2_tiling", {"use_tiling": True}),
    ("E3_detector_crops", {"use_detector_crops": True}),
    ("E4_prompt_template", {"prompt_template": "a CCTV frame of {query}"}),
    ("E5_background_subtraction", {"use_background_subtraction": True}),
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


def row_for(
    setting: str,
    overrides: dict[str, object],
    entries: list[dict[str, object]],
    raw_dir: Path,
    config: dict[str, object],
    baseline_records: list[dict[str, object]] | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate a config on all entries and time cold indexing."""
    records = evaluate_entries(entries, raw_dir, config)
    dev = summarise_with_ci(records, "dev")
    test = summarise_with_ci(records, "test")
    total_time, n_videos = index_time(entries, raw_dir, config)
    row: dict[str, object] = {
        "setting": setting,
        "flags": flags_text(overrides),
        "dev_n_queries": dev["n_queries"],
        **metric_cells(dev, "dev_"),
        "test_n_queries": test["n_queries"],
        **metric_cells(test, "test_"),
        "n_videos": n_videos,
        "indexing_time_total_s": total_time,
        "indexing_time_per_video_s": total_time / n_videos if n_videos else 0.0,
    }
    # bootstrap CI columns for dev/test metrics
    for split_name, split_obj in (("dev", dev), ("test", test)):
        for m in BOOTSTRAP_METRICS:
            row[f"{split_name}_{m}_ci_lo"] = split_obj[f"{m}_ci_lo"]
            row[f"{split_name}_{m}_ci_hi"] = split_obj[f"{m}_ci_hi"]
    # paired difference vs baseline (mIoU) with CI
    if baseline_records is not None:
        for split_name in ("dev", "test"):
            base_split = [r for r in baseline_records if r["split"] == split_name]
            cand_split = [r for r in records if r["split"] == split_name]
            paired = paired_bootstrap(base_split, cand_split)
            row[f"{split_name}_mIoU_diff"] = paired["mIoU"]["point_diff"]
            row[f"{split_name}_mIoU_diff_ci_lo"] = paired["mIoU"]["ci_lo"]
            row[f"{split_name}_mIoU_diff_ci_hi"] = paired["mIoU"]["ci_hi"]
    else:
        for split_name in ("dev", "test"):
            row[f"{split_name}_mIoU_diff"] = 0.0
            row[f"{split_name}_mIoU_diff_ci_lo"] = 0.0
            row[f"{split_name}_mIoU_diff_ci_hi"] = 0.0
    return row, records


def is_better(candidate: dict[str, object], current: dict[str, object]) -> bool:
    """Compare two dev metric rows: higher mIoU, then higher R@1@0.5."""
    if candidate["mIoU"] > current["mIoU"] + 1e-9:
        return True
    if abs(candidate["mIoU"] - current["mIoU"]) <= 1e-9:
        return candidate["R@1@0.5"] > current["R@1@0.5"] + 1e-9
    return False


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
    raw_dir = Path(args.raw_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    dev_entries = [entry for entry in entries if entry["split"] == "dev"]

    # Warm up the embedding model and detector so timing is not dominated by loads.
    from src.embed import embed_text, load_model

    load_model(str(base_config["model"]))
    embed_text("warm up", str(base_config["model"]))
    load_detector(str(base_config["detector_model"]))

    rows: list[dict[str, object]] = []
    single_records: list[dict[str, object]] | None = None
    print(f"git commit: {git_commit()}")
    for name, overrides in EXPERIMENTS:
        config = {**base_config, **overrides}
        row, records = row_for(name, overrides, entries, raw_dir, config)
        rows.append(row)
        if name == "baseline":
            single_records = records
        print(
            f"{name:<30} dev mIoU={row['dev_mIoU']:.3f} "
            f"dev R@1@0.5={row['dev_R@1@0.5']:.3f} "
            f"test mIoU={row['test_mIoU']:.3f} "
            f"index={row['indexing_time_total_s']:.1f}s"
        )

    # Adopt a flag only if its paired dev mIoU interval versus baseline excludes zero.
    selection: list[dict[str, object]] = []
    chosen: dict[str, object] = {}
    baseline_records = single_records or []
    for name, overrides in EXPERIMENTS[1:]:
        candidate = {**overrides}
        config = {**base_config, **candidate}
        candidate_records = evaluate_entries(entries, raw_dir, config)
        dev_base = [r for r in baseline_records if r["split"] == "dev"]
        dev_cand = [r for r in candidate_records if r["split"] == "dev"]
        paired = paired_bootstrap(dev_base, dev_cand)
        diff_lo = paired["mIoU"]["ci_lo"]
        diff_hi = paired["mIoU"]["ci_hi"]
        accepted = diff_lo > 0
        selection.append(
            {
                "tried": name,
                "candidate_flags": candidate,
                "dev_mIoU_diff": paired["mIoU"]["point_diff"],
                "dev_mIoU_diff_ci_lo": diff_lo,
                "dev_mIoU_diff_ci_hi": diff_hi,
                "accepted": accepted,
            }
        )
        print(
            "selection try {:<28} dev mIoU diff={:+.3f} CI=[{:+.3f}, {:+.3f}] accepted={}".format(
                name, paired["mIoU"]["point_diff"], diff_lo, diff_hi, accepted
            )
        )
        if accepted:
            chosen = {**chosen, **candidate}

    final_row, final_records = row_for(
        "final_combination", chosen, entries, raw_dir, {**base_config, **chosen},
        baseline_records=baseline_records,
    )

    rows.append(final_row)
    print(
        f"{'final_combination':<30} dev mIoU={final_row['dev_mIoU']:.3f} "
        f"test mIoU={final_row['test_mIoU']:.3f} flags={flags_text(chosen)}"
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
            writer.writerow(
                {
                    key: (f"{row[key]:.4f}" if isinstance(row[key], float) else row[key])
                    for key in fieldnames
                }
            )

    final_config = {**base_config, **chosen}
    Path(args.out_config).write_text(yaml.safe_dump(final_config, sort_keys=False))
    (results_dir / "final_predictions.json").write_text(
        json.dumps(final_records, indent=2) + "\n", encoding="utf-8"
    )
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "base_config": base_config,
        "experiments": [
            {"name": name, "overrides": overrides} for name, overrides in EXPERIMENTS
        ],
        "selection_split": "dev",
        "selection_metric": "dev mIoU (tie-break dev R@1@0.5)",
        "selection_trace": selection,
        "final_flags": chosen,
        "final_config": final_config,
    }
    (results_dir / "ablation_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved: {csv_path}, {args.out_config}, final_predictions.json, ablation_meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
