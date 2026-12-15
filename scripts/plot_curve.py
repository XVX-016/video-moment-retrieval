"""Plot score-vs-time curves with the labelled segment shaded."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import load_annotations  # noqa: E402
from src.localize import locate, smooth  # noqa: E402
from src.pipeline import index, score_curve  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "indices",
        nargs="*",
        type=int,
        help="indices into queries.json (default: all entries)",
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument(
        "--annotations", default=str(ROOT / "data" / "annotations" / "queries.json")
    )
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "plots"))
    parser.add_argument(
        "--predict",
        action="store_true",
        help="also draw the top-1 predicted segment",
    )
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    entries = load_annotations(args.annotations)
    indices = args.indices or list(range(len(entries)))
    raw = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for position in indices:
        entry = entries[position]
        video_path = str(raw / entry["video"])
        start = time.perf_counter()
        indexed = index(video_path, config)
        curve = score_curve(video_path, entry["query"], config)
        elapsed = time.perf_counter() - start
        timestamps = indexed["timestamps"]

        inside = (timestamps >= entry["start"]) & (timestamps <= entry["end"])
        peak = float(curve.max())
        peak_time = float(timestamps[int(curve.argmax())])
        mean_in = float(curve[inside].mean()) if inside.any() else float("nan")
        mask_out = ~inside
        mean_out = float(curve[mask_out].mean()) if mask_out.any() else float("nan")
        peak_in = bool(inside[int(curve.argmax())])

        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(timestamps, curve, color="#1f77b4", linewidth=1.6)
        ax.axvspan(
            entry["start"],
            entry["end"],
            color="#ff7f0e",
            alpha=0.25,
            label=f"labelled {entry['start']:.0f}-{entry['end']:.0f}s",
        )
        if args.predict:
            predictions = locate(
                smooth(curve, int(config["smooth_window"])),
                fps=float(config["fps"]),
                threshold_ratio=float(config["threshold_ratio"]),
                top_k=int(config["top_k"]),
                nms_iou=float(config["nms_iou"]),
                min_len=float(config["min_len"]),
                max_len=float(config["max_len"]),
            )
            if predictions:
                pred_start, pred_end, pred_score = predictions[0]
                ax.axvspan(
                    pred_start,
                    pred_end,
                    facecolor="none",
                    edgecolor="#d62728",
                    linestyle="dashed",
                    linewidth=1.8,
                    label=f"predicted {pred_start:.0f}-{pred_end:.0f}s",
                )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Cosine similarity")
        ax.set_title(f"{entry['video']} [{entry['split']}] - {entry['query']}")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = f"q{position:02d}_{Path(entry['video']).stem}.png"
        out_path = out_dir / name
        fig.savefig(out_path, dpi=120)
        plt.close(fig)

        print(
            f"q{position:02d} {entry['video']} [{entry['split']}] "
            f"cache={'hit' if indexed['cache_hit'] else 'miss'} "
            f"{elapsed:.2f}s peak={peak:.3f}@{peak_time:.0f}s "
            f"in={mean_in:.3f} out={mean_out:.3f} "
            f"peak_in_segment={peak_in} -> {out_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
