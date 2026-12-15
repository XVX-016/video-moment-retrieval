"""Scan data/raw and create an annotation skeleton in data/annotations/queries.json."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import save_annotations, scan_videos, total_size_gb  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument(
        "--out", default=str(ROOT / "data" / "annotations" / "queries.json")
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing skeleton"
    )
    args = parser.parse_args()

    videos = scan_videos(args.raw_dir)
    out = Path(args.out)
    print(f"Found {len(videos)} videos in {args.raw_dir} ({total_size_gb(args.raw_dir):.3f} GB)")
    print(f"{'video':<24} {'duration_s':>10} {'fps':>6} {'width':>6} {'height':>7}")
    for v in videos:
        print(
            f"{v['video']:<24} {v['duration']:10.1f} {v['fps']:6.1f} "
            f"{v['width']:6d} {v['height']:7d}"
        )

    if out.exists() and not args.overwrite:
        print(f"{out} already exists; use --overwrite to replace it")
        return 0

    skeleton = [
        {
            "video": v["video"],
            "query": "",
            "start": 0.0,
            "end": round(min(5.0, v["duration"]), 2),
            "split": "dev",
        }
        for v in videos
    ]
    save_annotations(skeleton, out)
    print(f"Wrote {len(skeleton)} skeleton entries to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
