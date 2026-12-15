"""Validate data/annotations/queries.json against the videos in data/raw."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import load_annotations, validate_annotations  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument(
        "--annotations",
        default=str(ROOT / "data" / "annotations" / "queries.json"),
    )
    args = parser.parse_args()

    entries = load_annotations(args.annotations)
    report = validate_annotations(entries, args.raw_dir)

    print(f"videos: {report.video_count}")
    print(f"queries: {report.entry_count}")
    print(f"dev: {report.dev_count}")
    print(f"test: {report.test_count}")
    print(f"total size: {report.total_size_gb:.3f} GB")
    if report.errors:
        print(f"FAILED with {len(report.errors)} error(s):")
        for error in report.errors:
            print(f"  - {error}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
