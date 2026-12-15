"""Build the embedding cache for all videos in data/raw."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import index  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    raw = Path(args.raw_dir)
    videos = sorted(raw.glob("*.mp4"))
    if not videos:
        print(f"No videos found in {raw}")
        return 1
    for video in videos:
        start = time.perf_counter()
        indexed = index(str(video), config)
        elapsed = time.perf_counter() - start
        state = "cache hit" if indexed["cache_hit"] else "indexed"
        print(
            f"{video.name}: {state}, {len(indexed['timestamps'])} frames, "
            f"{len(indexed['embeddings'])} embedded, key {indexed['key']}, "
            f"{elapsed:.2f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
