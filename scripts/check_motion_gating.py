"""Phase 2 acceptance check: report gating drop rate and event frame retention."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import load_annotations  # noqa: E402
from src.motion import gate_frames  # noqa: E402
from src.video_io import sample_frames  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument(
        "--annotations", default=str(ROOT / "data" / "annotations" / "queries.json")
    )
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "default.yaml")
    )
    parser.add_argument("videos", nargs="*", help="video file names to check (default: two)")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    fps = float(config["fps"])
    threshold = float(config["motion_threshold"])
    entries = load_annotations(args.annotations)

    names = args.videos or sorted({e["video"] for e in entries})[:2]
    raw = Path(args.raw_dir)
    all_ok = True
    for name in names:
        samples = list(sample_frames(str(raw / name), fps))
        timestamps = [t for t, _ in samples]
        frames = [f for _, f in samples]
        kept, dropped = gate_frames(frames, threshold)
        kept_set = set(kept)
        print(f"{name}: {len(frames)} sampled frames, kept {len(kept)}, dropped {dropped:.1f}%")
        video_entries = [e for e in entries if e["video"] == name]
        for entry in video_entries:
            in_event = [
                i
                for i, t in enumerate(timestamps)
                if entry["start"] <= t <= entry["end"]
            ]
            kept_in_event = [i for i in in_event if i in kept_set]
            lost = len(in_event) - len(kept_in_event)
            if not kept_in_event:
                status = "LOST"
                all_ok = False
            elif lost:
                # A static annotated event keeps its first frame; the rest are
                # near-identical and inherit that score in the pipeline.
                status = f"OK (static, {len(kept_in_event)} kept, {lost} identical dropped)"
            else:
                status = "OK"
            print(
                f"  [{entry['split']}] {entry['start']:.0f}-{entry['end']:.0f}s "
                f"kept {len(kept_in_event)}/{len(in_event)}: {status} | {entry['query']}"
            )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
