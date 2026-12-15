"""Generate the synthetic CCTV-style demo dataset and its annotation file.

All footage is drawn procedurally (no real people), so it is safe to share.
The output videos go to data/raw (gitignored); queries.json is tracked.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import save_annotations  # noqa: E402

WIDTH, HEIGHT, FPS = 640, 360, 5

# BGR colours
RED = (30, 30, 220)
BLUE = (200, 80, 30)
GREEN = (40, 150, 40)
YELLOW = (20, 200, 230)
WHITE = (235, 235, 235)
BLACK = (35, 35, 35)
GRAY = (120, 120, 120)


def make_background(scene: str) -> np.ndarray:
    """Return a static background frame for a scene name."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    if scene == "parking_lot":
        img[:] = (95, 98, 102)
        img[:70] = (150, 140, 130)  # building strip
        for x in range(40, WIDTH, 110):
            cv2.line(img, (x, 190), (x, 350), (230, 230, 230), 2)
        cv2.line(img, (0, 190), (WIDTH, 190), (230, 230, 230), 2)
    elif scene == "gate":
        img[:] = (105, 108, 112)
        img[:150] = (185, 190, 195)  # wall
        cv2.rectangle(img, (250, 120), (390, 330), (60, 60, 60), -1)  # gate gap
        for x in range(255, 390, 18):
            cv2.line(img, (x, 120), (x, 330), (200, 200, 200), 2)
        cv2.rectangle(img, (240, 110), (255, 330), (120, 120, 120), -1)
        cv2.rectangle(img, (385, 110), (400, 330), (120, 120, 120), -1)
    elif scene == "street":
        img[:] = (95, 95, 95)
        img[:, :] = (80, 82, 86)
        img[:130] = (160, 165, 170)  # far sidewalk
        img[330:] = (170, 175, 180)  # near sidewalk
        for x in range(0, WIDTH, 90):
            cv2.line(img, (x, 230), (x + 45, 230), (220, 220, 220), 3)
    elif scene == "warehouse":
        img[:] = (120, 125, 130)
        for x in range(20, WIDTH - 40, 150):
            cv2.rectangle(img, (x, 40), (x + 110, 130), (90, 95, 105), -1)
            cv2.rectangle(img, (x, 40), (x + 110, 130), (60, 65, 75), 2)
        cv2.line(img, (0, 300), (WIDTH, 300), (40, 200, 230), 3)
    elif scene == "corridor":
        img[:] = (160, 160, 168)
        img[:, :110] = (120, 120, 128)
        img[:, WIDTH - 110 :] = (120, 120, 128)
        for y in range(0, HEIGHT, 90):
            cv2.line(img, (110, y), (WIDTH - 110, y), (140, 140, 148), 1)
    elif scene == "entrance":
        img[:] = (100, 104, 108)
        img[:170] = (190, 185, 180)
        cv2.rectangle(img, (280, 80), (360, 300), (55, 55, 55), -1)  # door
        cv2.rectangle(img, (270, 70), (370, 300), (120, 120, 120), 3)
    else:
        img[:] = (100, 100, 100)
    return img


def draw_person(
    frame: np.ndarray,
    cx: float,
    base_y: float,
    shirt: tuple[int, int, int],
    bag_color: tuple[int, int, int] | None = None,
    scale: float = 1.0,
) -> None:
    """Draw a simple person figure centred at ``cx`` standing on ``base_y``."""
    h = int(70 * scale)
    head_r = max(7, int(11 * scale))
    shoulder_y = int(base_y - h + head_r * 2)
    cv2.circle(frame, (int(cx), int(base_y - h + head_r)), head_r, (190, 200, 230), -1)
    cv2.rectangle(
        frame,
        (int(cx - 13 * scale), shoulder_y),
        (int(cx + 13 * scale), shoulder_y + int(32 * scale)),
        shirt,
        -1,
    )
    cv2.line(
        frame,
        (int(cx - 6 * scale), shoulder_y + int(32 * scale)),
        (int(cx - 8 * scale), int(base_y)),
        (45, 45, 60),
        3,
    )
    cv2.line(
        frame,
        (int(cx + 6 * scale), shoulder_y + int(32 * scale)),
        (int(cx + 8 * scale), int(base_y)),
        (45, 45, 60),
        3,
    )
    if bag_color is not None:
        cv2.rectangle(
            frame,
            (int(cx + 14 * scale), shoulder_y + int(14 * scale)),
            (int(cx + 30 * scale), shoulder_y + int(34 * scale)),
            bag_color,
            -1,
        )
        cv2.line(
            frame,
            (int(cx + 20 * scale), shoulder_y + int(14 * scale)),
            (int(cx + 10 * scale), shoulder_y + int(2 * scale)),
            bag_color,
            2,
        )


def draw_car(
    frame: np.ndarray,
    cx: float,
    base_y: float,
    color: tuple[int, int, int],
    scale: float = 1.0,
) -> None:
    """Draw a simple car centred at ``cx`` on ``base_y``."""
    w, h = int(110 * scale), int(40 * scale)
    x0, x1 = int(cx - w / 2), int(cx + w / 2)
    top = int(base_y - h)
    cv2.rectangle(frame, (x0, top), (x1, int(base_y)), color, -1)
    cv2.rectangle(
        frame,
        (int(cx - w * 0.28), int(top - 22 * scale)),
        (int(cx + w * 0.28), top),
        color,
        -1,
    )
    cv2.rectangle(
        frame,
        (int(cx - w * 0.22), int(top - 17 * scale)),
        (int(cx + w * 0.22), top - 3),
        (150, 180, 200),
        -1,
    )
    r = int(12 * scale)
    for wx in (int(cx - w * 0.3), int(cx + w * 0.3)):
        cv2.circle(frame, (wx, int(base_y)), r, (25, 25, 25), -1)
        cv2.circle(frame, (wx, int(base_y)), max(3, r // 2), (120, 120, 120), -1)


def draw_bicycle(
    frame: np.ndarray,
    cx: float,
    base_y: float,
    shirt: tuple[int, int, int],
    scale: float = 1.0,
) -> None:
    """Draw a simple cyclist centred at ``cx`` on ``base_y``."""
    r = int(15 * scale)
    for wx in (int(cx - 26 * scale), int(cx + 26 * scale)):
        cv2.circle(frame, (wx, int(base_y - r)), r, (30, 30, 30), 3)
    cv2.line(
        frame,
        (int(cx - 26 * scale), int(base_y - r)),
        (int(cx + 26 * scale), int(base_y - r)),
        (30, 30, 30),
        3,
    )
    draw_person(frame, cx, base_y - 2 * r, shirt, None, scale * 0.85)


def render_event(frame: np.ndarray, event: dict, t: float) -> None:
    """Draw one event on ``frame`` at time ``t`` if it is active."""
    if not (event["start"] <= t <= event["end"]):
        return
    p = (t - event["start"]) / max(1e-6, event["end"] - event["start"])
    kind = event["type"]
    base_y = float(event.get("y", 320))
    scale = float(event.get("scale", 1.0))
    if kind == "person":
        x = event["x0"] + (event["x1"] - event["x0"]) * p
        bag = BAG_COLORS[event["bag"]] if event.get("bag") else None
        draw_person(frame, x, base_y, event["color"], bag, scale)
    elif kind == "car":
        x = event["x0"] + (event["x1"] - event["x0"]) * p
        draw_car(frame, x, base_y, event["color"], scale)
    elif kind == "truck":
        x = event["x0"] + (event["x1"] - event["x0"]) * p
        draw_car(frame, x, base_y, event["color"], scale * 1.5)
    elif kind == "bicycle":
        x = event["x0"] + (event["x1"] - event["x0"]) * p
        draw_bicycle(frame, x, base_y, event["color"], scale)
    elif kind == "pair":
        xa = event["xa0"] + (event["xa1"] - event["xa0"]) * p
        xb = event["xb0"] + (event["xb1"] - event["xb0"]) * p
        draw_person(frame, xa, base_y, event["color_a"], None, scale)
        draw_person(frame, xb, base_y, event["color_b"], None, scale)


BAG_COLORS = {"black": BLACK, "white": WHITE, "red": RED}


def event_query(event: dict) -> str:
    return event["query"]


def build_videos() -> list[dict]:
    """Return the list of video specs with events and queries."""
    return [
        {
            "name": "lot_01.mp4",
            "scene": "parking_lot",
            "duration": 120,
            "events": [
                {"type": "person", "start": 10, "end": 18, "x0": 40, "x1": 600, "y": 320,
                 "color": RED, "query": "a person in a red shirt walks across the parking lot", "split": "dev"},
                {"type": "car", "start": 35, "end": 43, "x0": 600, "x1": 30, "y": 310,
                 "color": WHITE, "query": "a white car drives across the parking lot", "split": "dev"},
                {"type": "person", "start": 60, "end": 70, "x0": 60, "x1": 320, "y": 300,
                 "color": BLUE, "bag": "black", "query": "a person carrying a bag walks to the gate", "split": "test"},
                {"type": "pair", "start": 85, "end": 92, "xa0": 60, "xa1": 280, "xb0": 580, "xb1": 360, "y": 260,
                 "color_a": RED, "color_b": BLUE, "query": "two people walk toward each other", "split": "test"},
                {"type": "person", "start": 100, "end": 106, "x0": 450, "x1": 450, "y": 290,
                 "color": GREEN, "query": "a person in a green shirt stands near the car", "split": "test"},
            ],
        },
        {
            "name": "gate_01.mp4",
            "scene": "gate",
            "duration": 90,
            "events": [
                {"type": "person", "start": 8, "end": 15, "x0": 40, "x1": 320, "y": 310,
                 "color": GREEN, "query": "a person in a green shirt walks to the gate", "split": "dev"},
                {"type": "person", "start": 28, "end": 36, "x0": 600, "x1": 320, "y": 300,
                 "color": BLUE, "bag": "white", "query": "a person carrying a bag walks past the gate", "split": "dev"},
                {"type": "person", "start": 45, "end": 52, "x0": 280, "x1": 280, "y": 290,
                 "color": YELLOW, "query": "a person in a yellow shirt stands near the gate", "split": "test"},
                {"type": "person", "start": 60, "end": 68, "x0": 40, "x1": 600, "y": 330,
                 "color": RED, "query": "a person in a red shirt walks left to right past the gate", "split": "test"},
                {"type": "car", "start": 75, "end": 83, "x0": 60, "x1": 580, "y": 310,
                 "color": WHITE, "scale": 0.9, "query": "a white car drives through the gate", "split": "test"},
            ],
        },
        {
            "name": "street_01.mp4",
            "scene": "street",
            "duration": 150,
            "events": [
                {"type": "car", "start": 12, "end": 20, "x0": 600, "x1": 30, "y": 260,
                 "color": BLACK, "query": "a black car drives down the street", "split": "dev"},
                {"type": "person", "start": 40, "end": 48, "x0": 40, "x1": 600, "y": 345,
                 "color": BLUE, "query": "a person in a blue shirt walks along the sidewalk", "split": "dev"},
                {"type": "person", "start": 65, "end": 74, "x0": 600, "x1": 40, "y": 250,
                 "color": GREEN, "bag": "black", "query": "a person carrying a bag walks on the street", "split": "test"},
                {"type": "truck", "start": 95, "end": 104, "x0": 40, "x1": 600, "y": 280,
                 "color": WHITE, "query": "a white truck drives left to right", "split": "test"},
                {"type": "pair", "start": 120, "end": 128, "xa0": 60, "xa1": 520, "xb0": 120, "xb1": 580, "y": 345,
                 "color_a": RED, "color_b": YELLOW, "query": "two people walk together on the sidewalk", "split": "test"},
            ],
        },
        {
            "name": "warehouse_01.mp4",
            "scene": "warehouse",
            "duration": 100,
            "events": [
                {"type": "person", "start": 8, "end": 15, "x0": 40, "x1": 600, "y": 290,
                 "color": YELLOW, "query": "a person in a yellow shirt walks across the warehouse floor", "split": "dev"},
                {"type": "person", "start": 30, "end": 38, "x0": 600, "x1": 200, "y": 310,
                 "color": GREEN, "bag": "white", "query": "a person carrying a box walks through the warehouse", "split": "dev"},
                {"type": "car", "start": 50, "end": 57, "x0": 40, "x1": 600, "y": 250,
                 "color": WHITE, "scale": 1.1, "query": "a white truck drives past the shelves", "split": "test"},
                {"type": "person", "start": 68, "end": 75, "x0": 180, "x1": 180, "y": 280,
                 "color": BLUE, "query": "a person in a blue shirt stands near the shelves", "split": "test"},
                {"type": "pair", "start": 85, "end": 92, "xa0": 60, "xa1": 250, "xb0": 600, "xb1": 410, "y": 320,
                 "color_a": RED, "color_b": GREEN, "query": "two people walk in the warehouse", "split": "test"},
            ],
        },
        {
            "name": "entrance_01.mp4",
            "scene": "entrance",
            "duration": 180,
            "events": [
                {"type": "person", "start": 15, "end": 23, "x0": 60, "x1": 300, "y": 320,
                 "color": GREEN, "query": "a person in a green shirt walks to the entrance", "split": "dev"},
                {"type": "person", "start": 45, "end": 53, "x0": 600, "x1": 320, "y": 300,
                 "color": BLUE, "bag": "black", "query": "a person carrying a bag walks to the entrance", "split": "dev"},
                {"type": "person", "start": 80, "end": 89, "x0": 320, "x1": 60, "y": 330,
                 "color": RED, "query": "a person in a red shirt walks out of the entrance", "split": "test"},
                {"type": "pair", "start": 115, "end": 124, "xa0": 50, "xa1": 250, "xb0": 600, "xb1": 400, "y": 300,
                 "color_a": YELLOW, "color_b": BLUE, "query": "two people walk toward each other near the entrance", "split": "test"},
                {"type": "car", "start": 150, "end": 158, "x0": 40, "x1": 600, "y": 340,
                 "color": WHITE, "query": "a white car drives past the entrance", "split": "test"},
            ],
        },
        {
            "name": "lot_02.mp4",
            "scene": "parking_lot",
            "duration": 110,
            "events": [
                {"type": "person", "start": 10, "end": 17, "x0": 40, "x1": 600, "y": 300,
                 "color": BLUE, "query": "a person in a blue shirt walks left to right in the parking lot", "split": "dev"},
                {"type": "car", "start": 32, "end": 40, "x0": 600, "x1": 40, "y": 260,
                 "color": BLACK, "query": "a black car drives across the parking lot", "split": "dev"},
                {"type": "person", "start": 55, "end": 63, "x0": 600, "x1": 120, "y": 330,
                 "color": GREEN, "bag": "red", "query": "a person carrying a bag walks between the cars", "split": "test"},
                {"type": "person", "start": 75, "end": 82, "x0": 100, "x1": 100, "y": 290,
                 "color": RED, "query": "a person in a red shirt stands near the gate", "split": "test"},
                {"type": "pair", "start": 92, "end": 100, "xa0": 50, "xa1": 300, "xb0": 590, "xb1": 340, "y": 320,
                 "color_a": YELLOW, "color_b": GREEN, "query": "two people walk across the parking lot", "split": "test"},
            ],
        },
        {
            "name": "street_02.mp4",
            "scene": "street",
            "duration": 140,
            "events": [
                {"type": "person", "start": 10, "end": 18, "x0": 600, "x1": 40, "y": 345,
                 "color": YELLOW, "query": "a person in a yellow shirt walks along the street", "split": "dev"},
                {"type": "car", "start": 35, "end": 43, "x0": 40, "x1": 600, "y": 260,
                 "color": WHITE, "query": "a white car drives down the street", "split": "dev"},
                {"type": "person", "start": 58, "end": 67, "x0": 40, "x1": 600, "y": 330,
                 "color": BLUE, "bag": "black", "query": "a person carrying a bag walks left to right", "split": "test"},
                {"type": "bicycle", "start": 85, "end": 93, "x0": 580, "x1": 60, "y": 300,
                 "color": GREEN, "query": "a person in a green shirt rides a bicycle", "split": "test"},
                {"type": "truck", "start": 112, "end": 120, "x0": 600, "x1": 40, "y": 270,
                 "color": BLACK, "query": "a black truck drives right to left", "split": "test"},
            ],
        },
        {
            "name": "corridor_01.mp4",
            "scene": "corridor",
            "duration": 95,
            "events": [
                {"type": "person", "start": 8, "end": 15, "x0": 500, "x1": 130, "y": 290,
                 "color": RED, "query": "a person in a red shirt walks down the corridor", "split": "dev"},
                {"type": "person", "start": 25, "end": 32, "x0": 130, "x1": 500, "y": 320,
                 "color": BLUE, "bag": "white", "query": "a person carrying a bag walks along the corridor", "split": "dev"},
                {"type": "person", "start": 42, "end": 49, "x0": 320, "x1": 320, "y": 300,
                 "color": GREEN, "query": "a person in a blue shirt stands in the corridor", "split": "test"},
                {"type": "person", "start": 58, "end": 66, "x0": 500, "x1": 130, "y": 330,
                 "color": YELLOW, "query": "a person in a yellow shirt walks right to left", "split": "test"},
                {"type": "pair", "start": 75, "end": 82, "xa0": 140, "xa1": 300, "xb0": 490, "xb1": 330, "y": 280,
                 "color_a": RED, "color_b": BLUE, "query": "two people walk toward each other in the corridor", "split": "test"},
            ],
        },
        {
            "name": "gate_02.mp4",
            "scene": "gate",
            "duration": 160,
            "events": [
                {"type": "car", "start": 12, "end": 20, "x0": 600, "x1": 50, "y": 310,
                 "color": WHITE, "scale": 0.9, "query": "a white car drives through the gate", "split": "dev"},
                {"type": "person", "start": 38, "end": 46, "x0": 600, "x1": 320, "y": 300,
                 "color": BLUE, "query": "a person in a blue shirt walks to the gate", "split": "dev"},
                {"type": "person", "start": 62, "end": 71, "x0": 300, "x1": 300, "y": 290,
                 "color": RED, "bag": "black", "query": "a person carrying a bag stands near the gate", "split": "test"},
                {"type": "person", "start": 90, "end": 98, "x0": 40, "x1": 600, "y": 335,
                 "color": YELLOW, "query": "a person in a yellow shirt walks past the gate", "split": "test"},
                {"type": "pair", "start": 120, "end": 128, "xa0": 40, "xa1": 280, "xb0": 600, "xb1": 360, "y": 315,
                 "color_a": GREEN, "color_b": RED, "query": "two people walk past the gate", "split": "test"},
            ],
        },
        {
            "name": "warehouse_02.mp4",
            "scene": "warehouse",
            "duration": 130,
            "events": [
                {"type": "person", "start": 10, "end": 18, "x0": 40, "x1": 600, "y": 300,
                 "color": GREEN, "query": "a person in a green shirt walks across the floor", "split": "dev"},
                {"type": "truck", "start": 35, "end": 43, "x0": 600, "x1": 40, "y": 260,
                 "color": BLACK, "query": "a black truck drives through the warehouse", "split": "dev"},
                {"type": "person", "start": 58, "end": 66, "x0": 600, "x1": 80, "y": 320,
                 "color": YELLOW, "bag": "black", "query": "a person carrying a bag walks past the shelves", "split": "test"},
                {"type": "person", "start": 82, "end": 90, "x0": 450, "x1": 450, "y": 290,
                 "color": RED, "query": "a person in a red shirt stands near the shelves", "split": "test"},
                {"type": "pair", "start": 105, "end": 113, "xa0": 60, "xa1": 260, "xb0": 590, "xb1": 390, "y": 310,
                 "color_a": BLUE, "color_b": YELLOW, "query": "two people walk toward each other", "split": "test"},
            ],
        },
    ]


def render_video(spec: dict, raw_dir: Path) -> list[dict]:
    """Render one video and return its annotation entries."""
    background = make_background(spec["scene"])
    path = raw_dir / spec["name"]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open writer for {path}")
    frames = int(round(spec["duration"] * FPS))
    rng = np.random.default_rng(abs(hash(spec["name"])) % (2**32))
    for i in range(frames):
        t = i / FPS
        frame = background.copy()
        for event in spec["events"]:
            render_event(frame, event, t)
        noise = rng.integers(-4, 5, size=frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()

    entries = []
    for event in spec["events"]:
        entries.append(
            {
                "video": spec["name"],
                "query": event["query"],
                "start": float(event["start"]),
                "end": float(event["end"]),
                "split": event["split"],
            }
        )
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument(
        "--out", default=str(ROOT / "data" / "annotations" / "queries.json")
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    all_entries: list[dict] = []
    for spec in build_videos():
        entries = render_video(spec, raw_dir)
        all_entries.extend(entries)
        print(f"wrote {spec['name']}: {spec['duration']}s, {len(entries)} queries")
    save_annotations(all_entries, args.out)
    print(f"wrote {len(all_entries)} annotations to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
