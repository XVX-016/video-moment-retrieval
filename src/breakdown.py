"""Descriptive breakdowns by query type and UCA category.

These groups are descriptive only: small cells, no confidence intervals and no
hypothesis tests.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from src.baselines import category_from_video

# Documented keyword rule: a query is "action" when it contains at least one of
# these whole-word action verbs (case-insensitive); otherwise it is "appearance".
ACTION_KEYWORDS = (
    "approach",
    "approached",
    "argue",
    "argued",
    "arguing",
    "burn",
    "burned",
    "burning",
    "carry",
    "carried",
    "carrying",
    "chase",
    "chased",
    "chasing",
    "click",
    "clicks",
    "climb",
    "climbed",
    "close",
    "closed",
    "closing",
    "collide",
    "collided",
    "communicate",
    "communicating",
    "crash",
    "crashed",
    "cross",
    "crossed",
    "crossing",
    "disperse",
    "dispersed",
    "drag",
    "dragged",
    "dragging",
    "drive",
    "drove",
    "driving",
    "drop",
    "dropped",
    "enter",
    "entered",
    "escape",
    "escaped",
    "explain",
    "explained",
    "fall",
    "fell",
    "fight",
    "fighting",
    "float",
    "floating",
    "get",
    "got",
    "grab",
    "grabbed",
    "hand",
    "handed",
    "help",
    "helped",
    "hide",
    "hid",
    "hit",
    "hold",
    "held",
    "holding",
    "jump",
    "jumped",
    "kick",
    "kicked",
    "knock",
    "knocked",
    "lean",
    "leaned",
    "leave",
    "left",
    "lie",
    "lay",
    "lying",
    "light",
    "lit",
    "look",
    "looked",
    "looking",
    "move",
    "moved",
    "moving",
    "open",
    "opened",
    "pass",
    "passed",
    "passing",
    "pick",
    "picked",
    "place",
    "placed",
    "point",
    "pointed",
    "pour",
    "poured",
    "pouring",
    "press",
    "pressed",
    "pry",
    "pull",
    "pulled",
    "push",
    "pushed",
    "put",
    "queue",
    "queued",
    "read",
    "return",
    "returned",
    "rush",
    "rushed",
    "run",
    "ran",
    "running",
    "search",
    "searched",
    "shake",
    "shatter",
    "shattered",
    "sit",
    "sat",
    "sitting",
    "slip",
    "slipped",
    "stamp",
    "stamped",
    "start",
    "started",
    "step",
    "stepped",
    "stop",
    "stopped",
    "take",
    "took",
    "talk",
    "talked",
    "throw",
    "threw",
    "turn",
    "turned",
    "turning",
    "walk",
    "walked",
    "walking",
    "wander",
    "wandering",
    "watch",
    "watched",
    "went",
)
_ACTION_SET = frozenset(ACTION_KEYWORDS)
_WORD_PATTERN = re.compile(r"[a-z]+")
NOTE = "descriptive only"


def classify_query_type(query: str) -> str:
    """Return "action" or "appearance" by the documented keyword rule.

    A query is "action" if it contains any word in ``ACTION_KEYWORDS`` (whole
    word, case-insensitive); otherwise it is "appearance".
    """
    words = set(_WORD_PATTERN.findall(query.lower()))
    return "action" if words & _ACTION_SET else "appearance"


def breakdown_rows(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group per-query items by query type and category (descriptive only).

    Each item needs ``video``, ``query``, ``peak_in_gt`` (bool) and ``iou``.
    """
    rows_input = list(items)
    groups: list[tuple[str, str, list[dict[str, Any]]]] = []
    groups.append(("all", "all", rows_input))
    for query_type in ("appearance", "action"):
        subset = [
            item for item in rows_input if classify_query_type(str(item["query"])) == query_type
        ]
        if subset:
            groups.append(("query_type", query_type, subset))
    categories = sorted({category_from_video(str(item["video"])) for item in rows_input})
    for category in categories:
        subset = [
            item
            for item in rows_input
            if category_from_video(str(item["video"])) == category
        ]
        groups.append(("category", category, subset))

    rows: list[dict[str, Any]] = []
    for group_type, group, subset in groups:
        n = len(subset)
        if n == 0:
            continue
        videos = {str(item["video"]) for item in subset}
        peak = sum(1 for item in subset if item["peak_in_gt"]) / n
        recall = sum(1 for item in subset if float(item["iou"]) >= 0.5 - 1e-9) / n
        rows.append(
            {
                "group_type": group_type,
                "group": group,
                "n_queries": n,
                "n_videos": len(videos),
                "peak_in_gt_fraction": peak,
                "R@1@0.5": recall,
                "note": NOTE,
            }
        )
    return rows


def breakdown_meta(n_queries: int) -> dict[str, Any]:
    """Return the documentation metadata for the breakdown outputs."""
    return {
        "note": NOTE,
        "n_queries": n_queries,
        "query_type_rule": (
            "action if the query contains any whole-word action keyword "
            "(case-insensitive); otherwise appearance"
        ),
        "action_keywords": sorted(ACTION_KEYWORDS),
        "category_rule": (
            "leading letters of the video file name before the trailing digits "
            "(for example RoadAccidents126_x264.mp4 -> RoadAccidents)"
        ),
    }
