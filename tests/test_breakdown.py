"""Tests for the descriptive breakdown and baseline helpers."""
from __future__ import annotations

from src.baselines import category_from_video, median_gt_length
from src.breakdown import (
    ACTION_KEYWORDS,
    breakdown_meta,
    breakdown_rows,
    classify_query_type,
)


def test_category_from_video_prefix() -> None:
    assert category_from_video("Arrest048_x264.mp4") == "Arrest"
    assert category_from_video("RoadAccidents126_x264.mp4") == "RoadAccidents"
    assert category_from_video("Shoplifting036_x264.mp4") == "Shoplifting"
    assert category_from_video("123.mp4") == "unknown"


def test_classify_query_type_keyword_rule() -> None:
    assert "walked" in ACTION_KEYWORDS
    assert classify_query_type("A man walked to the door") == "action"
    assert classify_query_type("A man wearing a blue shirt") == "appearance"
    assert classify_query_type("A red motorcycle is parked by the road") == "appearance"
    # Whole-word matching: "handbag" must not match "hand".
    assert classify_query_type("A woman carrying a handbag") == "action"
    assert classify_query_type("A brown handbag on the shelf") == "appearance"


def test_median_gt_length() -> None:
    records = [
        {"ground_truth": [0.0, 2.0]},
        {"ground_truth": [10.0, 16.0]},
        {"ground_truth": [20.0, 23.0]},
    ]
    assert median_gt_length(records) == 3.0


def test_breakdown_rows_counts_and_note() -> None:
    items = [
        {
            "video": "Arrest001_x264.mp4",
            "query": "A man walked to the door",
            "peak_in_gt": True,
            "iou": 0.6,
        },
        {
            "video": "Arrest002_x264.mp4",
            "query": "A man in a blue shirt",
            "peak_in_gt": False,
            "iou": 0.0,
        },
        {
            "video": "Robbery001_x264.mp4",
            "query": "A man walked away",
            "peak_in_gt": False,
            "iou": 0.6,
        },
    ]
    rows = breakdown_rows(items)
    by_key = {(row["group_type"], row["group"]): row for row in rows}
    assert by_key[("all", "all")]["n_queries"] == 3
    assert by_key[("all", "all")]["peak_in_gt_fraction"] == 1 / 3
    assert by_key[("all", "all")]["R@1@0.5"] == 2 / 3
    assert by_key[("query_type", "action")]["n_queries"] == 2
    assert by_key[("query_type", "action")]["peak_in_gt_fraction"] == 0.5
    assert by_key[("query_type", "action")]["R@1@0.5"] == 1.0
    assert by_key[("query_type", "appearance")]["n_queries"] == 1
    assert by_key[("query_type", "appearance")]["peak_in_gt_fraction"] == 0.0
    assert by_key[("category", "Arrest")]["n_queries"] == 2
    assert by_key[("category", "Robbery")]["n_queries"] == 1
    assert all(row["note"] == "descriptive only" for row in rows)


def test_breakdown_meta_documents_rule() -> None:
    meta = breakdown_meta(94)
    assert meta["note"] == "descriptive only"
    assert meta["n_queries"] == 94
    assert "action" in meta["query_type_rule"]
    assert "walked" in meta["action_keywords"]
