"""Tests for temporal IoU, Recall@1 and mIoU."""
from __future__ import annotations

import pytest

from src.metrics import mean_iou, recall_at_iou, temporal_iou


def test_iou_no_overlap() -> None:
    assert temporal_iou((0.0, 2.0), (5.0, 7.0)) == 0.0
    assert temporal_iou((5.0, 7.0), (0.0, 2.0)) == 0.0


def test_iou_touching_is_zero() -> None:
    assert temporal_iou((0.0, 2.0), (2.0, 4.0)) == 0.0


def test_iou_identical() -> None:
    assert temporal_iou((2.0, 6.0), (2.0, 6.0)) == 1.0


def test_iou_containment() -> None:
    # [2, 4] inside [0, 6]: intersection 2, union 6
    assert temporal_iou((2.0, 4.0), (0.0, 6.0)) == pytest.approx(2.0 / 6.0)
    # [0, 6] around [2, 4]: same score
    assert temporal_iou((0.0, 6.0), (2.0, 4.0)) == pytest.approx(2.0 / 6.0)


def test_iou_partial_overlap() -> None:
    # [0, 3] and [1, 4]: intersection 2, union 4
    assert temporal_iou((0.0, 3.0), (1.0, 4.0)) == pytest.approx(0.5)


def test_iou_invalid_segment() -> None:
    with pytest.raises(ValueError):
        temporal_iou((4.0, 2.0), (0.0, 5.0))


def test_recall_at_iou_counts_threshold_hits() -> None:
    predictions = [(0.0, 4.0), (0.0, 1.0), None]
    truths = [(0.0, 4.0), (0.0, 4.0), (0.0, 4.0)]
    # IoUs are 1.0, 0.25 and 0.0.
    assert recall_at_iou(predictions, truths, 0.3) == pytest.approx(1 / 3)
    assert recall_at_iou(predictions, truths, 0.5) == pytest.approx(1 / 3)
    assert recall_at_iou(predictions, truths, 0.7) == pytest.approx(1 / 3)
    assert recall_at_iou([(0.0, 4.0)], [(0.0, 4.0)], 0.7) == 1.0


def test_recall_at_iou_threshold_boundary_is_inclusive() -> None:
    # IoU is exactly 0.5.
    assert recall_at_iou([(0.0, 3.0)], [(1.0, 4.0)], 0.5) == 1.0


def test_recall_at_iou_empty_and_mismatch() -> None:
    assert recall_at_iou([], [], 0.3) == 0.0
    with pytest.raises(ValueError):
        recall_at_iou([(0.0, 1.0)], [], 0.3)


def test_mean_iou_averages_and_treats_missing_as_zero() -> None:
    predictions = [(0.0, 4.0), (0.0, 1.0), None]
    truths = [(0.0, 4.0), (0.0, 4.0), (0.0, 4.0)]
    # IoUs: 1.0, 0.25, 0.0 -> mean 0.41666...
    assert mean_iou(predictions, truths) == pytest.approx((1.0 + 0.25 + 0.0) / 3)
    assert mean_iou([], []) == 0.0
