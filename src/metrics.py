"""Retrieval metrics: temporal IoU, Recall@1 and mIoU."""
from __future__ import annotations

from typing import Sequence


def temporal_iou(pred: tuple[float, float], truth: tuple[float, float]) -> float:
    """Return the temporal intersection-over-union of two [start, end] segments."""
    raise NotImplementedError


def recall_at_iou(
    predictions: Sequence[tuple[float, float]],
    truths: Sequence[tuple[float, float]],
    iou_threshold: float,
) -> float:
    """Return the fraction of queries whose top-1 prediction reaches ``iou_threshold``."""
    raise NotImplementedError


def mean_iou(
    predictions: Sequence[tuple[float, float]],
    truths: Sequence[tuple[float, float]],
) -> float:
    """Return the mean top-1 temporal IoU over all queries."""
    raise NotImplementedError
