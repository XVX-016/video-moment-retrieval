"""Retrieval metrics: temporal IoU, Recall@1 and mIoU."""
from __future__ import annotations

from typing import Sequence

Segment = tuple[float, float]


def temporal_iou(pred: Segment, truth: Segment) -> float:
    """Return the temporal intersection-over-union of two [start, end] segments.

    Segments that do not overlap or only touch at one edge score 0.0.
    """
    pred_start, pred_end = pred
    truth_start, truth_end = truth
    if pred_end <= pred_start or truth_end <= truth_start:
        raise ValueError("segment end must be greater than start")
    intersection = max(0.0, min(pred_end, truth_end) - max(pred_start, truth_start))
    union = (pred_end - pred_start) + (truth_end - truth_start) - intersection
    return intersection / union if union > 0 else 0.0


def _iou_scores(
    predictions: Sequence[Segment | None], truths: Sequence[Segment]
) -> list[float]:
    """Return the IoU for each query (0.0 when the prediction is missing)."""
    if len(predictions) != len(truths):
        raise ValueError("predictions and truths must have equal length")
    scores: list[float] = []
    for pred, truth in zip(predictions, truths):
        scores.append(0.0 if pred is None else temporal_iou(pred, truth))
    return scores


def recall_at_iou(
    predictions: Sequence[Segment | None],
    truths: Sequence[Segment],
    iou_threshold: float,
) -> float:
    """Return the fraction of queries whose top-1 prediction reaches ``iou_threshold``."""
    scores = _iou_scores(predictions, truths)
    if not scores:
        return 0.0
    hits = sum(1 for score in scores if score >= iou_threshold - 1e-9)
    return hits / len(scores)


def mean_iou(
    predictions: Sequence[Segment | None],
    truths: Sequence[Segment],
) -> float:
    """Return the mean top-1 temporal IoU over all queries (missing = 0.0)."""
    scores = _iou_scores(predictions, truths)
    if not scores:
        return 0.0
    return sum(scores) / len(scores)
