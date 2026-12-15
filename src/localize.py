"""Turn a score curve into ranked time segments."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def smooth(scores: Sequence[float], window: int) -> np.ndarray:
    """Smooth the score curve with a moving average of ``window`` samples."""
    raise NotImplementedError


def locate(
    scores: Sequence[float],
    fps: float,
    threshold_ratio: float,
    top_k: int,
    nms_iou: float,
    min_len: float,
    max_len: float,
) -> list[tuple[float, float, float]]:
    """Return top-k (start, end, score) segments for a score curve."""
    raise NotImplementedError
