"""Indexing and search pipeline."""
from __future__ import annotations

from typing import Any

import numpy as np


def index(video_path: str, config: dict[str, Any]) -> dict[str, Any]:
    """Sample, gate and embed a video; cache embeddings and timestamps to disk."""
    raise NotImplementedError


def score_curve(video_path: str, query: str, config: dict[str, Any]) -> np.ndarray:
    """Return a per-timestamp similarity array for ``query`` on ``video_path``."""
    raise NotImplementedError


def search(video_path: str, query: str, config: dict[str, Any]) -> list[tuple[float, float, float]]:
    """Return ranked (start, end, score) segments for ``query`` on ``video_path``."""
    raise NotImplementedError
