"""Video decoding, frame sampling and clip trimming."""
from __future__ import annotations

from typing import Iterator

import numpy as np


def sample_frames(video_path: str, fps: float) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp_seconds, rgb_frame) pairs sampled at ``fps``."""
    raise NotImplementedError


def trim_clip(video_path: str, start: float, end: float, out_path: str) -> None:
    """Write the [start, end] segment of ``video_path`` to ``out_path`` with ffmpeg."""
    raise NotImplementedError
