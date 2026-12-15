"""Frame-differencing motion gating."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def gate_frames(frames: Sequence[np.ndarray], threshold: float) -> tuple[list[int], float]:
    """Keep frames that differ from the last kept frame.

    Returns (kept_indices, percent_dropped).
    """
    raise NotImplementedError
