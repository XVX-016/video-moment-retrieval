"""SigLIP image and text embeddings."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def embed_images(images: Sequence[np.ndarray], model_name: str) -> np.ndarray:
    """Return L2-normalised image embeddings (fp16 on GPU, CPU fallback)."""
    raise NotImplementedError


def embed_text(query: str, model_name: str, template: str | None = None) -> np.ndarray:
    """Return an L2-normalised text embedding using padding='max_length'."""
    raise NotImplementedError
