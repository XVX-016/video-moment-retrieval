"""SigLIP image and text embeddings."""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import SiglipModel, SiglipProcessor


def device_and_dtype() -> tuple[torch.device, torch.dtype]:
    """Return fp16 on CUDA, or fp32 on CPU when CUDA is not available."""
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    return torch.device("cpu"), torch.float32


@lru_cache(maxsize=4)
def load_model(model_name: str) -> tuple[SiglipModel, SiglipProcessor]:
    """Load and cache the SigLIP model and processor for ``model_name``."""
    device, dtype = device_and_dtype()
    model = SiglipModel.from_pretrained(model_name, dtype=dtype)
    model = model.to(device)
    model.eval()
    processor = SiglipProcessor.from_pretrained(model_name)
    return model, processor


def format_query(query: str, template: str | None) -> str:
    """Insert ``query`` into an optional prompt template (E4 experiment).

    With ``template`` None the bare query is returned. If the template contains
    ``{query}`` it is filled in, otherwise the query is appended.
    """
    text = query.strip()
    if not template:
        return text
    if "{query}" in template:
        return template.format(query=text)
    return f"{template} {text}".strip()


def l2_normalise(values: np.ndarray) -> np.ndarray:
    """Return L2-normalised rows as float32 (zero rows stay zero)."""
    array = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return array / norms


def _extract_features(output: object) -> torch.Tensor:
    """Return the embedding tensor from a model output.

    Transformers 5 returns an output object with ``pooler_output``; older
    versions return a tensor directly.
    """
    if isinstance(output, torch.Tensor):
        return output
    pooler = getattr(output, "pooler_output", None)
    if pooler is not None:
        return pooler
    raise TypeError(f"Unsupported model output: {type(output)!r}")


def embed_images(
    images: Sequence[np.ndarray], model_name: str, batch_size: int
) -> np.ndarray:
    """Return L2-normalised image embeddings (fp16 on GPU, CPU fallback).

    ``images`` are RGB numpy arrays. Embeddings are float32 with shape
    ``(len(images), dim)``.
    """
    model, processor = load_model(model_name)
    device, dtype = device_and_dtype()
    dim = int(model.config.text_config.hidden_size)
    if not images:
        return np.zeros((0, dim), dtype=np.float32)
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    batches: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        chunk = [Image.fromarray(image) for image in images[start : start + batch_size]]
        inputs = processor(images=chunk, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
        with torch.inference_mode():
            features = _extract_features(
                model.get_image_features(pixel_values=pixel_values)
            )
        batches.append(features.float().cpu().numpy())
    return l2_normalise(np.concatenate(batches, axis=0))


def embed_text(query: str, model_name: str, template: str | None = None) -> np.ndarray:
    """Return an L2-normalised text embedding using padding='max_length'."""
    model, processor = load_model(model_name)
    device, dtype = device_and_dtype()
    text = format_query(query, template)
    inputs = processor(
        text=[text], padding="max_length", truncation=True, return_tensors="pt"
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        features = _extract_features(model.get_text_features(**inputs))
    array = features.float().cpu().numpy()
    return l2_normalise(array)[0]
