"""SigLIP image and text embeddings and image variants (tiles, crops)."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import SiglipModel, SiglipProcessor

# COCO class ids for person, vehicles and bags.
_CROP_CLASSES = (0, 2, 3, 5, 7, 24, 26, 28)
# Minimum crop side length in pixels; smaller boxes are ignored.
_MIN_CROP_SIDE = 8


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


_CLAUSE_PATTERN = re.compile(
    r"[.;!?]+" + r"|\b(?:and|then|but|while|after|before|when)\b", re.IGNORECASE
)


def split_clauses(query: str) -> list[str]:
    """Split a query into clauses by punctuation and conjunction keywords.

    Documented keyword rule: split on sentence punctuation (``. ; ! ?``) and on
    the whole words ``and``, ``then``, ``but``, ``while``, ``after``, ``before``
    and ``when`` (case-insensitive). Pieces shorter than two characters after
    stripping punctuation are dropped. If no piece remains, the stripped query
    is returned as a single clause.
    """
    clauses: list[str] = []
    for piece in _CLAUSE_PATTERN.split(query):
        cleaned = piece.strip(" ,;:.-")
        if len(cleaned) >= 2:
            clauses.append(cleaned)
    if clauses:
        return clauses
    stripped = query.strip()
    return [stripped] if stripped else []


def first_clause(query: str) -> str:
    """Return the first clause under the documented keyword split rule."""
    clauses = split_clauses(query)
    return clauses[0] if clauses else query.strip()


def model_for_config(config: dict[str, Any]) -> tuple[str, int]:
    """Return (model name, batch size) for the E6 larger-model flag."""
    if config.get("use_larger_model", False):
        return str(config["large_model"]), int(config["large_model_batch_size"])
    return str(config["model"]), int(config["batch_size"])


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


def tile_image(frame: np.ndarray) -> list[np.ndarray]:
    """Split an RGB frame into four 2x2 quadrant tiles (E2 experiment)."""
    height, width = frame.shape[:2]
    mid_h, mid_w = height // 2, width // 2
    return [
        frame[:mid_h, :mid_w],
        frame[:mid_h, mid_w:],
        frame[mid_h:, :mid_w],
        frame[mid_h:, mid_w:],
    ]


def background_subtract(embeddings: np.ndarray) -> np.ndarray:
    """Subtract the element-wise median embedding and re-normalise (E5 experiment)."""
    array = np.asarray(embeddings, dtype=np.float32)
    if array.size == 0:
        return array.copy()
    median = np.median(array, axis=0, keepdims=True)
    return l2_normalise(array - median)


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


@lru_cache(maxsize=2)
def load_detector(model_name: str) -> object:
    """Load and cache a YOLO detector for E3 crops.

    If ``model_name`` is a bare file name and a copy exists in
    ``data/cache/weights``, that copy is used to avoid a new download.
    """
    from ultralytics import YOLO

    path = Path(model_name)
    if not path.exists():
        cached = Path(__file__).resolve().parent.parent / "data" / "cache" / "weights" / model_name
        if cached.exists():
            path = cached
    return YOLO(str(path))


def detect_crops(
    frames: Sequence[np.ndarray],
    model_name: str,
    conf: float,
    imgsz: int,
    max_crops_per_frame: int,
) -> list[list[np.ndarray]]:
    """Return person/vehicle/bag crops (RGB) for each frame (E3 experiment)."""
    if not frames:
        return []
    model = load_detector(model_name)
    images = [Image.fromarray(frame) for frame in frames]
    results = model.predict(
        source=images,
        conf=conf,
        imgsz=imgsz,
        classes=list(_CROP_CLASSES),
        verbose=False,
    )
    crops_per_frame: list[list[np.ndarray]] = []
    for frame, result in zip(frames, results):
        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().numpy() if boxes is not None else np.zeros((0, 4))
        confidences = boxes.conf.cpu().numpy() if boxes is not None else np.zeros((0,))
        order = np.argsort(-confidences)
        crops: list[np.ndarray] = []
        height, width = frame.shape[:2]
        for index in order:
            if len(crops) >= max_crops_per_frame:
                break
            x1, y1, x2, y2 = (int(round(v)) for v in xyxy[index])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 - x1 < _MIN_CROP_SIDE or y2 - y1 < _MIN_CROP_SIDE:
                continue
            crops.append(frame[y1:y2, x1:x2])
        crops_per_frame.append(crops)
    return crops_per_frame
