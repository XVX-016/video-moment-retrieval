"""Tests for caching, score holding and the indexing pipeline."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import src.pipeline as pipeline
from src.pipeline import cache_key, hold_scores, index, score_curve


def base_config(cache_dir: Path, **overrides: object) -> dict[str, object]:
    config: dict[str, object] = {
        "fps": 1,
        "model": "fake-model",
        "smooth_window": 5,
        "threshold_ratio": 0.5,
        "top_k": 3,
        "nms_iou": 0.5,
        "motion_threshold": 0.5,
        "use_motion_gating": False,
        "prompt_template": None,
        "batch_size": 2,
        "cache_dir": str(cache_dir),
    }
    config.update(overrides)
    return config


def make_video(path: Path, n_frames: int = 10, fps: float = 5.0) -> None:
    """Write a 2-second video; all frames are identical (static)."""
    size = (64, 48)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for _ in range(n_frames):
        writer.write(np.full((size[1], size[0], 3), 120, dtype=np.uint8))
    writer.release()


def test_cache_key_depends_on_hash_and_config() -> None:
    config = base_config(Path("cache"))
    key = cache_key("abc", config)
    assert key == cache_key("abc", config)
    assert key != cache_key("def", config)
    assert key != cache_key("abc", {**config, "fps": 2})
    assert key != cache_key("abc", {**config, "use_motion_gating": True})
    # Settings that do not change the image embeddings keep the same key.
    assert key == cache_key("abc", {**config, "prompt_template": "x {query}"})


def test_hold_scores_repeats_over_dropped_frames() -> None:
    kept = np.array([0, 2], dtype=np.int64)
    scores = np.array([0.1, 0.5], dtype=np.float32)
    out = hold_scores(kept, scores, 5)
    assert np.allclose(out, [0.1, 0.1, 0.5, 0.5, 0.5])


def test_hold_scores_empty() -> None:
    out = hold_scores(np.array([], dtype=np.int64), np.array([]), 0)
    assert out.shape == (0,)


def test_hold_scores_rejects_bad_input() -> None:
    try:
        hold_scores(np.array([1]), np.array([0.2]), 3)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_second_query_uses_cache_without_decoding_or_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "v.mp4"
    make_video(video)
    config = base_config(tmp_path / "cache")
    dim = 4
    calls = {"images": 0, "text": 0}

    def fake_embed_images(images, model_name, batch_size):
        calls["images"] += 1
        assert model_name == "fake-model" and batch_size == 2
        out = np.zeros((len(images), dim), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    def fake_embed_text(query, model_name, template=None):
        calls["text"] += 1
        vector = np.zeros((dim,), dtype=np.float32)
        vector[0] = 1.0
        return vector

    monkeypatch.setattr(pipeline, "embed_images", fake_embed_images)
    monkeypatch.setattr(pipeline, "embed_text", fake_embed_text)

    first = index(str(video), config)
    assert not first["cache_hit"]
    assert len(first["timestamps"]) == 2
    assert first["embeddings"].shape == (2, dim)
    assert calls["images"] == 1

    def fail(*args, **kwargs):
        raise AssertionError("cache hit must not decode or embed frames")

    monkeypatch.setattr(pipeline, "sample_frames", fail)
    monkeypatch.setattr(pipeline, "embed_images", fail)

    second = index(str(video), config)
    assert second["cache_hit"]
    curve = score_curve(str(video), "a person", config)
    assert curve.shape == (2,)
    assert np.allclose(curve, 1.0)
    assert calls["text"] == 1


def test_motion_gating_holds_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "static.mp4"
    make_video(video)
    config = base_config(tmp_path / "cache", use_motion_gating=True)

    def fake_embed_images(images, model_name, batch_size):
        out = np.zeros((len(images), 3), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    def fake_embed_text(query, model_name, template=None):
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(pipeline, "embed_images", fake_embed_images)
    monkeypatch.setattr(pipeline, "embed_text", fake_embed_text)

    indexed = index(str(video), config)
    assert len(indexed["timestamps"]) == 2
    assert list(indexed["kept_indices"]) == [0]
    assert indexed["dropped_pct"] == 50.0
    curve = score_curve(str(video), "a person", config)
    assert curve.shape == (2,)
    assert np.allclose(curve, 1.0)
