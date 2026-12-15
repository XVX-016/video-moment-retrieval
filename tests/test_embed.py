"""Tests for embedding helpers (no model download)."""
from __future__ import annotations

import numpy as np

from src.embed import background_subtract, format_query, l2_normalise, tile_image


def test_format_query_bare() -> None:
    assert format_query("  a person walks  ", None) == "a person walks"


def test_format_query_template_placeholder() -> None:
    assert (
        format_query("a person walks", "a CCTV frame of {query}")
        == "a CCTV frame of a person walks"
    )


def test_format_query_template_without_placeholder() -> None:
    assert format_query("a person walks", "CCTV:") == "CCTV: a person walks"


def test_l2_normalise_rows() -> None:
    values = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float64)
    out = l2_normalise(values)
    assert out.dtype == np.float32
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.allclose(out[1], [0.0, 0.0])
    assert np.allclose(np.linalg.norm(out[0]), 1.0)


def test_tile_image_splits_into_quadrants() -> None:
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    frame[:2, :3] = 1  # top-left
    frame[:2, 3:] = 2  # top-right
    frame[2:, :3] = 3  # bottom-left
    frame[2:, 3:] = 4  # bottom-right
    tiles = tile_image(frame)
    assert len(tiles) == 4
    assert [t.shape for t in tiles] == [(2, 3, 3)] * 4
    assert [int(t[0, 0, 0]) for t in tiles] == [1, 2, 3, 4]


def test_background_subtract_removes_constant_component() -> None:
    common = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    varying = np.array(
        [[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, -1.0, 0.0]], dtype=np.float32
    )
    centred = background_subtract(varying)
    # First dimension equals the constant median, so it becomes ~0.
    assert np.allclose(centred[:, 0], 0.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(centred, axis=1), 1.0)
    assert common.shape == centred[0].shape


def test_background_subtract_empty() -> None:
    out = background_subtract(np.zeros((0, 3), dtype=np.float32))
    assert out.shape == (0, 3)
