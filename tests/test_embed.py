"""Tests for embedding helpers (no model download)."""
from __future__ import annotations

import numpy as np

from src.embed import format_query, l2_normalise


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
