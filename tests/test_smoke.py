"""Smoke tests for the Phase 0 scaffold."""
from __future__ import annotations

import importlib
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
MODULES = [
    "src.video_io",
    "src.motion",
    "src.embed",
    "src.localize",
    "src.metrics",
    "src.pipeline",
]


def test_modules_import() -> None:
    for name in MODULES:
        importlib.import_module(name)


def test_default_config_loads() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    assert cfg == {
        "fps": 1,
        "model": "google/siglip-base-patch16-224",
        "smooth_window": 5,
        "threshold_ratio": 0.5,
        "top_k": 3,
        "nms_iou": 0.5,
        "motion_threshold": 0.5,
        "min_len": 2.0,
        "max_len": 30.0,
        "batch_size": 16,
        "cache_dir": "data/cache",
        "use_motion_gating": False,
        "prompt_template": None,
        "use_tiling": False,
        "use_detector_crops": False,
        "detector_model": "yolov8n.pt",
        "detector_conf": 0.25,
        "detector_imgsz": 320,
        "max_crops_per_frame": 5,
        "use_background_subtraction": False,
        "use_larger_model": False,
        "large_model": "google/siglip-so400m-patch14-384",
        "large_model_batch_size": 8,
        "query_shortening": None,
    }


def test_gpu_check_reports_value() -> None:
    available = torch.cuda.is_available()
    print(f"torch {torch.__version__} cuda={available}")
    assert isinstance(available, bool)
