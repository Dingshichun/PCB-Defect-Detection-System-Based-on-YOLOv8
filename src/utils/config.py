"""Configuration loader with validation and defaults merging."""

import yaml
from pathlib import Path
from typing import Any

DEFAULTS = {
    "epochs": 100,
    "imgsz": 640,
    "batch": 32,
    "device": 0,
    "workers": 8,
    "patience": 20,
    "save_period": 10,
    "cos_lr": True,
    "close_mosaic": 10,
    "amp": True,
    "rect": False,
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "project": "runs/train",
}

REQUIRED_KEYS = ["data_yaml"]


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML training config, merging with defaults.

    Args:
        config_path: Path to YAML config file.

    Returns:
        Merged config dict. Required keys are validated; missing optional
        keys fall back to DEFAULTS.
    """
    with open(config_path) as f:
        user_config = yaml.safe_load(f)

    if user_config is None:
        raise ValueError(f"Config file {config_path} is empty.")

    missing = [k for k in REQUIRED_KEYS if k not in user_config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    merged = dict(DEFAULTS)
    merged.update(user_config)
    return merged
