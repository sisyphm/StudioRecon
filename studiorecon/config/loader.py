"""YAML config loading for StudioRecon."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from studiorecon.config.schema import StudioReconConfig, config_from_dict


def load_config(path: str | Path) -> StudioReconConfig:
    config_path = Path(path).expanduser()
    with config_path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f) or {}
    return config_from_dict(data)
