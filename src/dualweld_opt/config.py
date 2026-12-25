"""Configuration loader for DualWeld-Opt workcell YAML definitions."""

from __future__ import annotations

from pathlib import Path

import yaml

from dualweld_opt.models import CellConfig

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "cell_default.yaml"


def load_cell_config(path: Path | None = None) -> CellConfig:
    """Load and validate a dual-arm cell configuration YAML file.

    Args:
        path: Optional path to a YAML configuration file. Defaults to
            ``configs/cell_default.yaml`` in the repository root.

    Returns:
        Validated ``CellConfig`` instance.
    """
    config_path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Cell config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Cell config must be a YAML mapping, got {type(raw).__name__}")

    return CellConfig.model_validate(raw)
