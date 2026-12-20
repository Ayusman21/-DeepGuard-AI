"""YAML configuration loading, merging, and CLI override utilities."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def apply_cli_overrides(
    config: dict[str, Any],
    overrides: Iterable[str] | None,
) -> dict[str, Any]:
    """Apply dotted ``key=value`` overrides to a configuration dictionary."""
    updated = deepcopy(config)
    if not overrides:
        return updated

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected format: section.key=value")
        dotted_key, raw_value = item.split("=", 1)
        keys = [part.strip() for part in dotted_key.split(".") if part.strip()]
        if not keys:
            raise ValueError(f"Invalid empty key in override '{item}'")

        parsed_value = yaml.safe_load(raw_value)
        cursor: dict[str, Any] = updated
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = parsed_value

    return updated


def load_config(
    config_path: str | Path = "configs/default.yaml",
    override_path: str | Path | None = None,
    cli_overrides: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Load base YAML config and optionally merge an override YAML and CLI overrides."""
    base_path = Path(config_path)
    if not base_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {base_path}")

    with base_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Configuration root must be a mapping: {base_path}")

    if override_path is not None:
        ovr_path = Path(override_path)
        if not ovr_path.exists():
            raise FileNotFoundError(f"Override configuration file not found: {ovr_path}")
        with ovr_path.open("r", encoding="utf-8") as handle:
            override_data = yaml.safe_load(handle) or {}
        if not isinstance(override_data, dict):
            raise ValueError(f"Override configuration root must be a mapping: {ovr_path}")
        config = deep_merge(config, override_data)

    return apply_cli_overrides(config, cli_overrides)


def save_config(config: dict[str, Any], output_path: str | Path) -> Path:
    """Persist a resolved configuration dictionary to YAML."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return target


def ensure_project_dirs(config: dict[str, Any]) -> None:
    """Create configured output directories if they do not exist."""
    paths_cfg = config.get("paths", {})
    dir_keys = ("raw_dir", "processed_dir", "checkpoint_dir", "results_dir", "logs_dir")
    for key in dir_keys:
        value = paths_cfg.get(key)
        if value:
            Path(value).mkdir(parents=True, exist_ok=True)
