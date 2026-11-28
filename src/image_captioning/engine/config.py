"""Đọc cấu hình YAML và merge có kiểm soát."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from typing import Any
import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy config: {path}")
    obj = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Config YAML phải là object/dictionary: {path}")
    return obj


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(model_name: str, config_path: str | Path | None = None) -> dict[str, Any]:
    root = project_root()
    base = _read_yaml(root / "configs" / "base.yaml")
    config = Path(config_path) if config_path is not None else Path("configs") / f"{model_name}.yaml"
    if not config.is_absolute():
        config = root / config
    merged = deep_merge(base, _read_yaml(config))
    declared = merged.get("model", {}).get("name")
    if declared != model_name:
        raise ValueError(f"Config {config} khai báo model={declared!r}, không phải {model_name!r}.")
    return merged


def repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root() / path
