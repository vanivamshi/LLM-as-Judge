from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "phase0.yaml"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open() as f:
        config = yaml.safe_load(f)
    config["_config_path"] = str(config_path)
    config["evaluation"]["cache_dir"] = _resolve_path(config["evaluation"]["cache_dir"])
    config["evaluation"]["results_dir"] = _resolve_path(config["evaluation"]["results_dir"])
    return config


def _resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    root = Path(__file__).resolve().parents[1]
    return str(root / path)


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
