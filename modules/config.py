"""Configuration loader and runtime environment helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and environment variables from ``.env``.

    Args:
        config_path: Optional override path to a YAML config file.

    Returns:
        Parsed configuration dictionary.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    target_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with target_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    return cfg


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root if not already absolute."""
    path = Path(relative_or_abs)
    return path if path.is_absolute() else PROJECT_ROOT / path


def resolve_device(requested_device: str | None = None) -> str:
    """Resolve PyTorch compute device from config/CLI setting.

    Args:
        requested_device: ``"cpu"``, ``"cuda"``, ``"mps"``, or ``"auto"``.

    Returns:
        Valid PyTorch device string.
    """
    setting = (requested_device or "cpu").lower()
    if setting == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if setting == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return setting


def get_env_var(name: str, default: str | None = None) -> str | None:
    """Read an environment variable after ensuring ``.env`` is loaded."""
    load_dotenv(PROJECT_ROOT / ".env")
    return os.getenv(name, default)
