"""Convenience model persistence API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_registry import ModelRegistry


def save_model(bundle: dict[str, Any], path: Path) -> Path:
    """Persist a trained model bundle."""

    return ModelRegistry(path).save(bundle)


def load_model(path: Path) -> dict[str, Any]:
    """Load a trained model bundle."""

    return ModelRegistry(path).load()

