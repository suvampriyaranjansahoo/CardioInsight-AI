"""General utilities for file IO, target detection and JSON serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from constants import PRIMARY_TARGET_CANDIDATES


def ensure_directory(path: Path) -> Path:
    """Create a directory if needed and return it."""

    path.mkdir(parents=True, exist_ok=True)
    return path


def detect_target_column(frame: pd.DataFrame, explicit_target: str | None = None) -> str:
    """Detect the target column using the notebook's candidate list."""

    if explicit_target:
        if explicit_target not in frame.columns:
            raise ValueError(f"Target column '{explicit_target}' is missing.")
        return explicit_target

    for candidate in PRIMARY_TARGET_CANDIDATES:
        if candidate in frame.columns:
            return candidate
    return str(frame.columns[-1])


def to_builtin(value: Any) -> Any:
    """Convert numpy/pandas values into JSON-friendly Python objects."""

    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    return value


def write_json(payload: dict[str, Any], path: Path) -> None:
    """Write a dictionary as pretty JSON."""

    ensure_directory(path.parent)
    path.write_text(json.dumps(payload, indent=2, default=to_builtin), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file."""

    return json.loads(path.read_text(encoding="utf-8"))

