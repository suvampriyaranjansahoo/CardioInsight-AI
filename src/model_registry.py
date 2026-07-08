"""Model registry backed by joblib artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from utils import ensure_directory


class ModelRegistry:
    """Persist and load trained model bundles."""

    def __init__(self, artifact_path: Path) -> None:
        self.artifact_path = artifact_path

    def save(self, bundle: dict[str, Any]) -> Path:
        """Save a full training bundle."""

        ensure_directory(self.artifact_path.parent)
        joblib.dump(bundle, self.artifact_path)
        return self.artifact_path

    def load(self) -> dict[str, Any]:
        """Load a full training bundle."""

        if not self.artifact_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {self.artifact_path}")
        return joblib.load(self.artifact_path)

