"""Dataset loading utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from logger import get_logger

LOGGER = get_logger(__name__)


class DataLoader:
    """Load primary, validation and batch prediction datasets."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        """Load a CSV dataset and validate that it is non-empty."""

        if not self.path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.path}")
        frame = pd.read_csv(self.path)
        if frame.empty:
            raise ValueError(f"Dataset is empty: {self.path}")
        LOGGER.info("Loaded dataset %s with shape %s", self.path, frame.shape)
        return frame

