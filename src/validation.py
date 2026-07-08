"""Data validation rules for CAD prediction datasets."""

from __future__ import annotations

import pandas as pd

from utils import detect_target_column


class DatasetValidator:
    """Validate schema, target and basic data quality."""

    def __init__(self, target_column: str | None = None) -> None:
        self.target_column = target_column

    def validate(self, frame: pd.DataFrame) -> str:
        """Return the detected target column after validating the frame."""

        if frame.empty:
            raise ValueError("Input dataset is empty.")
        target = detect_target_column(frame, self.target_column)
        if frame[target].nunique(dropna=True) < 2:
            raise ValueError(f"Target '{target}' must contain at least two classes.")
        return target

    def quality_report(self, frame: pd.DataFrame) -> dict[str, object]:
        """Produce a lightweight data-quality report."""

        return {
            "rows": int(frame.shape[0]),
            "columns": int(frame.shape[1]),
            "missing_values": frame.isna().sum().to_dict(),
            "duplicate_rows": int(frame.duplicated().sum()),
            "dtypes": {col: str(dtype) for col, dtype in frame.dtypes.items()},
        }

