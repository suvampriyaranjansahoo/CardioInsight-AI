"""Exploratory data analysis reports."""

from __future__ import annotations

import pandas as pd


class EDAReport:
    """Generate reusable EDA summaries."""

    def describe(self, frame: pd.DataFrame) -> dict[str, object]:
        """Return structured EDA output for dashboards and reports."""

        numeric = frame.select_dtypes(include="number")
        return {
            "shape": frame.shape,
            "columns": list(frame.columns),
            "missing_values": frame.isna().sum().to_dict(),
            "duplicates": int(frame.duplicated().sum()),
            "summary": frame.describe(include="all").fillna("").to_dict(),
            "correlation": numeric.corr().fillna(0).to_dict() if not numeric.empty else {},
        }

    def outliers_iqr(self, frame: pd.DataFrame) -> dict[str, int]:
        """Count IQR outliers by numeric column."""

        counts: dict[str, int] = {}
        for column in frame.select_dtypes(include="number").columns:
            q1 = frame[column].quantile(0.25)
            q3 = frame[column].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            counts[column] = int(((frame[column] < lower) | (frame[column] > upper)).sum())
        return counts

