"""Feature importance extraction."""

from __future__ import annotations

from typing import Any

import pandas as pd


class FeatureImportanceAnalyzer:
    """Extract model-native or coefficient-based feature importances."""

    def compute(self, model: Any, feature_names: list[str]) -> pd.DataFrame:
        """Return sorted feature importances."""

        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
        elif hasattr(model, "coef_"):
            values = abs(model.coef_).reshape(-1)
        else:
            raise ValueError("Model does not expose feature importances or coefficients.")
        return (
            pd.DataFrame({"feature": feature_names, "importance": values})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

