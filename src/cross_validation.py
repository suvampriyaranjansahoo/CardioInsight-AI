"""Cross-validation utilities."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from constants import RANDOM_STATE


class CrossValidator:
    """Run reproducible stratified cross-validation."""

    def __init__(self, folds: int = 5, random_state: int = RANDOM_STATE) -> None:
        self.folds = folds
        self.random_state = random_state

    def run(self, models: dict[str, Any], x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Evaluate models with accuracy, F1 and ROC-AUC."""

        cv = StratifiedKFold(n_splits=self.folds, shuffle=True, random_state=self.random_state)
        rows: list[dict[str, float | str]] = []
        for name, model in models.items():
            scores = cross_validate(
                model,
                x,
                y,
                cv=cv,
                scoring=("accuracy", "f1", "roc_auc"),
                error_score="raise",
            )
            rows.append(
                {
                    "model": name,
                    "cv_accuracy": scores["test_accuracy"].mean(),
                    "cv_f1": scores["test_f1"].mean(),
                    "cv_roc_auc": scores["test_roc_auc"].mean(),
                }
            )
        return pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)

