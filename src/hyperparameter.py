"""Hyperparameter tuning for selected CAD classifiers."""

from __future__ import annotations

from typing import Any

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from constants import RANDOM_STATE


class HyperparameterTuner:
    """Grid-search high-value models with compact production-ready grids."""

    PARAM_GRIDS = {
        "logistic_regression": {"C": [0.1, 1.0, 5.0], "solver": ["lbfgs"]},
        "random_forest": {
            "n_estimators": [150, 250],
            "max_depth": [None, 4, 8],
            "min_samples_split": [2, 5],
        },
        "xgboost": {
            "max_depth": [3, 4],
            "learning_rate": [0.03, 0.05],
            "n_estimators": [150, 250],
        },
    }

    def __init__(self, folds: int = 5, random_state: int = RANDOM_STATE) -> None:
        self.folds = folds
        self.random_state = random_state

    def tune(self, name: str, model: Any, x: Any, y: Any) -> Any:
        """Return the best estimator for a named model if a grid is available."""

        grid = self.PARAM_GRIDS.get(name)
        if not grid:
            return model.fit(x, y)
        cv = StratifiedKFold(n_splits=self.folds, shuffle=True, random_state=self.random_state)
        search = GridSearchCV(model, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        search.fit(x, y)
        return search.best_estimator_

