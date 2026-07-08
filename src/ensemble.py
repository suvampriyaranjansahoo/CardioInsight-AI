"""Voting and stacking ensembles for CAD risk prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression


class EnsembleBuilder:
    """Build ensembles using notebook-inspired XGBoost/DNN stacking and sklearn voting."""

    def voting(self, estimators: list[tuple[str, Any]]) -> VotingClassifier:
        """Create a soft-voting ensemble."""

        return VotingClassifier(estimators=estimators, voting="soft")

    def stacking(self, estimators: list[tuple[str, Any]]) -> StackingClassifier:
        """Create a stacking classifier with logistic-regression meta learner."""

        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=1000),
            stack_method="predict_proba",
        )

    def notebook_meta_features(self, base_probabilities: list[np.ndarray]) -> np.ndarray:
        """Column-stack model probabilities, matching the uploaded notebook's ensemble logic."""

        return np.column_stack(base_probabilities)

