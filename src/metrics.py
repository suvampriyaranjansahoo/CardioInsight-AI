"""Classification metrics for CAD prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def positive_probability(model: Any, x: Any) -> np.ndarray:
    """Return positive-class probabilities for estimators with varied APIs."""

    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x)
        return 1 / (1 + np.exp(-scores))
    predictions = model.predict(x)
    return np.asarray(predictions, dtype=float)


def evaluate_classifier(name: str, model: Any, x_test: Any, y_test: Any) -> dict[str, Any]:
    """Evaluate a binary classifier."""

    predictions = model.predict(x_test)
    probabilities = positive_probability(model, x_test)
    roc_auc = roc_auc_score(y_test, probabilities) if len(set(y_test)) > 1 else 0.0
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, probabilities)

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc,
        "classification_report": classification_report(y_test, predictions, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "precision_recall_curve": {
            "precision": precision_curve.tolist(),
            "recall": recall_curve.tolist(),
        },
    }

