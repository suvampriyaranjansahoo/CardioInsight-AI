"""Prediction API for single and batch CAD risk scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from constants import MODEL_BUNDLE_PATH
from metrics import positive_probability
from model_registry import ModelRegistry


class CADPredictor:
    """Load a trained artifact and generate CAD risk predictions."""

    def __init__(self, model_path: Path = MODEL_BUNDLE_PATH, model_name: str | None = None) -> None:
        self.bundle = ModelRegistry(model_path).load()
        self.model_name = model_name or self.bundle["best_model_name"]
        self.model = self.bundle["models"][self.model_name]

    def predict_frame(self, frame: pd.DataFrame, threshold: float = 0.50) -> pd.DataFrame:
        """Predict CAD risk for a dataframe."""

        target = self.bundle["target_column"]
        features = frame.drop(columns=[target], errors="ignore")
        engineered = self.bundle["feature_engineer"].transform(features)
        transformed = self.bundle["preprocessor"].transform(engineered)
        probabilities = positive_probability(self.model, transformed)
        labels = (probabilities >= threshold).astype(int)
        result = frame.copy()
        result["cad_risk_probability"] = probabilities
        result["cad_risk_label"] = labels
        result["cad_risk_category"] = result["cad_risk_label"].map({0: "Low CAD Risk", 1: "High CAD Risk"})
        return result

    def predict_one(self, payload: dict[str, Any], threshold: float = 0.50) -> dict[str, Any]:
        """Predict CAD risk for one patient record."""

        result = self.predict_frame(pd.DataFrame([payload]), threshold=threshold).iloc[0]
        return {
            "model": self.model_name,
            "risk_probability": float(result["cad_risk_probability"]),
            "risk_label": int(result["cad_risk_label"]),
            "risk_category": str(result["cad_risk_category"]),
        }

