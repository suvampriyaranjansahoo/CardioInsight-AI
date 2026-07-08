"""Feature engineering for clinical CAD risk signals."""

from __future__ import annotations

import numpy as np
import pandas as pd


class ClinicalFeatureEngineer:
    """Create interpretable features without changing the original schema contract."""

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Add clinically meaningful interaction and risk-band features when possible."""

        engineered = frame.copy()
        if {"age", "chol"}.issubset(engineered.columns):
            engineered["age_cholesterol_risk"] = engineered["age"] * engineered["chol"]
        if {"thalach", "age"}.issubset(engineered.columns):
            engineered["max_hr_age_ratio"] = engineered["thalach"] / np.maximum(engineered["age"], 1)
        if {"trestbps", "chol"}.issubset(engineered.columns):
            engineered["bp_cholesterol_load"] = engineered["trestbps"] + engineered["chol"]
        if "oldpeak" in engineered.columns:
            engineered["st_depression_flag"] = (engineered["oldpeak"] > 1.0).astype(int)
        if "age" in engineered.columns:
            engineered["age_risk_band"] = pd.cut(
                engineered["age"],
                bins=[0, 40, 55, 70, 120],
                labels=["low", "moderate", "high", "very_high"],
                include_lowest=True,
            ).astype(str)
        return engineered

