"""SHAP explainability utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from constants import IMAGE_DIR, MODEL_BUNDLE_PATH
from model_registry import ModelRegistry
from utils import ensure_directory


class ShapExplainer:
    """Create SHAP summary, waterfall and force-plot artifacts."""

    def __init__(self, model_path: Path = MODEL_BUNDLE_PATH, model_name: str | None = None) -> None:
        self.bundle = ModelRegistry(model_path).load()
        self.model_name = model_name or self.bundle["best_model_name"]
        self.model = self.bundle["models"][self.model_name]

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply feature engineering and preprocessing before SHAP."""

        target = self.bundle["target_column"]
        features = frame.drop(columns=[target], errors="ignore")
        engineered = self.bundle["feature_engineer"].transform(features)
        return self.bundle["preprocessor"].transform(engineered)

    def shap_values(self, transformed: pd.DataFrame) -> Any:
        """Compute SHAP values with the installed SHAP backend."""

        import shap

        explainer = shap.Explainer(self.model, transformed)
        return explainer(transformed)

    def summary_plot(self, transformed: pd.DataFrame, output_path: Path = IMAGE_DIR / "shap_summary.png") -> Path:
        """Save a SHAP summary plot."""

        import shap

        ensure_directory(output_path.parent)
        values = self.shap_values(transformed)
        shap.plots.beeswarm(values, show=False)
        plt.tight_layout()
        plt.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close()
        return output_path

    def waterfall_plot(self, transformed: pd.DataFrame, row: int = 0, output_path: Path = IMAGE_DIR / "shap_waterfall.png") -> Path:
        """Save a SHAP waterfall plot for one patient."""

        import shap

        ensure_directory(output_path.parent)
        values = self.shap_values(transformed)
        shap.plots.waterfall(values[row], show=False)
        plt.tight_layout()
        plt.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close()
        return output_path

