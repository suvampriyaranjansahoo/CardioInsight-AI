"""Visualization functions for EDA and model evaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from utils import ensure_directory


class Visualizer:
    """Save publication-quality charts used by reports and the dashboard."""

    def target_distribution(self, frame: pd.DataFrame, target: str, path: Path) -> Path:
        """Save target-class distribution chart."""

        ensure_directory(path.parent)
        plt.figure(figsize=(6, 4))
        sns.countplot(data=frame, x=target)
        plt.title("CAD Class Distribution")
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        return path

    def correlation_heatmap(self, frame: pd.DataFrame, path: Path) -> Path:
        """Save a correlation heatmap."""

        ensure_directory(path.parent)
        numeric = frame.select_dtypes(include="number")
        plt.figure(figsize=(12, 8))
        sns.heatmap(numeric.corr(), cmap="coolwarm", annot=False)
        plt.title("Feature Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        return path

    def model_comparison(self, metrics: pd.DataFrame, path: Path) -> Path:
        """Save a model-comparison bar chart."""

        ensure_directory(path.parent)
        plt.figure(figsize=(9, 5))
        sns.barplot(data=metrics, x="model", y="roc_auc")
        plt.xticks(rotation=30, ha="right")
        plt.title("Model ROC-AUC Comparison")
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        return path

