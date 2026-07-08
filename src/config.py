"""Configuration objects for CardioInsight-AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from constants import (
    MODEL_BUNDLE_PATH,
    PRIMARY_DATASET,
    RANDOM_STATE,
    TEST_SIZE,
    VALIDATION_SIZE,
)


@dataclass(frozen=True)
class DataConfig:
    """Dataset and split settings."""

    dataset_path: Path = PRIMARY_DATASET
    target_column: str | None = None
    test_size: float = TEST_SIZE
    validation_size: float = VALIDATION_SIZE
    random_state: int = RANDOM_STATE


@dataclass(frozen=True)
class ModelConfig:
    """Model training settings aligned with the uploaded notebook."""

    random_state: int = RANDOM_STATE
    cv_folds: int = 5
    tune_models: tuple[str, ...] = ("logistic_regression", "random_forest", "xgboost")
    model_bundle_path: Path = MODEL_BUNDLE_PATH
    dnn_epochs: int = 20
    dnn_batch_size: int = 32
    dnn_dropout: float = 0.30


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration for the product dashboard."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    risk_threshold: float = 0.50

