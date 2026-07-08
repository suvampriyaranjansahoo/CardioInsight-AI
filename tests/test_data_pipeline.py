"""Tests for data loading, validation and preprocessing."""

from __future__ import annotations

from pathlib import Path

from data_loader import DataLoader
from feature_engineering import ClinicalFeatureEngineer
from preprocessing import DataFramePreprocessor, DuplicateRemover
from validation import DatasetValidator


def test_primary_dataset_loads() -> None:
    """The primary dataset should load and contain the target column."""

    frame = DataLoader(Path("data/raw/heart.csv")).load()
    assert not frame.empty
    assert "target" in frame.columns


def test_validation_and_preprocessing_pipeline() -> None:
    """Validation, feature engineering and preprocessing should produce numeric features."""

    frame = DataLoader(Path("data/raw/heart.csv")).load().head(80)
    target = DatasetValidator().validate(frame)
    cleaned = DuplicateRemover().transform(frame)
    engineered = ClinicalFeatureEngineer().transform(cleaned)
    x = engineered.drop(columns=[target])
    y = engineered[target]
    transformed = DataFramePreprocessor().fit(x, y).transform(x)
    assert transformed.shape[0] == x.shape[0]
    assert transformed.isna().sum().sum() == 0

