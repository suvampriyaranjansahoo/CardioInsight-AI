"""Tests for model construction."""

from __future__ import annotations

from model_factory import ModelFactory


def test_model_factory_contains_required_models() -> None:
    """The factory should expose the requested classical ML models."""

    models = ModelFactory().create()
    required = {"logistic_regression", "random_forest", "decision_tree", "knn", "svm", "naive_bayes"}
    assert required.issubset(models)

