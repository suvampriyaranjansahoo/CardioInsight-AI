"""Training orchestration for CardioInsight-AI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from config import DataConfig, ModelConfig
from constants import METRICS_PATH, MODEL_BUNDLE_PATH, RANDOM_STATE
from cross_validation import CrossValidator
from data_loader import DataLoader
from ensemble import EnsembleBuilder
from feature_engineering import ClinicalFeatureEngineer
from hyperparameter import HyperparameterTuner
from logger import get_logger
from metrics import evaluate_classifier
from model_factory import ModelFactory
from model_registry import ModelRegistry
from preprocessing import DataFramePreprocessor, DuplicateRemover
from utils import detect_target_column, write_json
from validation import DatasetValidator

LOGGER = get_logger(__name__)


class TrainingPipeline:
    """End-to-end training pipeline based on the uploaded notebook."""

    def __init__(self, data_config: DataConfig | None = None, model_config: ModelConfig | None = None) -> None:
        self.data_config = data_config or DataConfig()
        self.model_config = model_config or ModelConfig()

    def _split(
        self, x: pd.DataFrame, y: pd.Series
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        temp_size = self.data_config.test_size + self.data_config.validation_size
        x_train, x_temp, y_train, y_temp = train_test_split(
            x,
            y,
            test_size=temp_size,
            random_state=self.data_config.random_state,
            stratify=y,
        )
        relative_test = self.data_config.test_size / temp_size
        x_val, x_test, y_val, y_test = train_test_split(
            x_temp,
            y_temp,
            test_size=relative_test,
            random_state=self.data_config.random_state,
            stratify=y_temp,
        )
        return x_train, x_val, x_test, y_train, y_val, y_test

    def run(self, tune: bool = False, include_dnn: bool = False) -> dict[str, Any]:
        """Train models, evaluate them and save the production bundle."""

        raw = DataLoader(self.data_config.dataset_path).load()
        validator = DatasetValidator(self.data_config.target_column)
        target = validator.validate(raw)
        quality_report = validator.quality_report(raw)

        cleaned = DuplicateRemover().transform(raw)
        target = detect_target_column(cleaned, target)
        engineered = ClinicalFeatureEngineer().transform(cleaned)
        x = engineered.drop(columns=[target])
        y = engineered[target].astype(int)

        x_train, x_val, x_test, y_train, y_val, y_test = self._split(x, y)
        preprocessor = DataFramePreprocessor().fit(x_train, y_train)
        x_train_t = preprocessor.transform(x_train)
        x_val_t = preprocessor.transform(x_val)
        x_test_t = preprocessor.transform(x_test)

        models = ModelFactory(self.model_config.random_state).create()
        cv_results = CrossValidator(self.model_config.cv_folds, self.model_config.random_state).run(models, x_train_t, y_train)

        tuner = HyperparameterTuner(self.model_config.cv_folds, self.model_config.random_state)
        trained: dict[str, Any] = {}
        metrics: list[dict[str, Any]] = []
        for name, model in models.items():
            LOGGER.info("Training %s", name)
            fitted = tuner.tune(name, model, x_train_t, y_train) if tune else model.fit(x_train_t, y_train)
            trained[name] = fitted
            metrics.append(evaluate_classifier(name, fitted, x_test_t, y_test))

        if include_dnn:
            try:
                from neural_network import KerasCADClassifier, NeuralNetworkConfig

                dnn = KerasCADClassifier(
                    NeuralNetworkConfig(
                        epochs=self.model_config.dnn_epochs,
                        batch_size=self.model_config.dnn_batch_size,
                        dropout=self.model_config.dnn_dropout,
                    )
                ).fit(x_train_t, y_train, x_val_t, y_val)
                trained["dnn"] = dnn
                metrics.append(evaluate_classifier("dnn", dnn, x_test_t, y_test))
            except ImportError as exc:
                LOGGER.warning("TensorFlow is unavailable; skipping DNN training: %s", exc)

        ensemble_estimators = [
            (name, trained[name])
            for name in ("logistic_regression", "random_forest", "xgboost")
            if name in trained
        ]
        if len(ensemble_estimators) >= 2:
            voting = EnsembleBuilder().voting(ensemble_estimators).fit(x_train_t, y_train)
            trained["voting_ensemble"] = voting
            metrics.append(evaluate_classifier("voting_ensemble", voting, x_test_t, y_test))

            stacking = EnsembleBuilder().stacking(ensemble_estimators).fit(x_train_t, y_train)
            trained["stacking_ensemble"] = stacking
            metrics.append(evaluate_classifier("stacking_ensemble", stacking, x_test_t, y_test))

        best = max(metrics, key=lambda item: item["roc_auc"])
        bundle = {
            "target_column": target,
            "feature_columns": list(x.columns),
            "preprocessor": preprocessor,
            "feature_engineer": ClinicalFeatureEngineer(),
            "models": trained,
            "best_model_name": best["model"],
            "quality_report": quality_report,
            "cv_results": cv_results.to_dict(orient="records"),
            "metrics": metrics,
        }
        artifact = ModelRegistry(self.model_config.model_bundle_path).save(bundle)
        write_json({"best_model": best, "all_models": metrics, "cv_results": bundle["cv_results"]}, METRICS_PATH)
        LOGGER.info("Saved model bundle to %s", artifact)
        return bundle


def main() -> None:
    """CLI entrypoint for model training."""

    parser = argparse.ArgumentParser(description="Train CardioInsight-AI models.")
    parser.add_argument("--data", type=Path, default=None, help="Path to CSV dataset.")
    parser.add_argument("--model-out", type=Path, default=MODEL_BUNDLE_PATH, help="Output model bundle.")
    parser.add_argument("--tune", action="store_true", help="Enable grid-search tuning.")
    parser.add_argument("--include-dnn", action="store_true", help="Train TensorFlow/Keras DNN if available.")
    args = parser.parse_args()

    data_config = DataConfig(dataset_path=args.data) if args.data else DataConfig()
    model_config = ModelConfig(model_bundle_path=args.model_out, random_state=RANDOM_STATE)
    TrainingPipeline(data_config, model_config).run(tune=args.tune, include_dnn=args.include_dnn)


if __name__ == "__main__":
    main()

