"""Evaluation utilities for trained CardioInsight-AI artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from constants import METRICS_PATH, MODEL_BUNDLE_PATH
from data_loader import DataLoader
from metrics import evaluate_classifier
from model_registry import ModelRegistry
from utils import write_json


class EvaluationPipeline:
    """Evaluate a saved model bundle on any compatible CSV dataset."""

    def __init__(self, model_path: Path = MODEL_BUNDLE_PATH) -> None:
        self.bundle = ModelRegistry(model_path).load()

    def run(self, data_path: Path, output_path: Path = METRICS_PATH) -> dict[str, object]:
        """Evaluate every registered model on a labeled dataset."""

        frame = DataLoader(data_path).load()
        target = self.bundle["target_column"]
        engineered = self.bundle["feature_engineer"].transform(frame)
        x = engineered.drop(columns=[target])
        y = engineered[target].astype(int)
        x_t = self.bundle["preprocessor"].transform(x)

        results = {
            name: evaluate_classifier(name, model, x_t, y)
            for name, model in self.bundle["models"].items()
            if hasattr(model, "predict")
        }
        write_json(results, output_path)
        return results


def main() -> None:
    """CLI entrypoint for artifact evaluation."""

    parser = argparse.ArgumentParser(description="Evaluate a CardioInsight-AI model bundle.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL_BUNDLE_PATH)
    parser.add_argument("--output", type=Path, default=METRICS_PATH)
    args = parser.parse_args()
    EvaluationPipeline(args.model).run(args.data, args.output)


if __name__ == "__main__":
    main()

