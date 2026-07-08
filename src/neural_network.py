"""TensorFlow/Keras neural network used by the notebook pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class NeuralNetworkConfig:
    """Configuration for the DNN classifier."""

    epochs: int = 20
    batch_size: int = 32
    dropout: float = 0.30
    patience: int = 5


class KerasCADClassifier:
    """Small dense neural network with dropout and early stopping."""

    def __init__(self, config: NeuralNetworkConfig | None = None) -> None:
        self.config = config or NeuralNetworkConfig()
        self.model: Any | None = None
        self.history: Any | None = None

    def _build(self, input_dim: int) -> Any:
        import tensorflow as tf

        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(input_dim,)),
                tf.keras.layers.Dense(64, activation="relu"),
                tf.keras.layers.Dropout(self.config.dropout),
                tf.keras.layers.Dense(32, activation="relu"),
                tf.keras.layers.Dropout(self.config.dropout),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        return model

    def fit(self, x_train: Any, y_train: Any, x_val: Any | None = None, y_val: Any | None = None) -> "KerasCADClassifier":
        """Train the neural network."""

        import tensorflow as tf

        self.model = self._build(x_train.shape[1])
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss" if x_val is not None else "loss",
                patience=self.config.patience,
                restore_best_weights=True,
            )
        ]
        validation_data = (x_val, y_val) if x_val is not None and y_val is not None else None
        self.history = self.model.fit(
            x_train,
            y_train,
            validation_data=validation_data,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            verbose=0,
            callbacks=callbacks,
        )
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        """Return two-column probabilities compatible with sklearn."""

        if self.model is None:
            raise RuntimeError("Neural network has not been fitted.")
        positive = self.model.predict(x, verbose=0).reshape(-1)
        return np.column_stack([1 - positive, positive])

    def predict(self, x: Any) -> np.ndarray:
        """Predict binary labels."""

        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)

