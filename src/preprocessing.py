"""Preprocessing pipeline: missing values, duplicates, encoding and scaling."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


class DuplicateRemover:
    """Remove duplicate rows before splitting, as required by the project."""

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a de-duplicated copy."""

        return frame.drop_duplicates().reset_index(drop=True)


class DataFramePreprocessor(BaseEstimator, TransformerMixin):
    """Sklearn-compatible preprocessing for tabular heart-disease data."""

    def __init__(self) -> None:
        self.numeric_features_: list[str] = []
        self.categorical_features_: list[str] = []
        self.transformer_: ColumnTransformer | None = None

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> "DataFramePreprocessor":
        """Fit imputers, one-hot encoder and scaler."""

        self.numeric_features_ = list(x.select_dtypes(include="number").columns)
        self.categorical_features_ = [col for col in x.columns if col not in self.numeric_features_]

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        self.transformer_ = ColumnTransformer(
            transformers=[
                ("numeric", numeric_pipeline, self.numeric_features_),
                ("categorical", categorical_pipeline, self.categorical_features_),
            ],
            remainder="drop",
        )
        self.transformer_.fit(x, y)
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Transform input features into a scaled numeric feature matrix."""

        if self.transformer_ is None:
            raise RuntimeError("Preprocessor has not been fitted.")
        values = self.transformer_.transform(x)
        return pd.DataFrame(values, columns=self.get_feature_names(), index=x.index)

    def get_feature_names(self) -> list[str]:
        """Return transformed feature names."""

        if self.transformer_ is None:
            return []
        names = list(self.numeric_features_)
        if self.categorical_features_:
            encoder = self.transformer_.named_transformers_["categorical"].named_steps["encoder"]
            names.extend(encoder.get_feature_names_out(self.categorical_features_).tolist())
        return names

