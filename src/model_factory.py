"""Model factory for all notebook and production classifiers."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from constants import RANDOM_STATE

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency guard
    XGBClassifier = None


class ModelFactory:
    """Create configured classifiers for CAD prediction."""

    def __init__(self, random_state: int = RANDOM_STATE) -> None:
        self.random_state = random_state

    def create(self) -> dict[str, object]:
        """Return all supported classical ML models."""

        models: dict[str, object] = {
            "logistic_regression": LogisticRegression(max_iter=1000, random_state=self.random_state),
            "random_forest": RandomForestClassifier(n_estimators=250, random_state=self.random_state),
            "decision_tree": DecisionTreeClassifier(random_state=self.random_state),
            "knn": KNeighborsClassifier(),
            "svm": SVC(probability=True, random_state=self.random_state),
            "naive_bayes": GaussianNB(),
        }
        if XGBClassifier is not None:
            models["xgboost"] = XGBClassifier(
                eval_metric="logloss",
                random_state=self.random_state,
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
            )
        return models

