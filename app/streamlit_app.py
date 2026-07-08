"""Professional Streamlit dashboard for CardioInsight-AI."""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from constants import MODEL_BUNDLE_PATH, PRIMARY_DATASET, REPORT_DIR
from data_loader import DataLoader
from eda import EDAReport
from model_registry import ModelRegistry
from predict import CADPredictor
from scripts.generate_prediction_report import PredictionReportBuilder
from train import TrainingPipeline


st.set_page_config(page_title="CardioInsight-AI", page_icon=":heart:", layout="wide")


@st.cache_data
def load_primary_data() -> pd.DataFrame:
    """Load the primary heart.csv dataset."""

    return DataLoader(PRIMARY_DATASET).load()


@st.cache_resource
def get_bundle() -> dict[str, object] | None:
    """Load a model bundle if it exists."""

    if not MODEL_BUNDLE_PATH.exists():
        return None
    return ModelRegistry(MODEL_BUNDLE_PATH).load()


def train_if_needed() -> dict[str, object]:
    """Train a baseline artifact for local dashboard use."""

    bundle = get_bundle()
    if bundle is not None:
        return bundle
    with st.spinner("Training production baseline from heart.csv..."):
        bundle = TrainingPipeline().run(tune=False, include_dnn=False)
    st.cache_resource.clear()
    return bundle


def home_page(frame: pd.DataFrame, bundle: dict[str, object] | None) -> None:
    """Render the home page."""

    st.title("CardioInsight-AI")
    st.caption("AI-based early prediction of coronary artery disease from the uploaded research notebook.")
    cols = st.columns(4)
    cols[0].metric("Patients", f"{len(frame):,}")
    cols[1].metric("Features", frame.shape[1] - 1)
    cols[2].metric("Target", "target")
    cols[3].metric("Best Model", bundle["best_model_name"] if bundle else "Not trained")
    st.dataframe(frame.head(20), use_container_width=True)


def prediction_page(bundle: dict[str, object]) -> None:
    """Render single-patient prediction UI."""

    st.header("Prediction")
    predictor = CADPredictor()
    feature_columns = [col for col in bundle["feature_columns"] if col in load_primary_data().columns]
    defaults = load_primary_data()[feature_columns].median(numeric_only=True).to_dict()

    with st.form("single_prediction"):
        values: dict[str, float] = {}
        cols = st.columns(3)
        for index, column in enumerate(feature_columns):
            default = float(defaults.get(column, 0.0))
            values[column] = cols[index % 3].number_input(column, value=default)
        submitted = st.form_submit_button("Predict CAD Risk")

    if submitted:
        prediction = predictor.predict_one(values)
        st.metric("CAD Risk Probability", f"{prediction['risk_probability']:.1%}")
        st.success(prediction["risk_category"] if prediction["risk_label"] == 0 else prediction["risk_category"])
        pdf_path = PredictionReportBuilder(REPORT_DIR / "predictions").build_single(values, prediction)
        st.download_button("Download PDF Report", pdf_path.read_bytes(), file_name=pdf_path.name, mime="application/pdf")


def analytics_page(frame: pd.DataFrame, bundle: dict[str, object]) -> None:
    """Render analytics and model comparison."""

    st.header("Analytics")
    report = EDAReport()
    outliers = report.outliers_iqr(frame)
    left, right = st.columns(2)
    left.subheader("Target Distribution")
    left.bar_chart(frame["target"].value_counts().sort_index())
    right.subheader("Outlier Counts")
    right.dataframe(pd.DataFrame(outliers.items(), columns=["feature", "outliers"]), use_container_width=True)
    st.subheader("Model Metrics")
    metrics = pd.DataFrame(bundle["metrics"])[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    st.dataframe(metrics.sort_values("roc_auc", ascending=False), use_container_width=True)
    st.bar_chart(metrics.set_index("model")["roc_auc"])


def explain_page(frame: pd.DataFrame, bundle: dict[str, object]) -> None:
    """Render explainability page."""

    st.header("Explain AI")
    st.write("Feature importance is shown for tree or linear models that expose native importance signals.")
    from feature_importance import FeatureImportanceAnalyzer

    model = bundle["models"][bundle["best_model_name"]]
    try:
        importance = FeatureImportanceAnalyzer().compute(model, bundle["preprocessor"].get_feature_names())
        st.dataframe(importance.head(20), use_container_width=True)
        st.bar_chart(importance.head(15).set_index("feature")["importance"])
    except ValueError:
        st.info("The selected best model does not expose direct feature importances.")
    st.caption("SHAP summary, force and waterfall plots are available through `src/explain.py` when SHAP is installed.")


def batch_page() -> None:
    """Render batch prediction UI."""

    st.header("Batch Prediction")
    upload = st.file_uploader("Upload CSV", type=["csv"])
    if upload is None:
        st.info("Upload a CSV with heart.csv-compatible feature columns.")
        return
    frame = pd.read_csv(upload)
    result = CADPredictor().predict_frame(frame)
    st.dataframe(result, use_container_width=True)
    csv_bytes = result.to_csv(index=False).encode("utf-8")
    st.download_button("Download Scored CSV", csv_bytes, file_name="cad_batch_predictions.csv", mime="text/csv")


def docs_page() -> None:
    """Render documentation links."""

    st.header("Documentation")
    for doc in sorted((ROOT / "docs").glob("*.md")):
        st.markdown(f"- [{doc.stem.replace('_', ' ').title()}]({doc.as_posix()})")


def about_page() -> None:
    """Render project context."""

    st.header("About")
    st.write(
        "This repository productizes the uploaded CAD research notebook into a maintainable ML system "
        "with reproducible training, validation, model comparison, explainability and deployment assets."
    )
    st.warning("Predictions are for research and decision-support demonstration only, not clinical diagnosis.")


def main() -> None:
    """Run the Streamlit app."""

    frame = load_primary_data()
    bundle = get_bundle()
    page = st.sidebar.radio("Pages", ["Home", "Prediction", "Analytics", "Explain AI", "Batch Prediction", "Documentation", "About"])
    if page == "Home":
        home_page(frame, bundle)
    elif page == "Prediction":
        prediction_page(train_if_needed())
    elif page == "Analytics":
        analytics_page(frame, train_if_needed())
    elif page == "Explain AI":
        explain_page(frame, train_if_needed())
    elif page == "Batch Prediction":
        train_if_needed()
        batch_page()
    elif page == "Documentation":
        docs_page()
    else:
        about_page()


if __name__ == "__main__":
    main()
