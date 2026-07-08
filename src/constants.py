"""Project-wide constants for CardioInsight-AI."""

from __future__ import annotations

from pathlib import Path

PROJECT_NAME = "CardioInsight-AI"
RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15
PRIMARY_TARGET_CANDIDATES = ("target", "output", "TenYearCHD", "HeartDisease", "cardio")

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
IMAGE_DIR = ROOT_DIR / "images"
CONFIG_DIR = ROOT_DIR / "config"

PRIMARY_DATASET = RAW_DATA_DIR / "heart.csv"
CLEVELAND_DATASET = RAW_DATA_DIR / "Heart_disease_cleveland_new.csv"
FRAMINGHAM_DATASET = RAW_DATA_DIR / "framingham.csv"

MODEL_BUNDLE_PATH = MODEL_DIR / "cardioinsight_model_bundle.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"
PREDICTION_REPORT_DIR = REPORT_DIR / "predictions"

