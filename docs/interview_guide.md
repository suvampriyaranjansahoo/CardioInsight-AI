# Interview Guide

## How to Explain the Project

CardioInsight-AI started as a CAD research notebook and was converted into a production-style ML repository. The system trains multiple supervised models, compares them with clinically relevant binary-classification metrics, supports ensemble learning and exposes predictions through a Streamlit application.

## Talking Points

- Why stratified splitting matters for medical targets.
- Why preprocessing must be fitted only on training data.
- Why ROC-AUC, recall and precision are all important in healthcare.
- How SHAP and feature importance help model transparency.
- How model artifacts include preprocessing to prevent training-serving skew.
- How Docker and CI/CD make the project reproducible.

## Possible Extensions

- Add calibration curves and threshold optimization.
- Add FastAPI for programmatic inference.
- Add model monitoring and drift reports.
- Validate externally on the Cleveland and Framingham datasets.

