# CardioInsight-AI

CardioInsight-AI productizes the uploaded research notebook, **AI-Based Early Prediction of Coronary Artery Disease**, into a production-style healthcare AI repository. The implementation preserves the notebook workflow: data loading, missing-value handling, encoding, scaling, stratified splitting, Random Forest, KNN, SVM, Naive Bayes, XGBoost, deep learning, stacking, SHAP explainability and final CAD risk prediction.

The primary dataset is `data/raw/heart.csv`. Cleveland and Framingham datasets are retained for validation, comparison and future extension.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/train_model.py --data data/raw/heart.csv
streamlit run app/streamlit_app.py
```

## Repository Highlights

- Production training pipeline in `src/train.py`
- Reusable prediction API in `src/predict.py`
- Streamlit dashboard with Home, Prediction, Analytics, Explain AI, Batch Prediction, About and Documentation pages
- Model comparison, cross-validation, hyperparameter tuning and ensemble learning
- TensorFlow/Keras DNN with dropout and early stopping support
- SHAP explainability utilities for summary and waterfall plots
- Docker, Docker Compose, CI/CD, tests and documentation

## Clinical Disclaimer

This project is for research, education and portfolio demonstration. It is not a medical device and must not be used as a substitute for professional clinical judgment.

