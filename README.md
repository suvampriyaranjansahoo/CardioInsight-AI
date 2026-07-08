# CardioInsight-AI

## AI-Powered Early Prediction of Coronary Artery Disease

CardioInsight-AI is a production-ready AI healthcare project for early coronary artery disease risk prediction. It transforms an end-to-end research notebook into a structured machine-learning repository with clean architecture, reusable pipelines, model comparison, explainable AI, deployment assets, automated testing and an interactive Streamlit dashboard.

This project is designed to demonstrate practical AI Engineering, Machine Learning Engineering, Data Science and AI Product skills in one cohesive repository.

## Why This Project Matters

Coronary artery disease is one of the leading causes of mortality worldwide. Early risk prediction can support preventive screening, clinical prioritization and patient awareness. CardioInsight-AI uses tabular clinical indicators to estimate CAD risk and explains model behavior through interpretable analytics and SHAP-based explainability.

The goal is not only to train a model, but to show how a notebook can be converted into a maintainable, deployable and recruiter-ready AI product.

## Project Highlights

- End-to-end ML pipeline from raw data to prediction
- Production-style Python package structure
- Classical ML, deep learning and ensemble learning
- Explainable AI with SHAP and feature importance
- Streamlit dashboard for interactive prediction and analytics
- Batch prediction workflow for CSV uploads
- Downloadable PDF prediction reports
- Docker and Docker Compose deployment
- GitHub Actions CI/CD workflow
- Dataset card, model card, architecture docs and deployment guide
- Pytest-based test suite

## Tech Stack

| Area | Tools |
| --- | --- |
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | TensorFlow, Keras |
| Explainability | SHAP, feature importance |
| Visualization | Matplotlib, Seaborn, Streamlit |
| Model Persistence | Joblib |
| Reporting | FPDF |
| Testing | Pytest |
| DevOps | Docker, Docker Compose, GitHub Actions |

## Machine Learning Workflow

The implementation preserves the uploaded notebook workflow and converts it into reusable production modules.

```text
Raw Dataset
   -> Data Loading
   -> Data Validation
   -> Missing Value Handling
   -> Duplicate Removal
   -> Outlier Analysis
   -> Feature Engineering
   -> Encoding and Scaling
   -> Train / Validation / Test Split
   -> Model Training
   -> Cross Validation
   -> Hyperparameter Tuning
   -> Model Comparison
   -> Ensemble Learning
   -> Explainability
   -> Prediction Dashboard
```

## Models Implemented

The repository trains and evaluates multiple model families:

- Logistic Regression
- Random Forest
- Decision Tree
- K-Nearest Neighbors
- Support Vector Machine
- Naive Bayes
- XGBoost
- TensorFlow/Keras Deep Neural Network
- Soft Voting Ensemble
- Stacking Ensemble with logistic meta learner

## Evaluation

The evaluation pipeline reports:

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Confusion matrix
- ROC curve
- Precision-recall curve
- Classification report
- Cross-validation metrics

## Explainable AI

CardioInsight-AI includes explainability components for model transparency:

- Global feature importance
- SHAP summary plot
- SHAP waterfall plot
- Model-level interpretation utilities
- Dashboard-ready explanation outputs

This is especially important for healthcare AI, where model predictions should be interpretable and auditable.

## Streamlit Dashboard

The project includes a professional multi-page Streamlit application.

### Pages

- **Home**: project overview and dataset summary
- **Prediction**: single-patient CAD risk prediction
- **Analytics**: EDA, target distribution, outlier counts and model metrics
- **Explain AI**: feature importance and explainability outputs
- **Batch Prediction**: upload CSV files and download scored results
- **Documentation**: project documentation links
- **About**: project purpose and clinical disclaimer

## Repository Structure

```text
CardioInsight-AI/
├── app/
│   └── streamlit_app.py
├── config/
│   └── model_config.yml
├── data/
│   └── raw/
│       ├── heart.csv
│       ├── Heart_disease_cleveland_new.csv
│       └── framingham.csv
├── deployment/
├── docs/
├── models/
├── notebooks/
│   └── CAD_Error_Free_Research_Notebook.ipynb
├── reports/
├── scripts/
├── src/
│   ├── config.py
│   ├── constants.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── validation.py
│   ├── feature_engineering.py
│   ├── model_factory.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── ensemble.py
│   ├── neural_network.py
│   ├── explain.py
│   └── model_registry.py
├── tests/
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Dataset

The primary dataset is:

```text
data/raw/heart.csv
```

The target column is:

```text
target
```

Additional datasets are included for validation, comparison and future extension:

- `Heart_disease_cleveland_new.csv`
- `framingham.csv`

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/suvampriyaranjansahoo/CardioInsight-AI.git
cd CardioInsight-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Models

```bash
python scripts/train_model.py --data data/raw/heart.csv
```

### 5. Launch the Dashboard

```bash
streamlit run app/streamlit_app.py
```

## Batch Prediction

```bash
python scripts/predict_batch.py --input data/raw/heart.csv --output reports/batch_predictions.csv
```

## Run Tests

```bash
PYTHONPATH=src pytest -q
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH="src"
pytest -q
```

## Docker Deployment

Build the image:

```bash
docker build -t cardioinsight-ai .
```

Run the container:

```bash
docker run -p 8501:8501 cardioinsight-ai
```

Or use Docker Compose:

```bash
docker compose up --build
```

## What This Demonstrates to Recruiters

This repository demonstrates more than model training. It shows the full lifecycle of a machine-learning product:

- Translating a research notebook into production code
- Designing modular ML pipelines
- Applying supervised learning and deep learning
- Building ensemble models
- Evaluating models with healthcare-relevant metrics
- Adding explainability for trustworthy AI
- Creating an interactive product dashboard
- Writing professional documentation
- Packaging the project with Docker
- Adding automated tests and CI/CD

## Future Improvements

- Add FastAPI inference service
- Add model calibration and threshold optimization
- Add MLflow experiment tracking
- Add drift monitoring
- Add external validation on more clinical datasets
- Add authentication for deployed dashboard access

## Clinical Disclaimer

This project is for research, education and portfolio demonstration only. It is not a medical device and must not be used as a substitute for professional clinical judgment, diagnosis or treatment.

## Author

**Suvam Priyaranjan Sahoo**  
GitHub: [suvampriyaranjansahoo](https://github.com/suvampriyaranjansahoo)

