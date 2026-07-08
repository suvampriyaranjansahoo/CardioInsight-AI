# Technical Documentation

CardioInsight-AI converts the uploaded CAD notebook into a modular machine-learning system. The training pipeline loads `heart.csv`, validates target labels, removes duplicates, creates clinical features, performs stratified train/validation/test splitting, fits preprocessing only on training data, trains multiple classifiers, compares metrics and saves a complete model bundle.

## Core Modules

- `src/data_loader.py`: CSV loading with basic safety checks.
- `src/validation.py`: target detection and quality reporting.
- `src/preprocessing.py`: median/mode imputation, one-hot encoding and standard scaling.
- `src/feature_engineering.py`: clinical interaction features such as age-cholesterol risk.
- `src/model_factory.py`: Logistic Regression, Random Forest, Decision Tree, KNN, SVM, Naive Bayes and XGBoost.
- `src/neural_network.py`: TensorFlow/Keras DNN with Dropout and EarlyStopping.
- `src/ensemble.py`: soft voting and stacking with logistic meta learner.
- `src/explain.py`: SHAP summary and waterfall plot generation.

## Reproducibility

The random seed is fixed at `42`, matching the notebook. Splits are stratified to preserve CAD class balance.

