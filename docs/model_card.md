# Model Card

## Intended Use

CardioInsight-AI estimates coronary artery disease risk from tabular clinical features. It is intended for research, education, portfolio review and product prototyping.

## Not Intended For

The model is not approved for clinical diagnosis, triage or treatment decisions.

## Models

The repository trains Logistic Regression, Random Forest, Decision Tree, KNN, SVM, Naive Bayes and XGBoost. It can also train a TensorFlow/Keras DNN with Dropout and EarlyStopping. Ensembles include soft voting and stacking with a logistic meta learner.

## Metrics

The training pipeline reports accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve points, precision-recall curve points and classification report values.

## Explainability

Feature importance is available for models with native importances or coefficients. SHAP summary and waterfall plots are supported through `src/explain.py`.

