# Architecture

```mermaid
flowchart LR
  A["heart.csv"] --> B["DataLoader"]
  B --> C["DatasetValidator"]
  C --> D["DuplicateRemover"]
  D --> E["ClinicalFeatureEngineer"]
  E --> F["Train / Validation / Test Split"]
  F --> G["DataFramePreprocessor"]
  G --> H["ModelFactory"]
  H --> I["Model Comparison"]
  I --> J["Voting and Stacking Ensembles"]
  J --> K["ModelRegistry"]
  K --> L["CADPredictor"]
  L --> M["Streamlit Dashboard"]
  K --> N["SHAP Explainer"]
```

The system separates data concerns, model concerns, inference concerns and UI concerns. The saved artifact includes the feature engineer, preprocessor, trained estimators, metrics and best-model metadata, so inference uses the same transformations as training.

