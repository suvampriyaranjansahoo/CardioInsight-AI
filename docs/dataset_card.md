# Dataset Card

## Primary Dataset

`data/raw/heart.csv` is the primary dataset, as requested. It includes 14 columns:

`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`, `target`.

## Target

`target` is the CAD risk label. The project treats `1` as elevated CAD risk and `0` as lower CAD risk.

## Secondary Datasets

- `Heart_disease_cleveland_new.csv`: compatible Cleveland dataset for validation and comparison.
- `framingham.csv`: Framingham-style dataset with `TenYearCHD`, retained for future extension.

## Data Quality Handling

The pipeline reports missing values, duplicates, dtypes and row counts. Training removes duplicates, imputes missing numeric values with medians, imputes categorical values with modes and uses one-hot encoding for categorical features.

