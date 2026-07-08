# API Documentation

## Training

```python
from train import TrainingPipeline

bundle = TrainingPipeline().run(tune=False, include_dnn=False)
```

## Prediction

```python
from predict import CADPredictor

predictor = CADPredictor()
prediction = predictor.predict_one({
    "age": 52,
    "sex": 1,
    "cp": 0,
    "trestbps": 125,
    "chol": 212,
    "fbs": 0,
    "restecg": 1,
    "thalach": 168,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 2,
    "ca": 2,
    "thal": 3,
})
```

## Batch Prediction

```bash
python scripts/predict_batch.py --input data/raw/heart.csv --output reports/batch_predictions.csv
```

