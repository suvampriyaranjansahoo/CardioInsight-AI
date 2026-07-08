# Deployment Guide

## Local Streamlit

```bash
pip install -r requirements.txt
python scripts/train_model.py --data data/raw/heart.csv
streamlit run app/streamlit_app.py
```

For full local deep learning support, install:

```bash
pip install -r requirements-full.txt
```

## Streamlit Community Cloud

The app is configured to deploy on Python 3.11 through `runtime.txt`. Streamlit Cloud should use:

```text
Repository: suvampriyaranjansahoo/CardioInsight-AI
Branch: main
Main file path: app/streamlit_app.py
```

TensorFlow is intentionally kept in `requirements-full.txt` because it is optional for the deployed dashboard and can fail on unsupported Python runtimes.

## Docker

```bash
docker build -t cardioinsight-ai .
docker run -p 8501:8501 cardioinsight-ai
```

## Docker Compose

```bash
docker compose up --build
```

The app is served at `http://localhost:8501`.
