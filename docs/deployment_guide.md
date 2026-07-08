# Deployment Guide

## Local Streamlit

```bash
pip install -r requirements.txt
python scripts/train_model.py --data data/raw/heart.csv
streamlit run app/streamlit_app.py
```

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

