.PHONY: install train test lint app docker

install:
	pip install -r requirements.txt

train:
	python scripts/train_model.py --data data/raw/heart.csv

test:
	PYTHONPATH=src pytest -q

lint:
	ruff check src app scripts tests

app:
	streamlit run app/streamlit_app.py

docker:
	docker build -t cardioinsight-ai .

