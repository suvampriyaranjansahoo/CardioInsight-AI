# Installation Guide

## Requirements

- Python 3.10 or newer
- pip
- Optional: Docker

## Setup

```bash
git clone <repo-url>
cd CardioInsight-AI
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src pytest -q
```

For Linux or macOS, activate the environment with `source .venv/bin/activate`.

