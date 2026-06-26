#!/bin/bash

set -e

echo "Starting Fake Job Posting Detector..."

mkdir -p logs artifacts models data/raw data/processed

echo "Starting FastAPI backend on port 8000..."
uvicorn app.main:app --host 0.0.0.0 --port 8000 &

echo "Starting Streamlit frontend on port 8501..."
streamlit run app/streamlit_app.py \
    --server.address 0.0.0.0 \
    --server.port 8501 \
    --server.headless true \
    --browser.gatherUsageStats false