# Usage Guide

## Fake Job Posting Detector

This document explains how to use the Fake Job Posting Detector project locally, through FastAPI, through Streamlit, and with Docker.

---

## Available Usage Modes

The project can be used in four ways:

```text
1. Train the model locally
2. Run the FastAPI backend
3. Run the Streamlit dashboard
4. Run the complete Docker container
```

---

## 1. Project Setup

### Clone Repository

```bash
git clone <your-github-repo-url>
cd fake-job-posting-detector
```

Replace `<your-github-repo-url>` with the actual GitHub repository URL.

---

## 2. Dataset Setup

Place the dataset at:

```text
data/raw/fake_job_postings.csv
```

Expected target column:

```text
fraudulent
```

Target mapping:

```text
0 = Genuine Job
1 = Fake Job
```

---

## 3. Environment Setup Using uv

Install dependencies:

```bash
uv sync
```

Run commands using:

```bash
uv run <command>
```

---

## 4. Environment Setup Using pip

Create virtual environment:

```bash
python -m venv .venv
```

Activate on Windows CMD or PowerShell:

```bash
.venv\Scripts\activate
```

Activate on Git Bash:

```bash
source .venv/Scripts/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 5. Train the Model

Run full training pipeline:

```bash
uv run python train.py
```

Or with normal Python environment:

```bash
python train.py
```

This will run:

```text
Data Ingestion
Data Validation
Preprocessing
Feature Engineering
Model Training
Model Evaluation
Model Saving
```

Expected output files:

```text
models/fake_job_tfidf_logistic.pkl
artifacts/metrics.json
artifacts/classification_report.txt
```

---

## 6. Run Model Comparison

```bash
uv run python -m src.model_comparison
```

Or:

```bash
python -m src.model_comparison
```

This creates:

```text
artifacts/model_comparison.json
```

Compared models:

```text
Logistic Regression
LinearSVC
Multinomial Naive Bayes
```

---

## 7. Run FastAPI Backend

Start API:

```bash
uv run uvicorn app.main:app --reload
```

Or:

```bash
uvicorn app.main:app --reload
```

Open API docs:

```text
http://127.0.0.1:8000/docs
```

Available endpoints:

```text
GET  /
GET  /health
POST /predict
```

---

## 8. Test Health Endpoint

Open in browser:

```text
http://127.0.0.1:8000/health
```

Or use curl:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

---

## 9. Test Prediction Endpoint

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

Steps:

```text
1. Open POST /predict
2. Click Try it out
3. Paste JSON input
4. Click Execute
5. Check response body
```

Example request:

```json
{
  "title": "Data Entry Operator",
  "location": "Remote",
  "department": "",
  "salary_range": "5000-10000",
  "company_profile": "",
  "description": "Work from home and earn money easily. No interview required. Immediate joining.",
  "requirements": "No experience required. Basic typing skills.",
  "benefits": "Flexible timing, daily payment, work from home",
  "employment_type": "Part-time",
  "required_experience": "Not Applicable",
  "required_education": "High School or equivalent",
  "industry": "",
  "function": "Administrative"
}
```

Example response:

```json
{
  "prediction": 1,
  "label": "Fake Job",
  "fraud_probability": 0.9977
}
```

---

## 10. Run Streamlit Dashboard

Start Streamlit:

```bash
uv run streamlit run app/streamlit_app.py
```

Or:

```bash
streamlit run app/streamlit_app.py
```

Open:

```text
http://127.0.0.1:8501
```

---

## 11. Streamlit Dashboard Pages

The dashboard includes:

```text
Prediction UI
EDA Insights
Model Performance
Model Explainability
Local Explanation
About Project
```

### Prediction UI

Use this page to enter job posting details and get:

```text
Genuine Job / Fake Job prediction
Fraud probability
Risk-style output
```

### EDA Insights

Use this page to explore:

```text
Dataset overview
Class distribution
Missing values
Text patterns
Fraud vs genuine trends
```

### Model Performance

Use this page to view:

```text
Accuracy
Fraud Precision
Fraud Recall
Fraud F1-score
ROC-AUC
Confusion Matrix
Model comparison
```

### Model Explainability

Use this page to view:

```text
Top fake job indicators
Top genuine job indicators
Coefficient-based global explanation
```

### Local Explanation

Use this page to understand one prediction:

```text
Words pushing toward Fake Job
Words pushing toward Genuine Job
Fraud probability
```

---

## 12. Run MLflow UI

Start MLflow:

```bash
uv run mlflow ui
```

Or:

```bash
mlflow ui
```

Open:

```text
http://127.0.0.1:5000
```

Use MLflow to inspect:

```text
Experiment runs
Model parameters
TF-IDF parameters
Fraud precision
Fraud recall
Fraud F1-score
ROC-AUC
```

---

## 13. Run With Docker

Pull Docker image:

```bash
docker pull shivamrajput130/fake-job-posting-detector:latest
```

Run container:

```bash
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

Open:

```text
FastAPI Docs: http://127.0.0.1:8000/docs
Streamlit App: http://127.0.0.1:8501
```

---

## 14. Run Docker With Alternate Ports

If ports are already used:

```bash
docker run -p 8001:8000 -p 8502:8501 shivamrajput130/fake-job-posting-detector:latest
```

Open:

```text
FastAPI Docs: http://127.0.0.1:8001/docs
Streamlit App: http://127.0.0.1:8502
```

---

## 15. Build Docker Image Locally

```bash
docker build -t fake-job-posting-detector:v1 .
```

Run local image:

```bash
docker run -p 8000:8000 -p 8501:8501 fake-job-posting-detector:v1
```

---

## 16. Common Commands

### Check Git status

```bash
git status
```

### Run training

```bash
uv run python train.py
```

### Run model comparison

```bash
uv run python -m src.model_comparison
```

### Run API

```bash
uv run uvicorn app.main:app --reload
```

### Run Streamlit

```bash
uv run streamlit run app/streamlit_app.py
```

### Run Docker image

```bash
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

---

## 17. Expected Project Outputs

After successful training and evaluation, the project should contain:

```text
models/fake_job_tfidf_logistic.pkl
artifacts/metrics.json
artifacts/model_comparison.json
artifacts/classification_report.txt
logs/
```

---

## 18. Troubleshooting

### Problem: Model file not found

Error may occur if:

```text
models/fake_job_tfidf_logistic.pkl
```

does not exist.

Solution:

```bash
uv run python train.py
```

---

### Problem: Port already allocated

Error:

```text
Bind for 0.0.0.0:8000 failed: port is already allocated
```

Solution 1:

```bash
docker ps
docker stop <CONTAINER_ID>
```

Solution 2:

```bash
docker run -p 8001:8000 -p 8502:8501 shivamrajput130/fake-job-posting-detector:latest
```

---

### Problem: Streamlit not opening

Check correct URL:

```text
http://127.0.0.1:8501
```

If Docker alternate port is used:

```text
http://127.0.0.1:8502
```

---

### Problem: FastAPI not opening

Check correct URL:

```text
http://127.0.0.1:8000/docs
```

If Docker alternate port is used:

```text
http://127.0.0.1:8001/docs
```

---

### Problem: Module not found

Make sure dependencies are installed:

```bash
uv sync
```

Or:

```bash
pip install -r requirements.txt
```

Then run using:

```bash
uv run python train.py
```

---

## 19. Recommended Demo Flow

For portfolio or interview demonstration:

```text
1. Show README.md
2. Show architecture diagram
3. Run Docker image
4. Open FastAPI docs
5. Test /health endpoint
6. Test /predict endpoint
7. Open Streamlit dashboard
8. Show prediction UI
9. Show model performance page
10. Show explainability page
11. Show MLflow experiments
```

---

## 20. Summary

This project can be used through local Python commands, FastAPI, Streamlit, MLflow, and Docker.

Recommended usage for reviewers:

```bash
docker pull shivamrajput130/fake-job-posting-detector:latest
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

Then open:

```text
http://127.0.0.1:8000/docs
http://127.0.0.1:8501
```
