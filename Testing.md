# Testing Guide

## Fake Job Posting Detector

This document explains how the Fake Job Posting Detector project can be tested at different levels.

Testing is important because this project includes multiple components:

```text
Training Pipeline
Model Artifact
FastAPI Backend
Streamlit Dashboard
Docker Container
Docker Hub Image
```

---

## Testing Scope

The project can be tested in the following areas:

```text
1. Training pipeline test
2. Model artifact test
3. Predictor test
4. FastAPI endpoint test
5. Streamlit dashboard test
6. Docker container test
7. Docker Hub image test
```

---

## 1. Training Pipeline Test

Run the full training pipeline:

```bash
uv run python train.py
```

Expected behavior:

```text
Data ingestion should complete
Data validation should pass
Preprocessing should complete
Feature engineering should complete
Model training should complete
Model evaluation should complete
Model artifact should be saved
Metrics should be saved
```

Expected output files:

```text
models/fake_job_tfidf_logistic.pkl
artifacts/metrics.json
artifacts/classification_report.txt
```

---

## 2. Model Comparison Test

Run:

```bash
uv run python -m src.model_comparison
```

Expected output:

```text
artifacts/model_comparison.json
```

Expected models compared:

```text
Logistic Regression
LinearSVC
Multinomial Naive Bayes
```

The comparison should include:

```text
Accuracy
Fraud Precision
Fraud Recall
Fraud F1-score
ROC-AUC
Confusion Matrix
```

---

## 3. Predictor Test

Run:

```bash
uv run python -m src.predictor
```

Expected behavior:

```text
Model should load successfully
Sample prediction should be generated
Fraud probability should be returned
No model loading error should occur
```

Expected response format:

```json
{
  "prediction": 1,
  "label": "Fake Job",
  "fraud_probability": 0.9977
}
```

---

## 4. FastAPI Health Check Test

Start FastAPI:

```bash
uv run uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

---

## 5. FastAPI Swagger Test

Open:

```text
http://127.0.0.1:8000/docs
```

Expected endpoints:

```text
GET  /
GET  /health
POST /predict
```

The Swagger page should load without errors.

---

## 6. FastAPI Prediction Test

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

Steps:

```text
1. Open POST /predict
2. Click Try it out
3. Paste test JSON
4. Click Execute
5. Verify response
```

Example fake job request:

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

Expected response:

```json
{
  "prediction": 1,
  "label": "Fake Job",
  "fraud_probability": 0.9977
}
```

---

## 7. Empty Input Test

Request:

```json
{
  "title": "",
  "location": "",
  "department": "",
  "salary_range": "",
  "company_profile": "",
  "description": "",
  "requirements": "",
  "benefits": "",
  "employment_type": "",
  "required_experience": "",
  "required_education": "",
  "industry": "",
  "function": ""
}
```

Expected response:

```json
{
  "detail": "Please provide at least one meaningful field such as title, company_profile, description, requirements, or benefits."
}
```

Expected status code:

```text
400 Bad Request
```

This confirms that the API does not generate unreliable predictions for empty input.

---

## 8. Manual API Test Cases

The API was tested on manually designed examples covering:

```text
1. Clearly fake job posting
2. Clearly genuine job posting
3. Suspicious job posting
4. Ambiguous job posting
5. Empty input request
```

Expected behavior:

```text
Fake job examples should produce high fraud probability
Genuine job examples should produce low fraud probability
Ambiguous examples should produce moderate/low probability
Empty input should return 400 Bad Request
```

---

## 9. Streamlit Dashboard Test

Start Streamlit:

```bash
uv run streamlit run app/streamlit_app.py
```

Open:

```text
http://127.0.0.1:8501
```

Test these pages:

```text
Prediction UI
EDA Insights
Model Performance
Model Explainability
Local Explanation
About Project
```

Expected behavior:

```text
Dashboard should load successfully
Prediction form should work
Fraud probability should be displayed
EDA charts should render
Model metrics should load
Explainability pages should show model indicators
No missing file error should occur
```

---

## 10. MLflow UI Test

Run:

```bash
uv run mlflow ui
```

Open:

```text
http://127.0.0.1:5000
```

Expected behavior:

```text
MLflow UI should open
Experiment runs should be visible
Metrics should be logged
Parameters should be visible
```

Tracked metrics should include:

```text
Accuracy
Fraud Precision
Fraud Recall
Fraud F1-score
ROC-AUC
```

---

## 11. Docker Build Test

Build image locally:

```bash
docker build -t fake-job-posting-detector:v1 .
```

Expected behavior:

```text
Docker build should complete successfully
No dependency installation error
No missing file error
Image should be created locally
```

Check image:

```bash
docker images
```

---

## 12. Docker Run Test

Run local image:

```bash
docker run -p 8000:8000 -p 8501:8501 fake-job-posting-detector:v1
```

Expected logs:

```text
Starting Fake Job Posting Detector...
Starting FastAPI backend on port 8000...
Starting Streamlit frontend on port 8501...
```

Open:

```text
FastAPI Docs: http://127.0.0.1:8000/docs
Streamlit App: http://127.0.0.1:8501
```

---

## 13. Docker Port Conflict Test

If port conflict occurs:

```text
Bind for 0.0.0.0:8000 failed: port is already allocated
```

Use alternate ports:

```bash
docker run -p 8001:8000 -p 8502:8501 fake-job-posting-detector:v1
```

Open:

```text
FastAPI Docs: http://127.0.0.1:8001/docs
Streamlit App: http://127.0.0.1:8502
```

---

## 14. Docker Hub Image Test

Pull image from Docker Hub:

```bash
docker pull shivamrajput130/fake-job-posting-detector:latest
```

Run image:

```bash
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

Expected behavior:

```text
Image should pull successfully
Container should start
FastAPI should open
Streamlit should open
Prediction should work
```

---

## 15. Final Testing Checklist

Before final GitHub release, verify:

```text
Training pipeline runs successfully
Model file exists
Metrics file exists
Model comparison file exists
FastAPI /health works
FastAPI /predict works
Empty input returns 400
Streamlit dashboard works
MLflow experiments visible
Docker image builds
Docker image runs
Docker Hub image pulls successfully
Docker Hub image runs successfully
README images load correctly
```

---

## 16. Test Evidence Screenshots

Recommended screenshots for proof:

```text
assets/fastapi_docs.png
assets/fastapi_prediction.png
assets/prediction_ui.png
assets/model_performance.png
assets/model_comparison.png
assets/global_explainability.png
assets/local_explanation.png
assets/mlflow_experiments.png
assets/docker_running.png
assets/dockerhub_repo.png
```

---

## Summary

The Fake Job Posting Detector was tested across model training, inference, API serving, Streamlit dashboarding, MLflow tracking, Docker runtime, and Docker Hub deployment.

This ensures the project is not limited to notebook experimentation and works as a complete deployable ML application.
