# API Documentation

## Fake Job Posting Detector API

This document explains the FastAPI backend used in the Fake Job Posting Detector project.

The API provides real-time prediction for job postings and returns whether a job posting is likely to be genuine or fake.

---

## API Overview

The backend is built using FastAPI.

Main API file:

```text
app/main.py
```

Prediction logic is handled by:

```text
src/predictor.py
```

Saved model artifact:

```text
models/fake_job_tfidf_logistic.pkl
```

---

## Base URL

When running locally:

```text
http://127.0.0.1:8000
```

When running with Docker:

```text
http://127.0.0.1:8000
```

If alternate port is used:

```text
http://127.0.0.1:8001
```

---

## Swagger UI

FastAPI automatically provides interactive API documentation.

Open:

```text
http://127.0.0.1:8000/docs
```

If using alternate port:

```text
http://127.0.0.1:8001/docs
```

---

## Available Endpoints

```text
GET  /
GET  /health
POST /predict
```

---

## 1. Root Endpoint

### Endpoint

```http
GET /
```

### Purpose

Returns a basic API status message.

### Example Response

```json
{
  "message": "Fake Job Posting Detector API is running"
}
```

---

## 2. Health Check Endpoint

### Endpoint

```http
GET /health
```

### Purpose

Checks whether the API and model are available.

### Example Successful Response

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### Example Failure Response

```json
{
  "status": "unhealthy",
  "model_loaded": false,
  "error": "Model file not found"
}
```

This endpoint is useful for verifying whether the backend is ready before sending prediction requests.

---

## 3. Prediction Endpoint

### Endpoint

```http
POST /predict
```

### Purpose

Predicts whether a job posting is genuine or fake.

---

## Request Schema

The API accepts job posting fields in JSON format.

```json
{
  "title": "string",
  "location": "string",
  "department": "string",
  "salary_range": "string",
  "company_profile": "string",
  "description": "string",
  "requirements": "string",
  "benefits": "string",
  "employment_type": "string",
  "required_experience": "string",
  "required_education": "string",
  "industry": "string",
  "function": "string"
}
```

---

## Required Input Logic

The API does not force every field to be filled.

However, at least one meaningful field should be provided from:

```text
title
company_profile
description
requirements
benefits
```

If all important fields are empty, the API returns a `400 Bad Request` response.

This prevents unreliable predictions from completely empty input.

---

## Example Request: Fake Job Posting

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

### Example Response

```json
{
  "prediction": 1,
  "label": "Fake Job",
  "fraud_probability": 0.9977
}
```

---

## Example Request: Genuine Job Posting

```json
{
  "title": "Machine Learning Engineer",
  "location": "Bengaluru, India",
  "department": "Data Science",
  "salary_range": "1200000-1800000",
  "company_profile": "A technology company building AI products for enterprise customers.",
  "description": "We are looking for a Machine Learning Engineer to build and deploy production ML models.",
  "requirements": "Experience with Python, scikit-learn, model deployment, APIs, and cloud platforms.",
  "benefits": "Health insurance, paid leave, flexible work environment, learning budget.",
  "employment_type": "Full-time",
  "required_experience": "Mid-Senior level",
  "required_education": "Bachelor's Degree",
  "industry": "Information Technology",
  "function": "Engineering"
}
```

### Example Response

```json
{
  "prediction": 0,
  "label": "Genuine Job",
  "fraud_probability": 0.0345
}
```

---

## Example Empty Request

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

### Example Error Response

```json
{
  "detail": "Please provide at least one meaningful field such as title, company_profile, description, requirements, or benefits."
}
```

Status code:

```text
400 Bad Request
```

---

## Response Schema

Successful prediction response:

```json
{
  "prediction": 1,
  "label": "Fake Job",
  "fraud_probability": 0.9977
}
```

| Field               | Type    | Description                           |
| ------------------- | ------- | ------------------------------------- |
| `prediction`        | integer | `0` for genuine job, `1` for fake job |
| `label`             | string  | Human-readable prediction label       |
| `fraud_probability` | float   | Probability score for fake job class  |

---

## Prediction Label Mapping

```text
0 → Genuine Job
1 → Fake Job
```

---

## Fraud Probability Meaning

The `fraud_probability` value represents the model’s estimated probability that the job posting belongs to the fake/fraudulent class.

Example:

```text
fraud_probability = 0.85
```

This means the model estimates an 85% probability that the job posting is fraudulent.

---

## Running the API Locally

### Using uv

```bash
uv run uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

### Using pip environment

```bash
uvicorn app.main:app --reload
```

---

## Running API With Docker

```bash
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

Open API docs:

```text
http://127.0.0.1:8000/docs
```

If port `8000` is already used:

```bash
docker run -p 8001:8000 -p 8502:8501 shivamrajput130/fake-job-posting-detector:latest
```

Open:

```text
http://127.0.0.1:8001/docs
```

---

## Testing API With curl

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

### Prediction Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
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
         }'
```

---

## Testing API With Python Requests

```python
import requests

url = "http://127.0.0.1:8000/predict"

payload = {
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
    "function": "Administrative",
}

response = requests.post(url, json=payload)
print(response.status_code)
print(response.json())
```

---

## API Testing Summary

The API was tested using multiple manually designed examples:

```text
1. Clearly fake job posting
2. Clearly genuine job posting
3. Suspicious job posting
4. Ambiguous job posting
5. Empty input request
```

The API returned expected predictions and correctly handled empty input with a `400 Bad Request` response.

---

## Internal Prediction Flow

```text
POST /predict
    ↓
Pydantic request validation
    ↓
Empty input check
    ↓
Job fields converted to dictionary
    ↓
Predictor loads saved model
    ↓
Text fields are combined and cleaned
    ↓
TF-IDF vectorization
    ↓
Logistic Regression prediction
    ↓
Fraud probability calculated
    ↓
JSON response returned
```

---

## Error Handling

The API includes error handling for:

* Empty input
* Model loading failure
* Prediction-time exceptions
* Invalid request format

Common status codes:

| Status Code | Meaning                     |
| ----------- | --------------------------- |
| `200`       | Successful prediction       |
| `400`       | Invalid or empty user input |
| `500`       | Internal server/model error |

---

## Production Considerations

For production deployment, the API can be improved with:

* Authentication
* Rate limiting
* Request logging
* Prediction database storage
* Input schema versioning
* Model versioning
* Batch prediction endpoint
* Monitoring and drift detection
* CI/CD deployment pipeline

---

## Summary

The FastAPI backend provides a clean and reliable prediction interface for the Fake Job Posting Detector system.

It supports real-time job fraud prediction, health checks, automatic Swagger documentation, error handling, and Docker-based deployment.
