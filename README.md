# Fake Job Posting Detector

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge\&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=for-the-badge\&logo=scikitlearn)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge\&logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b?style=for-the-badge\&logo=streamlit)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194e2?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ed?style=for-the-badge\&logo=docker)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-purple?style=for-the-badge)

</div>

An end-to-end machine learning application that predicts whether a job posting is **genuine** or **fraudulent** using NLP, TF-IDF, Logistic Regression, FastAPI, Streamlit, MLflow, and Docker.

This project is built as a **production-style ML system**, not just a notebook experiment. It includes modular pipeline design, model comparison, experiment tracking, API serving, dashboarding, explainability, Docker packaging, and Docker Hub deployment.

---

## Table of Contents

* [Project Overview](#project-overview)
* [Problem Statement](#problem-statement)
* [Project Architecture](#project-architecture)
* [Demo Screenshots](#demo-screenshots)
* [Dataset](#dataset)
* [Features Used](#features-used)
* [Machine Learning Pipeline](#machine-learning-pipeline)
* [Model Selection](#model-selection)
* [Final Model Performance](#final-model-performance)
* [Explainability](#explainability)
* [FastAPI Backend](#fastapi-backend)
* [Streamlit Dashboard](#streamlit-dashboard)
* [MLflow Experiment Tracking](#mlflow-experiment-tracking)
* [Docker Deployment](#docker-deployment)
* [Local Setup](#local-setup)
* [Project Structure](#project-structure)
* [Engineering Decisions](#engineering-decisions)
* [Limitations](#limitations)
* [Future Improvements](#future-improvements)
* [Tech Stack](#tech-stack)

---

## Project Overview

Fake Job Posting Detector is an end-to-end NLP-based machine learning system that classifies job postings as either genuine or fake.

The application uses multiple job posting fields such as title, location, salary range, company profile, job description, requirements, benefits, employment type, required experience, education, industry, and function. These fields are combined into a single text feature and processed using TF-IDF vectorization.

The final prediction is served through:

* FastAPI backend
* Streamlit frontend
* Docker container
* Docker Hub image

---

## Problem Statement

Fake job postings can expose job seekers to scams, identity theft, payment fraud, and misleading recruitment processes. Manual review of every job post is difficult at scale.

The objective of this project is to build a machine learning system that can automatically detect suspicious or fraudulent job postings using textual and structured job information.

---

## Project Architecture

![Project Architecture](assets/architecture.png)

The system has four major layers:

1. Data and training pipeline
2. Experiment tracking
3. Application serving
4. User interface and deployment

```text
Raw Dataset
    ↓
Data Ingestion
    ↓
Data Validation
    ↓
Preprocessing
    ↓
Feature Engineering
    ↓
TF-IDF Vectorization
    ↓
Logistic Regression
    ↓
Model Evaluation
    ↓
Saved Model
    ↓
FastAPI + Streamlit + Docker
```

---

## Demo Screenshots

### Streamlit Prediction UI

![Prediction UI](assets/prediction_ui.png)

### FastAPI Swagger Documentation

![FastAPI Docs](assets/fastapi_docs.png)

### FastAPI Prediction Response

![FastAPI Prediction](assets/fastapi_prediction.png)

### Exploratory Data Analysis Dashboard

![EDA Dashboard](assets/eda_dashboard.png)

### Model Performance Dashboard

![Model Performance](assets/model_performance.png)

### Model Comparison

![Model Comparison](assets/model_comparison.png)

### Global Explainability

![Global Explainability](assets/global_explainability.png)

### Local Prediction Explanation

![Local Explanation](assets/local_explanation.png)

### About Project Page

![About Project](assets/about_project.png)

### MLflow Experiment Tracking

![MLflow Experiments](assets/mlflow_experiments.png)

### Docker Runtime

![Docker Running](assets/docker_running.png)

### Docker Hub Repository

![Docker Hub Repository](assets/dockerhub_repo.png)

---

## Dataset

The project uses a fake job postings dataset containing job details and a binary target column.

Target column:

```text
fraudulent
```

Target meaning:

```text
0 = Genuine Job
1 = Fake / Fraudulent Job
```

Dataset summary:

```text
Rows: 17,880
Columns: 18
Task: Binary Classification
```

The dataset is highly imbalanced because fraudulent job postings are much fewer than genuine job postings. Because of this, evaluation focuses on fraud-specific metrics rather than accuracy alone.

For local training and EDA, place the dataset at:

```text
data/raw/fake_job_postings.csv
```

---

## Features Used

The final model combines the following text-based fields into one feature:

```python
text_cols = [
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]
```

These fields were selected because fraud patterns are not limited to the job description alone. Salary range, company profile, benefits, required experience, employment type, industry, and function can all contain useful fraud indicators.

---

## Machine Learning Pipeline

The project follows a modular ML pipeline.

```text
data/raw/fake_job_postings.csv
        │
        ▼
src/data_ingestion.py
        │
        ▼
src/data_validation.py
        │
        ▼
src/preprocessing.py
        │
        ▼
src/feature_engineering.py
        │
        ▼
src/model_trainer.py
        │
        ▼
src/model_evaluation.py
        │
        ▼
models/fake_job_tfidf_logistic.pkl
```

Pipeline stages:

| Stage               | Description                                               |
| ------------------- | --------------------------------------------------------- |
| Data Ingestion      | Loads raw CSV dataset                                     |
| Data Validation     | Checks required columns and target validity               |
| Preprocessing       | Handles missing values, duplicates, and target conversion |
| Feature Engineering | Creates combined text feature                             |
| Model Training      | Trains TF-IDF + Logistic Regression pipeline              |
| Model Evaluation    | Saves metrics and logs MLflow experiment                  |
| Prediction          | Loads saved model and serves predictions                  |

---

## Model Selection

Multiple models were compared using the same TF-IDF feature representation.

| Model                   | Accuracy | Fraud Precision | Fraud Recall | Fraud F1-score | ROC-AUC |
| ----------------------- | -------: | --------------: | -----------: | -------------: | ------: |
| LinearSVC               |   0.9889 |          0.9783 |       0.7895 |         0.8738 |  0.9843 |
| Logistic Regression     |   0.9866 |          0.8780 |       0.8421 |         0.8597 |  0.9898 |
| Multinomial Naive Bayes |   0.9645 |          1.0000 |       0.2690 |         0.4240 |  0.9066 |

Although LinearSVC achieved the highest Fraud F1-score, Logistic Regression was selected for deployment because:

* It provides better fraud recall than LinearSVC.
* It supports native probability estimates through `predict_proba`.
* It achieved the strongest ROC-AUC among the compared deployable models.
* It is lightweight and fast for real-time inference.
* It provides interpretable coefficients for explainability.
* It works cleanly with FastAPI and Streamlit probability visualization.

---

## Final Model Performance

Final deployed model:

```text
TF-IDF Vectorizer + Logistic Regression
```

Final TF-IDF configuration:

```python
max_features = 70000
min_df = 2
max_df = 0.95
ngram_range = (1, 2)
stop_words = "english"
```

Final Logistic Regression configuration:

```python
C = 5.0
solver = "liblinear"
class_weight = "balanced"
max_iter = 1000
random_state = 42
```

Final modular pipeline result:

```text
Accuracy: 0.99
Fraud Precision: 0.88
Fraud Recall: 0.84
Fraud F1-score: 0.86
ROC-AUC: 0.99
```

The model performs strongly on the minority fraud class while keeping false positives controlled.

---

## Explainability

The project includes two levels of explainability.

### Global Explainability

Global explainability uses Logistic Regression coefficients to identify words and phrases that generally push predictions toward fake or genuine jobs.

* Positive coefficients indicate fake job indicators.
* Negative coefficients indicate genuine job indicators.

### Local Explanation

Local explanation explains a single prediction using each term’s contribution:

```text
contribution = TF-IDF value × Logistic Regression coefficient
```

This allows the dashboard to show which terms pushed an individual prediction toward Fake Job or Genuine Job.

---

## FastAPI Backend

FastAPI is used as the backend prediction service.

### API Endpoints

```text
GET  /
GET  /health
POST /predict
```

### Example Request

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

The API also handles empty input safely by returning a proper `400 Bad Request` response instead of producing a random prediction.

---

## Streamlit Dashboard

The Streamlit dashboard includes:

* Prediction UI
* EDA Insights
* Model Performance
* Model Comparison
* Global Explainability
* Local Prediction Explanation
* About Project page

Run locally:

```bash
streamlit run app/streamlit_app.py
```

Open:

```text
http://127.0.0.1:8501
```

---

## MLflow Experiment Tracking

MLflow was used to track model experiments and compare different configurations.

Tracked items include:

* TF-IDF parameters
* Logistic Regression parameters
* Accuracy
* Fraud Precision
* Fraud Recall
* Fraud F1-score
* ROC-AUC
* Confusion matrix
* Model artifacts

Run MLflow UI:

```bash
mlflow ui
```

Open:

```text
http://127.0.0.1:5000
```

---

## Docker Deployment

Docker image is available on Docker Hub:

[Docker Hub Repository](https://hub.docker.com/repository/docker/shivamrajput130/fake-job-posting-detector)

### Pull Image

```bash
docker pull shivamrajput130/fake-job-posting-detector:latest
```

### Run Container

```bash
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

Open:

```text
FastAPI Docs: http://127.0.0.1:8000/docs
Streamlit App: http://127.0.0.1:8501
```

If ports are already in use:

```bash
docker run -p 8001:8000 -p 8502:8501 shivamrajput130/fake-job-posting-detector:latest
```

Open:

```text
FastAPI Docs: http://127.0.0.1:8001/docs
Streamlit App: http://127.0.0.1:8502
```

---

## Local Setup

### 1. Clone Repository

```bash
git clone <your-github-repo-url>
cd fake-job-posting-detector
```

Replace `<your-github-repo-url>` with your actual GitHub repository URL.

### 2. Create Environment Using uv

```bash
uv sync
```

### 3. Train Model

```bash
uv run python train.py
```

### 4. Run FastAPI

```bash
uv run uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

### 5. Run Streamlit

```bash
uv run streamlit run app/streamlit_app.py
```

Open:

```text
http://127.0.0.1:8501
```

---

## Alternative Setup With pip

Create virtual environment:

```bash
python -m venv .venv
```

Activate environment on Windows:

```bash
.venv\Scripts\activate
```

Activate environment on Git Bash:

```bash
source .venv/Scripts/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run training:

```bash
python train.py
```

Run API:

```bash
uvicorn app.main:app --reload
```

Run Streamlit:

```bash
streamlit run app/streamlit_app.py
```

---

## Project Structure

```text
fake-job-posting-detector/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── streamlit_app.py
│   └── pages/
│       ├── 1_EDA_Insights.py
│       ├── 2_Model_Performance.py
│       ├── 3_Model_Explainability.py
│       ├── 4_Local_Explanation.py
│       └── 5_About_Project.py
├── assets/
│   ├── architecture.png
│   ├── prediction_ui.png
│   ├── fastapi_docs.png
│   ├── fastapi_prediction.png
│   ├── eda_dashboard.png
│   ├── model_performance.png
│   ├── model_comparison.png
│   ├── global_explainability.png
│   ├── local_explanation.png
│   ├── about_project.png
│   ├── docker_running.png
│   ├── dockerhub_repo.png
│   └── mlflow_experiments.png
├── artifacts/
│   ├── metrics.json
│   ├── model_comparison.json
│   └── classification_report.txt
├── data/
│   ├── raw/
│   │   └── fake_job_postings.csv
│   └── processed/
│       └── processed_fake_jobs.csv
├── logs/
├── models/
│   └── fake_job_tfidf_logistic.pkl
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── src/
│   ├── __init__.py
│   ├── logger.py
│   ├── exception.py
│   ├── config_loader.py
│   ├── utils.py
│   ├── data_ingestion.py
│   ├── data_validation.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_trainer.py
│   ├── model_evaluation.py
│   ├── model_comparison.py
│   ├── mlflow_tuning.py
│   ├── pipeline.py
│   └── predictor.py
├── .streamlit/
│   └── config.toml
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── pyproject.toml
├── uv.lock
├── config.yaml
├── start.sh
├── train.py
└── README.md
```

---

## Configuration

The project uses `config.yaml` for centralized configuration.

Main configurable items include:

* Raw dataset path
* Processed dataset path
* Model artifact path
* Metrics path
* Text columns
* Target column
* TF-IDF parameters
* Logistic Regression parameters
* MLflow tracking URI

This avoids hardcoding and makes the project easier to maintain.

---

## Engineering Decisions

### Why TF-IDF?

TF-IDF is fast, lightweight, interpretable, and effective for classical text classification. It works well with linear models and allows coefficient-based explainability.

### Why Logistic Regression?

Logistic Regression was selected because it provides a strong balance between performance, recall, probability scoring, interpretability, and deployment simplicity.

### Why Not BERT in This Version?

Transformer-based models such as BERT or DistilBERT were considered but not used in this version because they would increase:

* training cost
* inference latency
* Docker image size
* deployment complexity
* explainability complexity

For this version, a lightweight TF-IDF + Logistic Regression pipeline was selected to keep the system practical and deployment-friendly.

---

## API Testing

The FastAPI endpoint was tested on manually designed examples covering:

* Clearly fake job posting
* Clearly genuine job posting
* Suspicious job posting
* Ambiguous job posting
* Empty input request

The API returned expected predictions and correctly returned `400 Bad Request` for empty input.

---

## Limitations

* The model depends on fraud patterns learned from the training dataset.
* New scam patterns may require retraining.
* Performance may vary for unseen regions, industries, or languages.
* TF-IDF does not capture deep semantic meaning like transformer-based models.
* The model should assist screening decisions, not replace human review completely.

---

## Future Improvements

* Add threshold tuning for different fraud-risk levels
* Add batch prediction support
* Add cloud deployment
* Add CI/CD pipeline
* Add unit tests
* Add model monitoring and drift detection
* Add database logging for predictions
* Add model registry and version promotion
* Experiment with DistilBERT or MiniLM
* Add authentication for protected API access

---

## Tech Stack

| Category              | Tools                       |
| --------------------- | --------------------------- |
| Language              | Python                      |
| Data Processing       | Pandas, NumPy               |
| Machine Learning      | Scikit-learn                |
| NLP                   | TF-IDF                      |
| Model                 | Logistic Regression         |
| Experiment Tracking   | MLflow                      |
| Backend               | FastAPI                     |
| Frontend              | Streamlit                   |
| Visualization         | Plotly, Matplotlib, Seaborn |
| Packaging             | Docker                      |
| Dependency Management | uv, pip                     |
| Deployment            | Docker Hub                  |

---

## Repository Links

* Docker Hub: [fake-job-posting-detector](https://hub.docker.com/repository/docker/shivamrajput130/fake-job-posting-detector)

---

## Final Summary

This project demonstrates a complete machine learning workflow from raw data to deployed application.

It includes:

* modular ML pipeline design
* experiment tracking
* model comparison
* model explainability
* API serving
* dashboard development
* Dockerization
* Docker Hub deployment

The project is suitable for showcasing practical skills in machine learning engineering, NLP, backend API development, Streamlit dashboarding, and MLOps-style deployment.
