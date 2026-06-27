# Fake Job Posting Detector

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-blue)
![Docker](https://img.shields.io/badge/Docker-Deployment-blue)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-purple)

An end-to-end machine learning application that predicts whether a job posting is **genuine** or **fraudulent** using NLP, TF-IDF, Logistic Regression, FastAPI, Streamlit, MLflow, and Docker.

This project is built as a production-style ML system, not just a notebook experiment. It includes a modular training pipeline, model comparison, experiment tracking, API serving, dashboarding, explainability, Docker packaging, Docker Hub deployment, testing, and documentation.

---

## Links

- **GitHub Repository:** [github.com/shivamrajput-ds/fake-job-posting-detector](https://github.com/shivamrajput-ds/fake-job-posting-detector)
- **Watch Full Project Demo:** [YouTube Demo](https://youtu.be/8XKoZl_qvmU?si=RjnSMjYnEgT7aZ6y)
- **Dataset:** [Kaggle Fake Job Postings Dataset](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
- **Docker Hub:** [shivamrajput130/fake-job-posting-detector](https://hub.docker.com/repository/docker/shivamrajput130/fake-job-posting-detector)
- **Project Summary:** [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)
- **Interview Q&A:** [docs/INTERVIEW_QA.md](docs/INTERVIEW_QA.md)
- **API Documentation:** [API.md](API.md)
- **Model Card:** [MODEL_CARD.md](MODEL_CARD.md)
- **Experiment Report:** [EXPERIMENT.md](EXPERIMENT.md)
- **Docker Guide:** [Docker.md](Docker.md)
- **Testing Notes:** [Testing.md](Testing.md)
- **Usage Guide:** [USAGE.md](USAGE.md)

---

## Demo Video

A full project walkthrough is available here:

[Watch Fake Job Posting Detector Demo](https://youtu.be/8XKoZl_qvmU?si=RjnSMjYnEgT7aZ6y)

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Features Used](#features-used)
- [Architecture](#architecture)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Model Selection](#model-selection)
- [Final Model Performance](#final-model-performance)
- [Explainability](#explainability)
- [FastAPI Backend](#fastapi-backend)
- [Streamlit Dashboard](#streamlit-dashboard)
- [MLflow Experiment Tracking](#mlflow-experiment-tracking)
- [Docker Deployment](#docker-deployment)
- [Local Setup](#local-setup)
- [Project Structure](#project-structure)
- [Engineering Decisions](#engineering-decisions)
- [Testing](#testing)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Documentation Index](#documentation-index)

---

## Project Overview

Fake Job Posting Detector is an end-to-end NLP-based machine learning system that classifies job postings as either **Genuine Job** or **Fake Job**.

The model uses multiple job posting fields such as title, location, salary range, company profile, job description, requirements, benefits, employment type, required experience, education, industry, and function. These fields are combined into a single text feature and processed using TF-IDF vectorization.

The final model is served through:

- FastAPI backend
- Streamlit frontend
- Docker container
- Docker Hub image

---

## Problem Statement

Fake job postings can expose job seekers to scams, identity theft, misleading recruitment processes, and financial fraud. Manual review of every job post is difficult at scale.

The objective of this project is to build a machine learning system that can automatically detect suspicious or fraudulent job postings using textual and structured job information.

The model is designed to support screening decisions. It should not be treated as a final human-independent fraud judgment.

---

## Dataset

The project uses a fake job postings dataset with a binary target column.

| Item | Value |
|---|---|
| Source | [Kaggle Fake Job Postings Dataset](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) |
| Rows | 17,880 |
| Columns | 18 |
| Target column | `fraudulent` |
| Target values | `0 = Genuine Job`, `1 = Fake / Fraudulent Job` |
| Task | Binary classification |

The dataset is highly imbalanced because fraudulent job postings are much fewer than genuine job postings. Because of this, evaluation focuses on fraud-specific metrics such as fraud precision, fraud recall, fraud F1-score, and ROC-AUC instead of accuracy alone.

For local training and EDA, place the dataset at:

```text
data/raw/fake_job_postings.csv
```

---

## Features Used

The final model combines these fields into one text feature:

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

These fields were selected because fake job signals are not limited to the job description alone. Salary range, benefits, company profile, employment type, requirements, and function can also contain useful fraud indicators.

---

## Architecture

![Project Architecture](assets/architecture.png)

```text
Raw Dataset
    |
    v
Data Ingestion
    |
    v
Data Validation
    |
    v
Preprocessing
    |
    v
Feature Engineering
    |
    v
TF-IDF Vectorization
    |
    v
Model Comparison
    |
    v
Final Logistic Regression Model
    |
    v
Model Evaluation + MLflow Tracking
    |
    v
Saved Model Artifact
    |
    v
FastAPI + Streamlit + Docker
```

The system has four major layers:

1. Data and training pipeline
2. Experiment tracking
3. Application serving
4. User interface and deployment

---

## Demo Screenshots

### Prediction UI

![Prediction UI](assets/prediction_ui.png)

### About Project Page

![About Project](assets/about_project.png)

### FastAPI Swagger Documentation

![FastAPI Docs](assets/fastapi_docs.png)

### FastAPI Prediction Response

![FastAPI Prediction](assets/fastapi_prediction.png)

### Exploratory Data Analysis Dashboard

![EDA Dashboard](assets/eda_dashboard.png)

### Model Performance Dashboard

![Model Performance](assets/model_performance.png)

### Model Comparison

![Model Comparison](assets/model_comparsion.png)

### Global Explainability

![Global Explainability](assets/global_explainability.png)

### Local Prediction Explanation

![Local Explanation](assets/local_explanation.png)

### MLflow Experiment Tracking

![MLflow Experiments](assets/mlflow_experiments.png)

### Tests Passing

![Tests Passed](assets/tests_passed.png)

### GitHub Actions CI

![GitHub Actions CI](assets/github_actions_ci.png)

### Docker Runtime

![Docker Running](assets/docker_running.png)

### Docker Hub Repository

![Docker Hub Repository](assets/dockerhub_repo.png)

---

## Machine Learning Pipeline

```text
data/raw/fake_job_postings.csv
        |
        v
src/data_ingestion.py
        |
        v
src/data_validation.py
        |
        v
src/preprocessing.py
        |
        v
src/feature_engineering.py
        |
        v
src/model_trainer.py
        |
        v
src/model_evaluation.py
        |
        v
models/fake_job_tfidf_logistic.pkl
```

| Stage | Purpose |
|---|---|
| Data Ingestion | Loads raw CSV dataset |
| Data Validation | Checks required columns and target validity |
| Preprocessing | Handles missing values, duplicates, and target conversion |
| Feature Engineering | Creates combined text feature |
| Model Training | Trains TF-IDF + Logistic Regression pipeline |
| Model Evaluation | Saves metrics and logs MLflow experiment |
| Prediction | Loads saved model and serves predictions |

---

## Model Selection

Multiple models were compared using the same TF-IDF feature representation.

| Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LinearSVC | 0.9889 | 0.9783 | 0.7895 | 0.8738 | 0.9843 |
| Logistic Regression | 0.9866 | 0.8780 | 0.8421 | 0.8597 | 0.9898 |
| Multinomial Naive Bayes | 0.9645 | 1.0000 | 0.2690 | 0.4240 | 0.9066 |

Although LinearSVC achieved the highest fraud F1-score, Logistic Regression was selected for deployment because:

- It provides better fraud recall than LinearSVC.
- It supports native probability estimates through `predict_proba`.
- It achieved the strongest ROC-AUC among the compared deployable models.
- It is lightweight and fast for real-time inference.
- It provides interpretable coefficients for explainability.
- It works cleanly with FastAPI and Streamlit probability visualization.

---

## Final Model Performance

Final deployed model:

```text
TF-IDF Vectorizer + Logistic Regression
```

Final TF-IDF configuration:

```text
max_features = 70000
min_df = 2
max_df = 0.95
ngram_range = (1, 2)
stop_words = "english"
```

Final Logistic Regression configuration:

```text
C = 5.0
solver = "liblinear"
class_weight = "balanced"
max_iter = 1000
random_state = 42
```

Final modular pipeline result:

| Metric | Value |
|---|---:|
| Accuracy | 0.99 |
| Fraud Precision | 0.88 |
| Fraud Recall | 0.84 |
| Fraud F1-score | 0.86 |
| ROC-AUC | 0.99 |

The model performs strongly on the minority fraud class while keeping false positives controlled.

---

## Explainability

The project includes two levels of explainability.

### Global Explainability

Global explainability uses Logistic Regression coefficients to identify words and phrases that generally push predictions toward fake or genuine jobs.

- Positive coefficients indicate fake job indicators.
- Negative coefficients indicate genuine job indicators.

### Local Prediction Explanation

Local explanation explains a single prediction using each term's contribution:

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

- Prediction UI
- EDA Insights
- Model Performance
- Model Comparison
- Global Explainability
- Local Prediction Explanation
- About Project page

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

- TF-IDF parameters
- Logistic Regression parameters
- Accuracy
- Fraud Precision
- Fraud Recall
- Fraud F1-score
- ROC-AUC
- Confusion matrix
- Model artifacts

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

[shivamrajput130/fake-job-posting-detector](https://hub.docker.com/repository/docker/shivamrajput130/fake-job-posting-detector)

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
git clone https://github.com/shivamrajput-ds/fake-job-posting-detector.git
cd fake-job-posting-detector
```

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
├── .github/
│   └── workflows/
├── .streamlit/
│   └── config.toml
├── app/
│   ├── main.py
│   ├── streamlit_app.py
│   └── pages/
├── artifacts/
│   ├── metrics.json
│   ├── model_comparison.json
│   └── classification_report.txt
├── assets/
│   ├── architecture.png
│   ├── prediction_ui.png
│   ├── about_project.png
│   ├── fastapi_docs.png
│   ├── fastapi_prediction.png
│   ├── eda_dashboard.png
│   ├── model_performance.png
│   ├── model_comparsion.png
│   ├── global_explainability.png
│   ├── local_explanation.png
│   ├── mlflow_experiments.png
│   ├── tests_passed.png
│   ├── github_actions_ci.png
│   ├── docker_running.png
│   └── dockerhub_repo.png
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   └── INTERVIEW_QA.md
├── logs/
├── models/
│   └── fake_job_tfidf_logistic.pkl
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── src/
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
├── tests/
├── API.md
├── Docker.md
├── Dockerfile
├── EXPERIMENT.md
├── MODEL_CARD.md
├── PROJECT_SUMMARY.md
├── Testing.md
├── USAGE.md
├── architecture.md
├── config.yaml
├── pyproject.toml
├── requirements.txt
├── start.sh
├── train.py
└── README.md
```

---

## Configuration

The project uses `config.yaml` for centralized configuration.

Main configurable items include:

- Raw dataset path
- Processed dataset path
- Model artifact path
- Metrics path
- Text columns
- Target column
- TF-IDF parameters
- Logistic Regression parameters
- MLflow tracking URI

This avoids hardcoding and makes the project easier to maintain.

---

## Engineering Decisions

### Why TF-IDF?

TF-IDF is fast, lightweight, interpretable, and effective for classical text classification. It works well with linear models and allows coefficient-based explainability.

### Why Logistic Regression?

Logistic Regression was selected because it provides a strong balance between fraud recall, probability scoring, interpretability, and deployment simplicity.

### Why Not BERT in This Version?

Transformer-based models such as BERT or DistilBERT were considered but not used in this version because they would increase:

- training cost
- inference latency
- Docker image size
- deployment complexity
- explainability complexity

For this version, a lightweight TF-IDF + Logistic Regression pipeline was selected to keep the system practical and deployment-friendly.

---

## Testing

The project includes testing for important workflows such as:

- Data validation
- Prediction pipeline
- FastAPI endpoint behavior
- Empty input handling
- Model artifact loading
- Docker runtime checks

The README also includes screenshots for local test results and GitHub Actions CI validation.

The FastAPI endpoint was also tested manually on:

- clearly fake job posting
- clearly genuine job posting
- suspicious job posting
- ambiguous job posting
- empty input request

---

## Limitations

- The model depends on fraud patterns learned from the training dataset.
- New scam patterns may require retraining.
- Performance may vary for unseen regions, industries, or languages.
- TF-IDF does not capture deep semantic meaning like transformer-based models.
- Probability scores should be interpreted carefully because they are model confidence scores, not guaranteed real-world fraud probabilities.
- The model should assist screening decisions, not replace human review completely.

---

## Future Improvements

- Add threshold tuning for different fraud-risk levels.
- Add batch prediction support.
- Add cloud deployment.
- Expand unit test coverage for edge cases.
- Add model monitoring and drift detection.
- Add database logging for predictions.
- Add model registry and version promotion.
- Experiment with DistilBERT or MiniLM.
- Add authentication for protected API access.

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF |
| Model | Logistic Regression |
| Experiment Tracking | MLflow |
| Backend | FastAPI |
| Frontend | Streamlit |
| Visualization | Plotly, Matplotlib, Seaborn |
| Packaging | Docker |
| Dependency Management | uv, pip |
| Deployment | Docker Hub |

---

## Documentation Index

| File | Purpose |
|---|---|
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | Short recruiter/interviewer overview |
| [docs/INTERVIEW_QA.md](docs/INTERVIEW_QA.md) | Interview preparation questions and answers |
| [API.md](API.md) | API endpoints and request/response examples |
| [Docker.md](Docker.md) | Docker build, run, and troubleshooting guide |
| [EXPERIMENT.md](EXPERIMENT.md) | Model experiments and comparison notes |
| [MODEL_CARD.md](MODEL_CARD.md) | Model details, intended use, metrics, and limitations |
| [Testing.md](Testing.md) | Testing strategy and validation notes |
| [USAGE.md](USAGE.md) | Local usage and prediction workflow |
| [architecture.md](architecture.md) | Architecture explanation |
| [LICENSE](LICENSE) | MIT License |

---

## Final Summary

This project demonstrates a complete machine learning workflow from raw data to deployed application.

It includes:

- modular ML pipeline design
- experiment tracking
- model comparison
- model explainability
- API serving
- dashboard development
- testing
- Dockerization
- Docker Hub deployment

The project is suitable for showcasing practical skills in machine learning engineering, NLP, backend API development, Streamlit dashboarding, and MLOps-style deployment.

---

## License

MIT License — see [LICENSE](LICENSE).
