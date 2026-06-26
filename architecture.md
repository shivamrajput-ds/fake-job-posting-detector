# Project Architecture

## Fake Job Posting Detector

This document explains the architecture of the Fake Job Posting Detector project. The system is designed as an end-to-end machine learning application with a modular training pipeline, experiment tracking, API serving, dashboard interface, explainability, and Docker-based deployment.

---

## High-Level Architecture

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
Logistic Regression Model
    ↓
Model Evaluation
    ↓
Saved Model Artifact
    ↓
FastAPI Backend
    ↓
Streamlit Dashboard
    ↓
Docker Deployment
```

The project follows a separation-of-concerns approach where data processing, model training, model evaluation, inference, API serving, and frontend dashboarding are handled by separate modules.

---

## Architecture Diagram

![Project Architecture](assets/architecture.png)

---

## Main System Layers

The system is divided into four major layers:

```text
1. Data and Training Pipeline
2. Experiment Tracking
3. Application Serving
4. User Interface and Deployment
```

---

## 1. Data and Training Pipeline

The training pipeline is responsible for loading the dataset, validating it, cleaning it, creating features, training the model, evaluating performance, and saving the final model artifact.

### Pipeline Flow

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

### Pipeline Components

| Component              | File                         | Responsibility                                                   |
| ---------------------- | ---------------------------- | ---------------------------------------------------------------- |
| Data Ingestion         | `src/data_ingestion.py`      | Loads the raw CSV dataset                                        |
| Data Validation        | `src/data_validation.py`     | Validates required columns, target column, and dataset integrity |
| Preprocessing          | `src/preprocessing.py`       | Removes duplicates, handles missing values, cleans text fields   |
| Feature Engineering    | `src/feature_engineering.py` | Combines selected text columns into `combined_text_v2`           |
| Model Training         | `src/model_trainer.py`       | Trains TF-IDF + Logistic Regression pipeline                     |
| Model Evaluation       | `src/model_evaluation.py`    | Calculates metrics and saves evaluation artifacts                |
| Pipeline Orchestration | `src/pipeline.py`            | Runs the complete training workflow                              |
| Entry Point            | `train.py`                   | Starts the full training pipeline                                |

---

## 2. Data Validation Layer

The validation layer ensures that the input dataset is usable before model training starts.

Validation checks include:

* Dataset file exists
* Dataset is not empty
* Required columns are present
* Target column exists
* Target column contains valid binary labels
* Text columns required for feature engineering are available

This prevents silent failures and makes the training pipeline more reliable.

---

## 3. Preprocessing Layer

The preprocessing layer prepares the raw job posting data for feature engineering.

Main operations:

* Remove duplicate rows
* Handle missing text values
* Clean whitespace
* Convert target column to integer format
* Save processed dataset to `data/processed/`

Input:

```text
data/raw/fake_job_postings.csv
```

Output:

```text
data/processed/processed_fake_jobs.csv
```

---

## 4. Feature Engineering Layer

The model uses multiple job posting fields instead of only using the job description.

Final text columns:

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

These columns are combined into a single feature:

```text
combined_text_v2
```

This design helps the model learn fraud signals from multiple parts of the job posting.

---

## 5. Model Training Layer

The final model is a Scikit-learn pipeline:

```text
TF-IDF Vectorizer → Logistic Regression
```

### TF-IDF Configuration

```text
max_features: 70000
min_df: 2
max_df: 0.95
ngram_range: (1, 2)
stop_words: english
```

### Logistic Regression Configuration

```text
C: 5.0
solver: liblinear
class_weight: balanced
max_iter: 1000
random_state: 42
```

Class balancing is used because the dataset is highly imbalanced and fake job postings are much fewer than genuine job postings.

---

## 6. Model Evaluation Layer

The evaluation layer measures the final model using fraud-focused metrics.

Tracked metrics:

* Accuracy
* Fraud Precision
* Fraud Recall
* Fraud F1-score
* ROC-AUC
* Confusion Matrix
* Classification Report

Evaluation artifacts are saved inside:

```text
artifacts/
```

Main artifacts:

```text
artifacts/metrics.json
artifacts/model_comparison.json
artifacts/classification_report.txt
```

---

## 7. Experiment Tracking Layer

MLflow is used to track experiments and compare model runs.

### MLflow Tracks

* Model parameters
* TF-IDF parameters
* Logistic Regression parameters
* Accuracy
* Fraud Precision
* Fraud Recall
* Fraud F1-score
* ROC-AUC
* Model artifacts

### MLflow Role in Architecture

```text
Training Pipeline
        ↓
MLflow Tracking
        ↓
Experiment Comparison
        ↓
Model Selection
```

This helps compare different models and configurations in a structured way.

---

## 8. Model Comparison Layer

The project compares three models:

```text
1. Logistic Regression
2. LinearSVC
3. Multinomial Naive Bayes
```

Comparison metrics:

| Model                   | Accuracy | Fraud Precision | Fraud Recall | Fraud F1-score | ROC-AUC |
| ----------------------- | -------: | --------------: | -----------: | -------------: | ------: |
| LinearSVC               |   0.9889 |          0.9783 |       0.7895 |         0.8738 |  0.9843 |
| Logistic Regression     |   0.9866 |          0.8780 |       0.8421 |         0.8597 |  0.9898 |
| Multinomial Naive Bayes |   0.9645 |          1.0000 |       0.2690 |         0.4240 |  0.9066 |

Logistic Regression was selected for deployment because it provides a strong balance of fraud recall, probability scoring, interpretability, and deployment simplicity.

---

## 9. Model Artifact Layer

After training, the final model pipeline is saved as:

```text
models/fake_job_tfidf_logistic.pkl
```

This artifact contains:

```text
TF-IDF Vectorizer
Logistic Regression Classifier
```

The saved artifact is used by both FastAPI and Streamlit for inference.

---

## 10. Inference Layer

Inference is handled by:

```text
src/predictor.py
```

Responsibilities:

* Load saved model artifact
* Clean and combine input text
* Validate empty input
* Generate prediction
* Generate fraud probability
* Return prediction label

Inference flow:

```text
User Input
    ↓
Input Cleaning
    ↓
Combined Text
    ↓
Saved TF-IDF + Logistic Regression Pipeline
    ↓
Prediction
    ↓
Fraud Probability
```

---

## 11. FastAPI Serving Layer

FastAPI provides the backend API for real-time prediction.

Main file:

```text
app/main.py
```

API endpoints:

```text
GET  /
GET  /health
POST /predict
```

### Prediction Endpoint Flow

```text
POST /predict
    ↓
Request Validation
    ↓
Predictor Class
    ↓
Saved Model
    ↓
Prediction Response
```

Example response:

```json
{
  "prediction": 1,
  "label": "Fake Job",
  "fraud_probability": 0.9977
}
```

The API also handles empty input safely and returns `400 Bad Request` instead of giving unreliable predictions.

---

## 12. Streamlit Dashboard Layer

Streamlit provides the user-facing dashboard.

Main file:

```text
app/streamlit_app.py
```

Dashboard pages:

```text
Prediction UI
EDA Insights
Model Performance
Model Explainability
Local Explanation
About Project
```

The dashboard allows users to:

* Enter job posting details
* Get fake/genuine prediction
* View fraud probability
* Explore EDA insights
* Review model performance
* Understand global model behavior
* Explain individual predictions

---

## 13. Explainability Layer

The project includes both global and local explainability.

### Global Explainability

Uses Logistic Regression coefficients to show terms that generally push predictions toward:

```text
Fake Job
Genuine Job
```

### Local Explainability

For a single prediction, the contribution of each term is calculated as:

```text
contribution = TF-IDF value × Logistic Regression coefficient
```

This helps explain why a specific job posting was classified as fake or genuine.

---

## 14. Docker Deployment Layer

Docker is used to package the complete application.

Docker files:

```text
Dockerfile
.dockerignore
start.sh
requirements.txt
```

The Docker container starts both services:

```text
FastAPI Backend  → Port 8000
Streamlit App    → Port 8501
```

Run container:

```bash
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

---

## 15. Docker Hub Deployment

The final image is published on Docker Hub:

```text
shivamrajput130/fake-job-posting-detector:latest
```

Docker Hub repository:

```text
https://hub.docker.com/repository/docker/shivamrajput130/fake-job-posting-detector
```

This allows anyone to pull and run the project without manually setting up the environment.

---

## 16. Configuration Management

The project uses:

```text
config.yaml
```

Configuration includes:

* Raw data path
* Processed data path
* Model path
* Metrics path
* Target column
* Text columns
* TF-IDF parameters
* Logistic Regression parameters
* MLflow tracking URI

This avoids hardcoded values and improves maintainability.

---

## 17. Logging and Error Handling

The project includes dedicated logging and custom exception handling.

Files:

```text
src/logger.py
src/exception.py
```

Logging helps track:

* Pipeline execution
* Data loading
* Validation status
* Model training progress
* Model evaluation results
* Prediction flow
* Runtime errors

Custom exceptions make debugging easier by adding file name, line number, and error context.

---

## 18. Final Deployment Architecture

```text
User
 │
 ▼
Streamlit Dashboard
 │
 ▼
FastAPI Backend
 │
 ▼
Predictor Module
 │
 ▼
Saved ML Pipeline
 │
 ▼
TF-IDF Vectorizer
 │
 ▼
Logistic Regression Classifier
 │
 ▼
Prediction + Fraud Probability
```

Docker deployment:

```text
Docker Image
    ├── FastAPI on port 8000
    ├── Streamlit on port 8501
    ├── Saved model artifact
    ├── Source code
    ├── Config files
    └── Required dependencies
```

---

## 19. Design Principles

This project follows these design principles:

* Modular code structure
* Separation of training and inference logic
* Config-driven pipeline
* Reusable model artifact
* API-first serving
* Dashboard for non-technical users
* Experiment tracking
* Explainable predictions
* Dockerized deployment
* Reproducible environment

---

## 20. Summary

The Fake Job Posting Detector architecture is designed to demonstrate practical ML engineering skills.

It covers:

* Data processing
* NLP feature engineering
* Model training
* Model evaluation
* Model comparison
* Experiment tracking
* Explainability
* API serving
* Frontend dashboard
* Docker deployment
* Docker Hub publishing

This makes the project suitable for portfolio, internship, and machine learning engineering demonstrations.
