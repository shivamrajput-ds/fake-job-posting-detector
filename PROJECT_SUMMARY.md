# Fake Job Posting Detector — Project Summary

## 1. Project Overview

**Fake Job Posting Detector** is an end-to-end NLP machine learning application that predicts whether a job posting is genuine or fraudulent.

The project uses job posting text and metadata, converts them into TF-IDF features, trains multiple classical ML models, selects a deployable final model, and serves predictions through FastAPI, Streamlit, Docker, and Docker Hub.

This is a production-style portfolio project, not only a notebook experiment.

Demo Video: [Watch on YouTube](https://youtu.be/8XKoZl_qvmU?si=RjnSMjYnEgT7aZ6y)

---

## 2. Problem Statement

Fake job postings can harm job seekers through scams, misleading recruitment, identity theft, and payment fraud.

Manual review of every job posting is difficult at scale. The goal of this project is to build a machine learning system that can flag suspicious postings and support screening decisions.

The model is designed as an assistive tool. It should not replace human review in real hiring or fraud investigation workflows.

---

## 3. Dataset

| Item | Details |
|---|---|
| Rows | 17,880 |
| Columns | 18 |
| Target | `fraudulent` |
| Target values | `0 = Genuine`, `1 = Fake / Fraudulent` |
| Task | Binary classification |
| Challenge | Class imbalance |

Fraudulent jobs are much fewer than genuine jobs, so fraud precision, fraud recall, fraud F1-score, and ROC-AUC are more important than accuracy alone.

---

## 4. Features Used

The model combines multiple job posting fields into one text feature:

- title
- location
- department
- salary range
- company profile
- description
- requirements
- benefits
- employment type
- required experience
- required education
- industry
- function

This is useful because scam signals may appear in salary, benefits, company profile, requirements, or employment type, not only in the main job description.

---

## 5. Architecture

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

---

## 6. Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| NLP | TF-IDF |
| ML Models | Logistic Regression, LinearSVC, Multinomial Naive Bayes |
| Final Model | TF-IDF + Logistic Regression |
| Experiment Tracking | MLflow |
| Backend | FastAPI |
| Frontend | Streamlit |
| Visualization | Plotly, Matplotlib, Seaborn |
| Deployment | Docker, Docker Hub |
| Testing | pytest |
| Dependency Management | uv, pip |

---

## 7. Model Comparison

| Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LinearSVC | 0.9889 | 0.9783 | 0.7895 | 0.8738 | 0.9843 |
| Logistic Regression | 0.9866 | 0.8780 | 0.8421 | 0.8597 | 0.9898 |
| Multinomial Naive Bayes | 0.9645 | 1.0000 | 0.2690 | 0.4240 | 0.9066 |

Logistic Regression was selected for deployment because it provides fraud recall, probability scores, strong ROC-AUC, fast inference, and coefficient-based explainability.

---

## 8. Final Model Performance

| Metric | Value |
|---|---:|
| Accuracy | 0.99 |
| Fraud Precision | 0.88 |
| Fraud Recall | 0.84 |
| Fraud F1-score | 0.86 |
| ROC-AUC | 0.99 |

The model performs well on the minority fraud class while keeping false positives controlled.

---

## 9. Explainability

The project includes:

### Global Explainability

Uses Logistic Regression coefficients to identify words and phrases that generally push predictions toward fake or genuine jobs.

### Local Explanation

For one prediction, the dashboard calculates:

```text
contribution = TF-IDF value × Logistic Regression coefficient
```

This helps explain why an individual job posting was classified as fake or genuine.

---

## 10. What Makes This Project Strong

- End-to-end ML workflow from raw data to deployed application
- Handles an imbalanced fraud classification problem
- Compares multiple models before selecting final model
- Tracks experiments with MLflow
- Serves model through FastAPI
- Provides an interactive Streamlit dashboard
- Includes global and local explainability
- Dockerized and published to Docker Hub
- Uses modular code structure and config-driven design

---

## 11. Current Limitations

- Dataset is relatively small compared to enterprise-scale fraud systems.
- New scam patterns may require retraining.
- TF-IDF does not understand deep semantic meaning like transformer models.
- Probability scores are model confidence scores, not guaranteed real-world fraud probabilities.
- The model should assist human screening, not replace human decision-making.
- Real-world deployment would need monitoring, feedback logging, and retraining workflows.

---

## 12. Future Improvements

- Add threshold tuning for low, medium, and high fraud-risk levels.
- Add batch prediction for multiple job postings.
- Add prediction logging to a database.
- Add model monitoring and drift detection.
- Add model registry and version promotion.
- Experiment with DistilBERT or MiniLM.
- Add authentication for protected API access.
- Expand test coverage for edge cases.

---

## 13. Interview Pitch

This project is an end-to-end fake job posting detection system. I used a public fake job postings dataset with 17,880 rows and built a full NLP classification pipeline using TF-IDF and Logistic Regression. I compared multiple models, selected Logistic Regression because it gives probability scores and better fraud recall, added MLflow experiment tracking, FastAPI serving, Streamlit dashboarding, explainability, Docker deployment, and documentation. The project is designed as a practical screening support tool, not a final legal fraud decision system.

---

## 14. Repository Documents

| File | Purpose |
|---|---|
| `README.md` | Main project explanation and setup |
| `PROJECT_SUMMARY.md` | Short recruiter/interviewer overview |
| `docs/INTERVIEW_QA.md` | Interview preparation questions and answers |
| `API.md` | API documentation |
| `MODEL_CARD.md` | Model details and limitations |
| `EXPERIMENT.md` | Model comparison and experiments |
| `Docker.md` | Docker build and run guide |
| `Testing.md` | Testing strategy |
| `USAGE.md` | Usage instructions |
| `architecture.md` | Architecture explanation |
