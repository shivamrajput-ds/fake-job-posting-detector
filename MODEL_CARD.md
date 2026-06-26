# Model Card

## Fake Job Posting Detector

This model card documents the machine learning model used in the Fake Job Posting Detector project.

The model predicts whether a job posting is genuine or fraudulent using NLP-based text classification.

---

## Model Overview

| Item        | Description                             |
| ----------- | --------------------------------------- |
| Model Name  | Fake Job Posting Detector               |
| Task Type   | Binary Text Classification              |
| Input Type  | Job posting text fields                 |
| Output Type | Genuine Job or Fake Job                 |
| Final Model | TF-IDF Vectorizer + Logistic Regression |
| Framework   | Scikit-learn                            |
| Deployment  | FastAPI, Streamlit, Docker              |
| Tracking    | MLflow                                  |

---

## Intended Use

The model is intended to assist in identifying suspicious or potentially fraudulent job postings.

Primary use cases:

* Job fraud screening
* Recruitment platform moderation
* Resume/project portfolio demonstration
* NLP classification system demonstration
* ML engineering and deployment showcase

The model should be used as a decision-support tool, not as the only source of truth for final hiring or fraud decisions.

---

## Not Intended Use

The model is not intended for:

* Legal fraud determination
* Automated rejection without human review
* High-stakes hiring decisions
* Financial or legal enforcement
* Detecting every possible new scam pattern without retraining

---

## Dataset

The model was trained on a fake job postings dataset.

Dataset summary:

```text id="18drlf"
Rows: 17,880
Columns: 18
Target column: fraudulent
Task: Binary Classification
```

Target labels:

```text id="f5gxk8"
0 = Genuine Job
1 = Fake / Fraudulent Job
```

The dataset is imbalanced because fake job postings are much fewer than genuine job postings.

---

## Input Features

The final model uses the following job posting fields:

```python id="t2txno"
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

These fields are combined into a single text feature:

```text id="e2b9fl"
combined_text_v2
```

---

## Feature Engineering

The model combines multiple text and categorical job fields because fake job signals may appear across different parts of the posting.

Examples of useful signals:

* Unrealistic salary range
* Vague company profile
* Missing requirements
* Work-from-home scam language
* Over-promising benefits
* Low experience requirement with high salary
* Suspicious job descriptions
* Unusual employment type or function

Final feature flow:

```text id="xi2mv9"
Raw Job Fields
    ↓
Missing values handled
    ↓
Text fields converted to string
    ↓
Fields combined into combined_text_v2
    ↓
TF-IDF vectorization
    ↓
Logistic Regression classification
```

---

## Model Type

The deployed model is a Scikit-learn pipeline:

```text id="ixdk2s"
TF-IDF Vectorizer → Logistic Regression
```

### TF-IDF Configuration

```text id="04yczs"
max_features: 70000
min_df: 2
max_df: 0.95
ngram_range: (1, 2)
stop_words: english
```

### Logistic Regression Configuration

```text id="2db27s"
C: 5.0
solver: liblinear
class_weight: balanced
max_iter: 1000
random_state: 42
```

---

## Why This Model Was Selected

Logistic Regression was selected because it provides a strong balance between performance and deployment practicality.

Reasons:

* Good fraud recall
* Strong ROC-AUC
* Native probability output through `predict_proba`
* Fast inference
* Lightweight model artifact
* Easy deployment with FastAPI and Docker
* Coefficient-based explainability
* More interpretable than many complex models

---

## Model Comparison

Multiple models were evaluated using the same TF-IDF representation.

| Model                   | Accuracy | Fraud Precision | Fraud Recall | Fraud F1-score | ROC-AUC |
| ----------------------- | -------: | --------------: | -----------: | -------------: | ------: |
| LinearSVC               |   0.9889 |          0.9783 |       0.7895 |         0.8738 |  0.9843 |
| Logistic Regression     |   0.9866 |          0.8780 |       0.8421 |         0.8597 |  0.9898 |
| Multinomial Naive Bayes |   0.9645 |          1.0000 |       0.2690 |         0.4240 |  0.9066 |

Although LinearSVC had slightly higher Fraud F1-score, Logistic Regression was chosen for deployment because it produced better fraud recall than LinearSVC and supports probability scoring, which is important for API and dashboard output.

---

## Final Performance

Final modular pipeline metrics:

```text id="kopxly"
Accuracy: 0.99
Fraud Precision: 0.88
Fraud Recall: 0.84
Fraud F1-score: 0.86
ROC-AUC: 0.99
```

Fraud-class metrics are prioritized because the dataset is imbalanced and fake job detection is the main business objective.

---

## Evaluation Strategy

The model was evaluated using:

* Train-test split
* Stratified sampling
* Fraud precision
* Fraud recall
* Fraud F1-score
* ROC-AUC
* Confusion matrix
* Classification report

The evaluation focuses on minority-class performance instead of accuracy alone.

---

## Confusion Matrix Interpretation

For this project:

```text id="4vm7vk"
True Negative  = Genuine job correctly predicted as genuine
False Positive = Genuine job incorrectly predicted as fake
False Negative = Fake job incorrectly predicted as genuine
True Positive  = Fake job correctly predicted as fake
```

False negatives are especially important because missing a fake job can expose users to scams.

False positives are also important because incorrectly flagging genuine jobs can reduce trust in the system.

The selected model balances both concerns while maintaining strong fraud recall.

---

## Prediction Output

The model returns:

```json id="bz4ddp"
{
  "prediction": 1,
  "label": "Fake Job",
  "fraud_probability": 0.9977
}
```

Output fields:

| Field               | Description                   |
| ------------------- | ----------------------------- |
| `prediction`        | Numeric class label           |
| `label`             | Human-readable class label    |
| `fraud_probability` | Probability of fake job class |

Prediction mapping:

```text id="7fdn8i"
0 = Genuine Job
1 = Fake Job
```

---

## Explainability

The model supports explainability using Logistic Regression coefficients.

### Global Explainability

Global explainability shows which words or phrases are generally associated with fake or genuine jobs.

* Positive coefficient → pushes prediction toward Fake Job
* Negative coefficient → pushes prediction toward Genuine Job

### Local Explainability

Local explanation shows why a specific input received its prediction.

Contribution calculation:

```text id="bwc3tz"
contribution = TF-IDF value × Logistic Regression coefficient
```

This allows the dashboard to show which words pushed a specific prediction toward fake or genuine.

---

## Example Input

```json id="z6raea"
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

Example output:

```json id="o9acya"
{
  "prediction": 1,
  "label": "Fake Job",
  "fraud_probability": 0.9977
}
```

---

## Safety and Reliability Considerations

The model includes safeguards such as:

* Empty input validation
* Model loading checks
* API health check endpoint
* Custom exception handling
* Logging
* Probability-based output
* Explainability support

Empty input requests return `400 Bad Request` instead of producing unreliable predictions.

---

## Known Limitations

* The model depends on patterns present in the training dataset.
* New scam patterns may require retraining.
* The model may not generalize well to job postings in different languages.
* Region-specific fraud patterns may not be fully captured.
* TF-IDF does not understand deep semantic meaning.
* Very short or vague job postings may be difficult to classify.
* Probability values should be interpreted as model confidence, not absolute truth.

---

## Bias and Fairness Considerations

The model learns from historical job posting data. If the dataset contains biased patterns, the model may reflect those patterns.

Potential concerns:

* Certain industries may be overrepresented.
* Certain locations may be underrepresented.
* Fraud language may change over time.
* Genuine remote jobs may sometimes look similar to fake postings.

Human review is recommended for high-impact decisions.

---

## Monitoring Recommendations

For production usage, the model should be monitored for:

* Input data drift
* Prediction distribution drift
* Fraud probability distribution changes
* Increase in false positives
* Increase in false negatives
* New fraud language patterns
* API latency
* Model loading failures

---

## Retraining Recommendations

Retraining should be considered when:

* New labeled data becomes available
* Fraud patterns change
* Prediction quality decreases
* Input data distribution changes
* False negatives increase
* Business threshold requirements change

Recommended retraining process:

```text id="fxe0ym"
Collect new labeled job postings
    ↓
Validate dataset
    ↓
Run training pipeline
    ↓
Compare model metrics
    ↓
Review false positives and false negatives
    ↓
Update model artifact
    ↓
Rebuild Docker image
    ↓
Deploy updated version
```

---

## Deployment

The model is deployed using:

```text id="8vkimf"
FastAPI Backend
Streamlit Dashboard
Docker Container
Docker Hub
```

Docker image:

```text id="vvnqhk"
shivamrajput130/fake-job-posting-detector:latest
```

Run command:

```bash id="cp14uf"
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

---

## Future Model Improvements

Possible improvements:

* Threshold tuning for different risk levels
* Add batch prediction support
* Add transformer-based model comparison
* Experiment with DistilBERT or MiniLM
* Add confidence bands or risk categories
* Add active learning workflow
* Add model monitoring
* Add drift detection
* Add model registry
* Add cloud deployment
* Add API authentication

---

## Final Summary

The Fake Job Posting Detector model is a lightweight, interpretable, and deployment-friendly NLP classifier.

It uses TF-IDF and Logistic Regression to provide strong fraud detection performance while remaining fast, explainable, and easy to serve through FastAPI, Streamlit, and Docker.

The model is suitable for portfolio, internship, and practical ML engineering demonstration purposes.
