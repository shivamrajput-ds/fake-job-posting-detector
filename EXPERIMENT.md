# Experiments

## Fake Job Posting Detector

This document summarizes the experiments performed during the development of the Fake Job Posting Detector project.

The goal of experimentation was to identify a model that performs well on the minority fraud class while remaining lightweight, interpretable, and deployment-friendly.

---

## Experiment Objective

The main objective was to build a binary text classification model that predicts whether a job posting is:

```text
0 = Genuine Job
1 = Fake / Fraudulent Job
```

Because the dataset is imbalanced, the experiments focused more on fraud-class performance than accuracy alone.

Primary evaluation metrics:

```text
Fraud Precision
Fraud Recall
Fraud F1-score
ROC-AUC
Confusion Matrix
```

---

## Dataset Summary

Raw dataset:

```text
Rows: 17,880
Columns: 18
Target column: fraudulent
Task: Binary Classification
```

After preprocessing:

```text
Duplicate rows removed: 292
Final rows: 17,588
```

The dataset contains a large number of genuine job postings and a much smaller number of fraudulent job postings. This class imbalance makes fraud recall and fraud F1-score important.

---

## Text Feature Experiments

Multiple text feature versions were tested.

---

## Experiment 1: Basic Text Fields

### Feature Set

Initial model used only the most obvious text fields:

```python
[
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]
```

### Result

```text
Fraud Precision: 0.64
Fraud Recall:    0.82
Fraud F1-score:  0.72
ROC-AUC:         0.961
```

### Confusion Matrix

```text
[[3004, 66],
 [  26,118]]
```

### Observation

The model had good fraud recall but produced many false positives. This showed that the basic text fields were useful but not sufficient.

---

## Experiment 2: Expanded Text Fields

### Feature Set

The second experiment added more job-related fields:

```python
[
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

These fields were combined into:

```text
combined_text_v2
```

### Result

```text
Accuracy:         0.989
Fraud Precision: 0.88
Fraud Recall:    0.91
Fraud F1-score:  0.89
ROC-AUC:         0.991
```

### Confusion Matrix

```text
[[3381, 22],
 [  16,157]]
```

### Observation

This version significantly improved fraud precision and fraud F1-score while maintaining strong fraud recall.

This became the strongest notebook experiment.

---

## Experiment 3: Text + Binary/Length Features

### Feature Set

The third experiment used expanded text features along with additional engineered features such as:

```text
Missing field indicators
Text length features
Binary availability features
```

### Result

```text
Fraud Precision: 0.64
Fraud Recall:    0.92
Fraud F1-score:  0.76
ROC-AUC:         0.9937
```

### Confusion Matrix

```text
[[3314, 89],
 [  14,159]]
```

### Observation

This version improved recall slightly but created many more false positives. Because false positives increased too much, this feature set was not selected for final deployment.

---

## Final Feature Decision

The final project uses the expanded text-only feature set:

```text
combined_text_v2
```

Reason:

```text
It gave the best balance between fraud precision, fraud recall, fraud F1-score, and deployment simplicity.
```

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

---

## Model Comparison Experiments

After selecting the final text representation, multiple models were compared using the same TF-IDF features.

Models compared:

```text
Logistic Regression
LinearSVC
Multinomial Naive Bayes
```

---

## Model Comparison Results

| Model                   | Accuracy | Fraud Precision | Fraud Recall | Fraud F1-score | ROC-AUC |
| ----------------------- | -------: | --------------: | -----------: | -------------: | ------: |
| LinearSVC               |   0.9889 |          0.9783 |       0.7895 |         0.8738 |  0.9843 |
| Logistic Regression     |   0.9866 |          0.8780 |       0.8421 |         0.8597 |  0.9898 |
| Multinomial Naive Bayes |   0.9645 |          1.0000 |       0.2690 |         0.4240 |  0.9066 |

---

## LinearSVC Result

```text
Accuracy:         0.9889
Fraud Precision: 0.9783
Fraud Recall:    0.7895
Fraud F1-score:  0.8738
ROC-AUC:         0.9843
```

Confusion matrix:

```text
[[3344, 3],
 [  36,135]]
```

### Observation

LinearSVC achieved the highest fraud F1-score and very high precision. However, its fraud recall was lower than Logistic Regression, meaning it missed more fake jobs.

It also does not provide native `predict_proba`, which is useful for API responses and dashboard probability visualization.

---

## Logistic Regression Result

```text
Accuracy:         0.9866
Fraud Precision: 0.8780
Fraud Recall:    0.8421
Fraud F1-score:  0.8597
ROC-AUC:         0.9898
```

Confusion matrix:

```text
[[3327, 20],
 [  27,144]]
```

### Observation

Logistic Regression gave the best overall deployment balance:

```text
Strong fraud recall
Strong ROC-AUC
Good fraud F1-score
Probability scoring
Fast inference
Coefficient-based explainability
Simple deployment
```

---

## Multinomial Naive Bayes Result

```text
Accuracy:         0.9645
Fraud Precision: 1.0000
Fraud Recall:    0.2690
Fraud F1-score:  0.4240
ROC-AUC:         0.9066
```

Confusion matrix:

```text
[[3347, 0],
 [ 125,46]]
```

### Observation

Multinomial Naive Bayes had perfect fraud precision but extremely poor fraud recall. It missed too many fake jobs, making it unsuitable for this project.

---

## Final Model Selection

Final selected model:

```text
TF-IDF Vectorizer + Logistic Regression
```

Reason for selection:

```text
Logistic Regression provided the best trade-off between fraud recall, ROC-AUC, probability scoring, explainability, and deployment simplicity.
```

Although LinearSVC had slightly higher fraud F1-score, Logistic Regression was selected because this project requires probability output and interpretable prediction explanations.

---

## Final Model Configuration

### TF-IDF Vectorizer

```text
max_features: 70000
min_df: 2
max_df: 0.95
ngram_range: (1, 2)
stop_words: english
```

### Logistic Regression

```text
C: 5.0
solver: liblinear
class_weight: balanced
max_iter: 1000
random_state: 42
```

---

## MLflow Experiment Tracking

MLflow was used to track and compare experiments.

Tracked items:

```text
Model parameters
TF-IDF parameters
Accuracy
Fraud Precision
Fraud Recall
Fraud F1-score
ROC-AUC
Confusion Matrix
Model artifacts
```

MLflow UI screenshot:

```text
assets/mlflow_experiments.png
```

The MLflow dashboard helped compare runs and select the most suitable model for deployment.

---

## Why Accuracy Was Not Enough

The dataset is imbalanced. A model can achieve high accuracy by mostly predicting the majority class, but that does not mean it is good at detecting fake jobs.

For this project, the important question is:

```text
How well does the model detect the minority fraud class?
```

Therefore, the main focus was:

```text
Fraud Recall
Fraud Precision
Fraud F1-score
ROC-AUC
```

---

## Why Fraud Recall Matters

Fraud recall measures how many actual fake job postings the model successfully detects.

Low fraud recall means many fake jobs are missed.

In this use case, missing a fake job can expose job seekers to scams, so fraud recall is important.

---

## Why Fraud Precision Matters

Fraud precision measures how many predicted fake jobs are actually fake.

Low fraud precision means many genuine jobs are incorrectly flagged as fake.

This can reduce trust in the system, so precision also needs to be controlled.

---

## Final Trade-Off

The final model was selected by balancing:

```text
Detecting fake jobs
Avoiding too many false alarms
Providing fraud probability
Supporting explainability
Keeping inference fast
Keeping deployment simple
```

This made Logistic Regression the most practical final model.

---

## Transformer Model Consideration

Transformer-based models such as BERT or DistilBERT were considered as future improvements.

They were not used in the final deployed version because they would increase:

```text
Training cost
Inference latency
Docker image size
Deployment complexity
Explainability complexity
```

For this version, a lightweight TF-IDF + Logistic Regression model was more suitable.

---

## Experiment Summary

| Experiment                    | Result                                          |
| ----------------------------- | ----------------------------------------------- |
| Basic text fields             | Good recall but lower precision                 |
| Expanded text fields          | Best notebook-level performance                 |
| Text + binary/length features | Higher recall but too many false positives      |
| LinearSVC                     | Highest F1, lower recall, no native probability |
| Logistic Regression           | Best deployment-ready model                     |
| MultinomialNB                 | Poor fraud recall                               |

---

## Final Conclusion

The final deployed model uses:

```text
Expanded text fields
TF-IDF Vectorizer
Logistic Regression
Class balancing
Probability scoring
Coefficient-based explainability
```

This model provides strong performance, fast inference, explainability, and clean deployment through FastAPI, Streamlit, and Docker.
