# Fake Job Posting Detector — Interview Q&A

## 1. What is this project about?

This project is an end-to-end NLP-based machine learning system that predicts whether a job posting is genuine or fraudulent.

It includes:

- data ingestion
- data validation
- preprocessing
- feature engineering
- TF-IDF vectorization
- model comparison
- Logistic Regression deployment
- MLflow tracking
- FastAPI backend
- Streamlit dashboard
- explainability
- Docker deployment

---

## 2. What problem does it solve?

Fake job postings can expose job seekers to scams, identity theft, misleading recruitment, and payment fraud.

The project builds a screening system that can flag suspicious job posts using their text and metadata.

It is not meant to replace human review. It is designed to support screening decisions.

---

## 3. What dataset did you use?

The project uses a fake job postings dataset with:

| Item | Value |
|---|---:|
| Rows | 17,880 |
| Columns | 18 |
| Target | `fraudulent` |
| Task | Binary classification |

Target meaning:

```text
0 = Genuine Job
1 = Fake / Fraudulent Job
```

---

## 4. Why is this an imbalanced classification problem?

Fraudulent jobs are much fewer than genuine jobs.

Because of this, accuracy alone is not enough. A model can get high accuracy by predicting most jobs as genuine.

That is why I focused on fraud precision, fraud recall, fraud F1-score, and ROC-AUC.

---

## 5. Which features did you use?

I combined multiple text fields into one text input:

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

Fraud signals can appear in any of these fields, not only in the description.

---

## 6. Why did you combine text columns?

A fake job post may look suspicious because of salary, benefits, company profile, requirements, or employment type.

If I used only the job description, I could miss important fraud indicators.

Combining fields gives the model more context.

---

## 7. Why did you use TF-IDF?

TF-IDF is:

- fast
- lightweight
- interpretable
- strong for classical text classification
- easy to deploy
- suitable for linear models

It also supports coefficient-based explainability with Logistic Regression.

---

## 8. Why not use BERT or transformers?

BERT or DistilBERT could be explored later, but this version prioritizes:

- faster training
- lower inference latency
- smaller Docker image
- CPU-friendly deployment
- easier explainability
- simpler production setup

For this portfolio version, TF-IDF + Logistic Regression is practical and strong.

---

## 9. Which models did you compare?

I compared:

- LinearSVC
- Logistic Regression
- Multinomial Naive Bayes

All models used the same TF-IDF feature representation.

---

## 10. What were the model comparison results?

| Model | Fraud Precision | Fraud Recall | Fraud F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| LinearSVC | 0.9783 | 0.7895 | 0.8738 | 0.9843 |
| Logistic Regression | 0.8780 | 0.8421 | 0.8597 | 0.9898 |
| Multinomial Naive Bayes | 1.0000 | 0.2690 | 0.4240 | 0.9066 |

---

## 11. Why did you choose Logistic Regression if LinearSVC had higher F1?

LinearSVC had slightly higher fraud F1, but Logistic Regression was selected because:

- it had better fraud recall
- it supports `predict_proba`
- it had the strongest ROC-AUC among compared deployable models
- it is fast for inference
- it provides interpretable coefficients
- probability output is useful in the API and dashboard

In fraud screening, recall is important because missing fake jobs can be costly.

---

## 12. What is the final model?

The final deployed model is:

```text
TF-IDF Vectorizer + Logistic Regression
```

TF-IDF configuration:

```text
max_features = 70000
min_df = 2
max_df = 0.95
ngram_range = (1, 2)
stop_words = "english"
```

Logistic Regression configuration:

```text
C = 5.0
solver = "liblinear"
class_weight = "balanced"
max_iter = 1000
random_state = 42
```

---

## 13. What are the final model metrics?

| Metric | Value |
|---|---:|
| Accuracy | 0.99 |
| Fraud Precision | 0.88 |
| Fraud Recall | 0.84 |
| Fraud F1-score | 0.86 |
| ROC-AUC | 0.99 |

---

## 14. What does fraud recall mean here?

Fraud recall means:

> Out of all actually fake job postings, how many did the model correctly catch?

High recall is important because missing fake job posts can allow scams to pass through the system.

---

## 15. What does fraud precision mean here?

Fraud precision means:

> Out of all postings predicted as fake, how many were actually fake?

High precision is important because false accusations can create unnecessary manual review or wrongly flag genuine employers.

---

## 16. Why did you use `class_weight="balanced"`?

The dataset is imbalanced.

`class_weight="balanced"` gives more importance to the minority fraud class during training, helping the model pay more attention to fake postings instead of mostly learning the genuine class.

---

## 17. Why did you use n-grams?

Unigrams capture individual words.

Bigrams capture short phrases such as:

- work from home
- no experience
- immediate joining
- data entry
- daily payment

These phrases can carry stronger fraud signals than single words.

---

## 18. How does explainability work?

There are two levels:

### Global explanation

Uses Logistic Regression coefficients to show words/phrases that generally push predictions toward fake or genuine.

### Local explanation

For one prediction, it calculates:

```text
contribution = TF-IDF value × coefficient
```

This shows which terms influenced that specific prediction.

---

## 19. Why is explainability important in this project?

Fraud detection decisions need transparency.

If the model predicts "Fake Job", the user should understand what text signals contributed to that prediction. This makes the system more trustworthy and easier to debug.

---

## 20. What does the FastAPI backend do?

FastAPI serves the model through an API.

Main endpoints:

```text
GET  /
GET  /health
POST /predict
```

The `/predict` endpoint accepts job posting fields and returns:

- prediction
- label
- fraud probability

---

## 21. What does the Streamlit dashboard include?

The dashboard includes:

- prediction UI
- EDA insights
- model performance
- model comparison
- global explainability
- local explanation
- about project page

---

## 22. Why did you use MLflow?

MLflow was used to track experiments and compare models.

It logs:

- parameters
- metrics
- confusion matrix
- ROC-AUC
- model artifacts

This makes model comparison and reproducibility easier.

---

## 23. Why did you use Docker?

Docker makes the application reproducible.

Instead of asking users to manually install everything, the project can run with a Docker image exposing:

- FastAPI on port 8000
- Streamlit on port 8501

---

## 24. What are the main limitations?

Main limitations:

- dataset is relatively small
- model depends on historical fraud patterns
- new scam patterns may require retraining
- TF-IDF does not capture deep semantic meaning
- probabilities are model confidence scores, not guaranteed real-world fraud probabilities
- model should assist human screening, not replace it

---

## 25. What would you improve next?

Best improvements:

1. Threshold tuning for different fraud-risk levels
2. Batch prediction support
3. Prediction logging to database
4. Model monitoring and drift detection
5. Model registry and versioning
6. DistilBERT or MiniLM experiment
7. Authentication for protected API access
8. More edge-case unit tests

---

## 26. How would you explain this project in 60 seconds?

This project is an end-to-end fake job posting detection system. I used a dataset of 17,880 job postings and built a complete NLP classification pipeline using TF-IDF and Logistic Regression. I compared Logistic Regression, LinearSVC, and Naive Bayes, then selected Logistic Regression because it provides probability scores, better fraud recall, strong ROC-AUC, and explainability. I served the model through FastAPI, built a Streamlit dashboard, added global and local explanations, tracked experiments with MLflow, and packaged everything with Docker.

---

## 27. What should you not overclaim?

Do not say:

- the model can catch all fake jobs
- the probability is a guaranteed real-world fraud probability
- the model replaces human recruiters or fraud teams
- TF-IDF understands deep semantic meaning
- this is a complete enterprise fraud product

Better line:

> This is a production-style ML portfolio project that demonstrates NLP classification, imbalanced model evaluation, explainability, API serving, dashboarding, MLflow, Docker, and documentation, with clear limitations and future improvements.

---

## 28. Why is this project good for placement?

It shows practical ML engineering skills:

- NLP preprocessing
- imbalanced classification
- model comparison
- fraud-specific metrics
- explainability
- API development
- dashboard development
- experiment tracking
- Docker deployment
- testing and documentation

This is stronger than a notebook-only classification project.
