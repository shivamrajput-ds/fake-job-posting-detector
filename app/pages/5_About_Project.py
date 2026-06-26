import streamlit as st


# ---------------------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="About Project",
    page_icon="ℹ️",
    layout="wide",
)


# ---------------------------------------------------------------------
# Page Header
# ---------------------------------------------------------------------

st.title("ℹ️ About Fake Job Posting Detector")

st.write(
    "This project is an end-to-end machine learning application that detects whether a job posting is genuine or potentially fraudulent."
)

st.divider()


# ---------------------------------------------------------------------
# Project Objective
# ---------------------------------------------------------------------

st.subheader("1. Project Objective")

st.markdown(
    """
    The objective of this project is to build a production-style machine learning system that can identify fraudulent job postings using job posting text and structured job details.

    The system takes job posting information such as title, location, salary range, company profile, description, requirements, benefits, employment type, required experience, required education, industry, and function, then predicts whether the job posting is genuine or fake.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Dataset Summary
# ---------------------------------------------------------------------

st.subheader("2. Dataset Summary")

col1, col2, col3 = st.columns(3)

col1.metric("Rows", "17,880")
col2.metric("Columns", "18")
col3.metric("Task", "Binary Classification")

st.markdown(
    """
    **Target Column:** `fraudulent`

    - `0` = Genuine Job
    - `1` = Fake / Fraudulent Job

    The dataset is highly imbalanced because fake job postings are much fewer than genuine job postings.  
    Therefore, model evaluation focuses on fraud-specific metrics such as **Fraud Precision**, **Fraud Recall**, **Fraud F1-score**, and **ROC-AUC** instead of accuracy alone.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Features Used
# ---------------------------------------------------------------------

st.subheader("3. Features Used in Final Model")

st.markdown(
    """
    The final model combines the following text-based fields into one combined text feature:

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

    These fields were selected because fraud patterns are not limited to the job description alone.  
    Additional fields such as salary range, employment type, required experience, education, industry, and function provide important contextual signals.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Final ML Pipeline
# ---------------------------------------------------------------------

st.subheader("4. Final Machine Learning Pipeline")

st.markdown(
    """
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
    Combined Text Feature
        ↓
    TF-IDF Vectorization
        ↓
    Logistic Regression
        ↓
    Model Evaluation
        ↓
    Model Saved
        ↓
    FastAPI + Streamlit Deployment
    ```
    """
)

st.divider()


# ---------------------------------------------------------------------
# Model Choice
# ---------------------------------------------------------------------

st.subheader("5. Why TF-IDF + Logistic Regression?")

st.markdown(
    """
    TF-IDF + Logistic Regression was selected because:

    1. It performs strongly on text classification problems.
    2. It is fast and lightweight for real-time prediction.
    3. It is easy to deploy using FastAPI and Streamlit.
    4. It works well on small-to-medium sized text datasets.
    5. It provides native probability estimates using `predict_proba`.
    6. It provides interpretable coefficients, which help explain fake and genuine job indicators.
    7. It performed strongly after structured text fields were added to the combined text feature.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Model Comparison
# ---------------------------------------------------------------------

st.subheader("6. Model Comparison")

st.markdown(
    """
    Multiple classical machine learning models were compared using the same TF-IDF feature representation:

    | Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1-score | ROC-AUC |
    |---|---:|---:|---:|---:|---:|
    | LinearSVC | 0.9889 | 0.9783 | 0.7895 | 0.8738 | 0.9843 |
    | Logistic Regression | 0.9866 | 0.8780 | 0.8421 | 0.8597 | 0.9898 |
    | Multinomial Naive Bayes | 0.9645 | 1.0000 | 0.2690 | 0.4240 | 0.9066 |

    **Final deployment choice:** Logistic Regression

    Although LinearSVC achieved the highest Fraud F1-score, Logistic Regression was selected for deployment because it provides better fraud recall, native probability scoring, strong ROC-AUC, and easier coefficient-based explainability.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Experiment Tracking
# ---------------------------------------------------------------------

st.subheader("7. MLflow Experiment Tracking")

st.markdown(
    """
    MLflow was used to track model experiments and compare different configurations.

    The following parameters were logged:

    - TF-IDF `max_features`
    - TF-IDF `min_df`
    - TF-IDF `max_df`
    - TF-IDF `ngram_range`
    - Logistic Regression `C`
    - Solver
    - Class weight

    The following metrics were logged:

    - Accuracy
    - Fraud Precision
    - Fraud Recall
    - Fraud F1-score
    - ROC-AUC

    The final configuration was selected using fraud-focused metrics because the dataset is imbalanced.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Final Hyperparameters
# ---------------------------------------------------------------------

st.subheader("8. Final Hyperparameters")

params_col1, params_col2 = st.columns(2)

with params_col1:
    st.markdown(
        """
        **TF-IDF Vectorizer**

        ```python
        max_features = 70000
        min_df = 2
        max_df = 0.95
        ngram_range = (1, 2)
        stop_words = "english"
        ```
        """
    )

with params_col2:
    st.markdown(
        """
        **Logistic Regression**

        ```python
        C = 5.0
        solver = "liblinear"
        class_weight = "balanced"
        max_iter = 1000
        random_state = 42
        ```
        """
    )

st.divider()


# ---------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------

st.subheader("9. Explainability")

st.markdown(
    """
    Explainability was added at two levels:

    **Global Explainability**

    - Uses Logistic Regression coefficients.
    - Shows words and phrases that generally push predictions toward fake or genuine jobs.
    - Helps understand overall model behavior.

    **Local Explanation**

    - Explains a single prediction.
    - Uses the formula:

    ```text
    contribution = TF-IDF value × Logistic Regression coefficient
    ```

    - Positive contribution pushes the prediction toward Fake Job.
    - Negative contribution pushes the prediction toward Genuine Job.

    Actual SHAP was not used because the final model is a linear TF-IDF model, and coefficient-based explanations are lightweight, direct, and deployment-friendly for this use case.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Application Architecture
# ---------------------------------------------------------------------

st.subheader("10. Application Architecture")

st.markdown(
    """
    ```text
    User
     │
     ▼
    Streamlit UI
     │
     ▼
    FastAPI /predict Endpoint
     │
     ▼
    Saved ML Pipeline
     │
     ▼
    TF-IDF + Logistic Regression
     │
     ▼
    Prediction Response
    ```
    """
)

st.markdown(
    """
    **FastAPI** is used as the backend prediction service.  
    **Streamlit** is used as the frontend dashboard for prediction, EDA insights, model performance, model explainability, and local prediction explanation.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Tech Stack
# ---------------------------------------------------------------------

st.subheader("11. Tech Stack")

tech_col1, tech_col2, tech_col3 = st.columns(3)

with tech_col1:
    st.markdown(
        """
        **Machine Learning**

        - Python
        - Pandas
        - NumPy
        - Scikit-learn
        - TF-IDF
        - Logistic Regression
        """
    )

with tech_col2:
    st.markdown(
        """
        **MLOps / Tracking**

        - MLflow
        - SQLite backend
        - Pickle model artifact
        - Config-driven pipeline
        - Modular training pipeline
        """
    )

with tech_col3:
    st.markdown(
        """
        **Deployment / UI**

        - FastAPI
        - Streamlit
        - Uvicorn
        - Plotly
        - Docker-ready structure
        """
    )

st.divider()


# ---------------------------------------------------------------------
# Business Value
# ---------------------------------------------------------------------

st.subheader("12. Business Value")

st.markdown(
    """
    This project can help job platforms, recruitment teams, and job seekers identify suspicious job postings early.

    Possible use cases:

    1. Flag suspicious job postings before publishing.
    2. Assist moderation teams with fraud screening.
    3. Reduce user exposure to scam job postings.
    4. Provide interpretable fraud indicators using model coefficients.
    5. Support real-time prediction through an API.
    6. Create a recruiter-facing review dashboard for suspicious postings.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Future Improvements
# ---------------------------------------------------------------------

st.subheader("13. Future Improvements")

st.markdown(
    """
    Potential future improvements include:

    1. Add threshold tuning for different fraud-risk levels.
    2. Add Random Forest or other models only as comparison baselines.
    3. Fine-tune DistilBERT or MiniLM for contextual text classification.
    4. Add model monitoring for prediction drift.
    5. Add batch prediction support for multiple job postings.
    6. Add Docker-based deployment.
    7. Add cloud deployment using services such as Render, AWS, or Azure.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Final Summary
# ---------------------------------------------------------------------

st.subheader("14. Final Summary")

st.success(
    "This project is not just a notebook experiment. It is a modular, end-to-end machine learning application with data validation, preprocessing, feature engineering, model training, MLflow tracking, FastAPI backend, Streamlit dashboard, and model explainability."
)

st.caption("About Project | Fake Job Posting Detector")