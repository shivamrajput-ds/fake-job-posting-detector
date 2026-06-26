from pathlib import Path

import json
import pandas as pd
import plotly.express as px
import streamlit as st


# ---------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

METRICS_PATH = ROOT_DIR / "artifacts" / "metrics.json"
MODEL_COMPARISON_PATH = ROOT_DIR / "artifacts" / "model_comparison.json"
MODEL_PATH = ROOT_DIR / "models" / "fake_job_tfidf_logistic.pkl"


# ---------------------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Model Performance",
    page_icon="📈",
    layout="wide",
)


# ---------------------------------------------------------------------
# Data Loading Utilities
# ---------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    """
    Load final model evaluation metrics from artifacts/metrics.json.
    """
    if not METRICS_PATH.exists():
        return {}

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data(show_spinner=False)
def load_model_comparison() -> pd.DataFrame:
    """
    Load model comparison results if available.
    """
    if not MODEL_COMPARISON_PATH.exists():
        return pd.DataFrame()

    with open(MODEL_COMPARISON_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    return pd.DataFrame(data)


def build_confusion_matrix_df(confusion_matrix: list) -> pd.DataFrame:
    """
    Convert confusion matrix list into a labeled DataFrame.
    """
    return pd.DataFrame(
        confusion_matrix,
        index=["Actual Genuine", "Actual Fake"],
        columns=["Predicted Genuine", "Predicted Fake"],
    )


def get_confusion_values(confusion_matrix: list) -> tuple[int, int, int, int]:
    """
    Extract TN, FP, FN, TP from a binary confusion matrix.

    Matrix format:
        [[TN, FP],
         [FN, TP]]
    """
    tn, fp = confusion_matrix[0]
    fn, tp = confusion_matrix[1]

    return tn, fp, fn, tp


# ---------------------------------------------------------------------
# Load Metrics
# ---------------------------------------------------------------------

metrics = load_metrics()
comparison_df = load_model_comparison()


# ---------------------------------------------------------------------
# Page Header
# ---------------------------------------------------------------------

st.title("📈 Model Performance")

st.write(
    "This page summarizes the final trained model performance, model comparison results, "
    "and the reasoning behind the final deployment choice."
)


if not metrics:
    st.error(
        "metrics.json not found. Please run the training pipeline first using:"
    )
    st.code("python train.py", language="bash")
    st.stop()


# ---------------------------------------------------------------------
# KPI Metrics
# ---------------------------------------------------------------------

accuracy = metrics.get("accuracy", 0)
fraud_precision = metrics.get("fraud_precision", 0)
fraud_recall = metrics.get("fraud_recall", 0)
fraud_f1 = metrics.get("fraud_f1", 0)
roc_auc = metrics.get("roc_auc", 0)
confusion_matrix = metrics.get("confusion_matrix", [[0, 0], [0, 0]])

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("Fraud Precision", f"{fraud_precision * 100:.2f}%")
col3.metric("Fraud Recall", f"{fraud_recall * 100:.2f}%")
col4.metric("Fraud F1-score", f"{fraud_f1 * 100:.2f}%")
col5.metric("ROC-AUC", f"{roc_auc:.4f}")

st.info(
    "Key insight: Accuracy is high because the dataset is imbalanced. "
    "For fake job detection, Fraud Precision, Fraud Recall, Fraud F1-score, and ROC-AUC are more meaningful than accuracy alone."
)

st.divider()


# ---------------------------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------------------------

st.subheader("1. Confusion Matrix")

cm_df = build_confusion_matrix_df(confusion_matrix)
tn, fp, fn, tp = get_confusion_values(confusion_matrix)

cm_col1, cm_col2 = st.columns([1, 1])

with cm_col1:
    st.dataframe(cm_df, use_container_width=True)

with cm_col2:
    fig_cm = px.imshow(
        cm_df,
        text_auto=True,
        aspect="auto",
        title="Confusion Matrix",
        labels={
            "x": "Predicted Label",
            "y": "Actual Label",
            "color": "Count",
        },
    )
    st.plotly_chart(fig_cm, use_container_width=True)


st.markdown(
    f"""
    **Confusion Matrix Interpretation**

    - **True Negatives:** {tn:,} genuine jobs were correctly predicted as genuine.
    - **False Positives:** {fp:,} genuine jobs were incorrectly flagged as fake.
    - **False Negatives:** {fn:,} fake jobs were missed by the model.
    - **True Positives:** {tp:,} fake jobs were correctly detected.
    """
)

st.success(
    "Business insight: False positives may wrongly flag genuine employers, while false negatives may allow fake jobs to pass through. "
    "The final model was selected by balancing fraud detection ability, probability scoring, and interpretability."
)

st.divider()


# ---------------------------------------------------------------------
# Metric Interpretation
# ---------------------------------------------------------------------

st.subheader("2. Metric Interpretation")

metric_df = pd.DataFrame(
    {
        "Metric": [
            "Accuracy",
            "Fraud Precision",
            "Fraud Recall",
            "Fraud F1-score",
            "ROC-AUC",
        ],
        "Value": [
            accuracy,
            fraud_precision,
            fraud_recall,
            fraud_f1,
            roc_auc,
        ],
        "Meaning": [
            "Overall percentage of correct predictions.",
            "Out of all jobs predicted as fake, how many were actually fake.",
            "Out of all actual fake jobs, how many were successfully detected.",
            "Balanced score between fraud precision and fraud recall.",
            "Model's ability to separate fake and genuine jobs across decision thresholds.",
        ],
    }
)

st.dataframe(metric_df, use_container_width=True)

fig_metrics = px.bar(
    metric_df,
    x="Metric",
    y="Value",
    text="Value",
    title="Final Logistic Regression Model Metrics",
)

fig_metrics.update_traces(texttemplate="%{text:.3f}")
st.plotly_chart(fig_metrics, use_container_width=True)

st.divider()


# ---------------------------------------------------------------------
# Model Comparison
# ---------------------------------------------------------------------

st.subheader("3. Model Comparison")

if comparison_df.empty:
    st.warning(
        "Model comparison file not found. Run model comparison using:"
    )
    st.code("python -m src.model_comparison", language="bash")

else:
    display_cols = [
        "model_name",
        "accuracy",
        "fraud_precision",
        "fraud_recall",
        "fraud_f1",
        "roc_auc",
    ]

    available_cols = [col for col in display_cols if col in comparison_df.columns]

    comparison_display_df = comparison_df[available_cols].copy()

    if "fraud_f1" in comparison_display_df.columns:
        comparison_display_df = comparison_display_df.sort_values(
            "fraud_f1",
            ascending=False,
        )

    st.dataframe(comparison_display_df, use_container_width=True)

    metric_to_plot = st.selectbox(
        "Select metric for model comparison",
        ["fraud_f1", "fraud_precision", "fraud_recall", "roc_auc", "accuracy"],
    )

    if metric_to_plot in comparison_df.columns:
        fig_comparison = px.bar(
            comparison_df.sort_values(metric_to_plot, ascending=False),
            x="model_name",
            y=metric_to_plot,
            text=metric_to_plot,
            title=f"Model Comparison by {metric_to_plot}",
        )
        fig_comparison.update_traces(texttemplate="%{text:.3f}")
        st.plotly_chart(fig_comparison, use_container_width=True)

    st.markdown(
        """
        **Model comparison summary**

        Multiple classical machine learning models were compared using the same TF-IDF feature representation:

        - Multinomial Naive Bayes
        - Logistic Regression
        - LinearSVC

        LinearSVC achieved the highest Fraud F1-score in comparison, but Logistic Regression was selected for deployment because it provides native probability estimates through `predict_proba`, better fraud recall than LinearSVC, strong ROC-AUC, and easier interpretability.
        """
    )

st.divider()


# ---------------------------------------------------------------------
# MLflow Best Hyperparameters
# ---------------------------------------------------------------------

st.subheader("4. Best Hyperparameters Selected Using MLflow")

best_params = {
    "TF-IDF max_features": 70000,
    "TF-IDF min_df": 2,
    "TF-IDF max_df": 0.95,
    "TF-IDF ngram_range": "(1, 2)",
    "Logistic Regression C": 5.0,
    "Solver": "liblinear",
    "Class Weight": "balanced",
}

params_df = pd.DataFrame(
    {
        "Parameter": list(best_params.keys()),
        "Selected Value": list(best_params.values()),
    }
)

st.dataframe(params_df, use_container_width=True)

st.markdown(
    """
    **Why MLflow was used**

    MLflow was used to track multiple experiments with different TF-IDF and Logistic Regression configurations.  
    The final configuration was selected using fraud-focused metrics because the dataset is imbalanced and fake job detection requires a strong balance between precision and recall.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Final Model Artifact
# ---------------------------------------------------------------------

st.subheader("5. Final Model Artifact")

if MODEL_PATH.exists():
    st.success(f"Final trained model found: `{MODEL_PATH}`")
else:
    st.error("Final trained model not found. Please run:")
    st.code("python train.py", language="bash")


st.markdown(
    """
    **Final Model Pipeline**

    ```text
    Raw Job Posting Data
        ↓
    Data Validation
        ↓
    Preprocessing
        ↓
    Combined Text Feature
        ↓
    TF-IDF Vectorization
        ↓
    Logistic Regression
        ↓
    Fake / Genuine Prediction
    ```
    """
)

st.divider()


# ---------------------------------------------------------------------
# Final Model Selection Conclusion
# ---------------------------------------------------------------------

st.subheader("6. Final Model Conclusion")

st.markdown(
    """
    The final deployed model is a **TF-IDF + Logistic Regression** pipeline.

    It was selected because:

    1. It performs strongly on an imbalanced binary classification problem.
    2. It provides a good balance between Fraud Precision and Fraud Recall.
    3. It produces probability scores, which are useful for fraud-risk interpretation.
    4. It is fast and lightweight for real-time inference.
    5. It is easy to deploy using FastAPI and Streamlit.
    6. It is more interpretable than complex deep learning models for this use case.
    7. It supports coefficient-based local explanations for prediction transparency.
    """
)

st.info(
    "Final decision: LinearSVC performed slightly better on Fraud F1-score, but Logistic Regression was selected for production deployment due to probability scoring, fraud recall, interpretability, and API/UI compatibility."
)

st.caption("Model Performance | Fake Job Posting Detector")