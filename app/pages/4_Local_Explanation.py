import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# ---------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR))

from src.utils import load_pickle


MODEL_PATH = ROOT_DIR / "models" / "fake_job_tfidf_logistic.pkl"
DATA_PATH = ROOT_DIR / "data" / "raw" / "fake_job_postings.csv"


# ---------------------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Local Explanation",
    page_icon="🔍",
    layout="wide",
)


# ---------------------------------------------------------------------
# Feature Configuration
# ---------------------------------------------------------------------

TEXT_COLS = [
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


# ---------------------------------------------------------------------
# Data and Model Loading
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model():
    """
    Load the trained TF-IDF + Logistic Regression pipeline.
    """
    if not MODEL_PATH.exists():
        return None

    return load_pickle(str(MODEL_PATH))


@st.cache_data(show_spinner=False)
def load_raw_data() -> pd.DataFrame:
    """
    Load raw dataset for dropdown values only.
    """
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    return pd.DataFrame()


def validate_model_pipeline(model) -> bool:
    """
    Validate whether the loaded model contains the expected pipeline steps.
    """
    if not hasattr(model, "named_steps"):
        return False

    required_steps = ["tfidf", "classifier"]

    return all(step in model.named_steps for step in required_steps)


# ---------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------

def get_column_options(
    df: pd.DataFrame,
    column_name: str,
    limit: int = 150,
) -> list[str]:
    """
    Extract unique dropdown options from a dataset column.
    """
    if df.empty or column_name not in df.columns:
        return [""]

    values = (
        df[column_name]
        .dropna()
        .astype(str)
        .str.strip()
    )

    values = values[values != ""]
    unique_values = sorted(values.unique().tolist())

    return [""] + unique_values[:limit]


def create_combined_text(input_data: dict) -> str:
    """
    Combine all model input fields into a single text string.
    """
    values = []

    for col in TEXT_COLS:
        values.append(str(input_data.get(col, "")))

    return " ".join(values).strip()


def is_input_empty(input_data: dict) -> bool:
    """
    Check whether the input contains enough meaningful text.
    """
    important_fields = [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits",
    ]

    return all(str(input_data.get(field, "")).strip() == "" for field in important_fields)


def explain_prediction(model, combined_text: str, top_n: int = 15):
    """
    Generate a local explanation for a single prediction.

    Explanation formula:
        contribution = TF-IDF value × Logistic Regression coefficient

    Interpretation:
        Positive contribution -> pushes prediction toward Fake Job.
        Negative contribution -> pushes prediction toward Genuine Job.
        Larger absolute contribution -> stronger local influence.
    """
    tfidf = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    vector = tfidf.transform([combined_text])

    feature_names = tfidf.get_feature_names_out()
    coefficients = classifier.coef_[0]

    non_zero_indices = vector.nonzero()[1]
    tfidf_values = vector.data

    contributions = tfidf_values * coefficients[non_zero_indices]

    explanation_df = pd.DataFrame(
        {
            "term": feature_names[non_zero_indices],
            "tfidf_value": tfidf_values,
            "coefficient": coefficients[non_zero_indices],
            "contribution": contributions,
        }
    )

    if explanation_df.empty:
        empty_cols = [
            "term",
            "tfidf_value",
            "coefficient",
            "contribution",
            "absolute_contribution",
        ]
        empty_df = pd.DataFrame(columns=empty_cols)
        return empty_df, empty_df, empty_df

    explanation_df["absolute_contribution"] = explanation_df["contribution"].abs()

    fake_terms = (
        explanation_df[explanation_df["contribution"] > 0]
        .sort_values("contribution", ascending=False)
        .head(top_n)
        .copy()
    )

    genuine_terms = (
        explanation_df[explanation_df["contribution"] < 0]
        .sort_values("contribution", ascending=True)
        .head(top_n)
        .copy()
    )

    genuine_terms["positive_importance"] = genuine_terms["contribution"].abs()

    full_explanation = explanation_df.sort_values(
        "absolute_contribution",
        ascending=False,
    )

    return fake_terms, genuine_terms, full_explanation


# ---------------------------------------------------------------------
# Page Header
# ---------------------------------------------------------------------

st.title("🔍 Local Prediction Explanation")

st.write(
    "This page explains why a specific job posting is predicted as fake or genuine."
)

st.info(
    "This is a lightweight local explanation for the TF-IDF + Logistic Regression model. "
    "For every word or phrase found in the input, the contribution is calculated as TF-IDF value × model coefficient."
)


# ---------------------------------------------------------------------
# Load Model and Data
# ---------------------------------------------------------------------

model = load_model()

if model is None:
    st.error("Model file not found. Please run the training pipeline first.")
    st.code("python train.py", language="bash")
    st.stop()

if not validate_model_pipeline(model):
    st.error(
        "Invalid model pipeline. Expected pipeline steps: `tfidf` and `classifier`."
    )
    st.stop()

raw_df = load_raw_data()

employment_type_options = get_column_options(raw_df, "employment_type")
required_experience_options = get_column_options(raw_df, "required_experience")
required_education_options = get_column_options(raw_df, "required_education")
industry_options = get_column_options(raw_df, "industry")
function_options = get_column_options(raw_df, "function")


# ---------------------------------------------------------------------
# Input Form
# ---------------------------------------------------------------------

st.divider()

st.subheader("1. Enter Job Posting Details")

col1, col2 = st.columns(2)

with col1:
    title = st.text_input(
        "Job Title",
        value="Data Entry Operator",
        placeholder="Example: Data Scientist, Software Engineer",
    )

    location = st.text_input(
        "Location",
        value="Remote",
        placeholder="Example: Remote, New York, London",
    )

    department = st.text_input(
        "Department",
        value="",
        placeholder="Example: Engineering, HR, Sales",
    )

    salary_range = st.text_input(
        "Salary Range",
        value="5000-10000",
        placeholder="Example: 50000-70000",
    )

    employment_type = st.selectbox(
        "Employment Type",
        employment_type_options,
    )

    required_experience = st.selectbox(
        "Required Experience",
        required_experience_options,
    )

    required_education = st.selectbox(
        "Required Education",
        required_education_options,
    )

    industry = st.selectbox(
        "Industry",
        industry_options,
    )

    function = st.selectbox(
        "Function",
        function_options,
    )

with col2:
    company_profile = st.text_area(
        "Company Profile",
        value="",
        height=120,
        placeholder="Paste company profile here...",
    )

    description = st.text_area(
        "Job Description",
        value="Work from home and earn money easily",
        height=140,
        placeholder="Paste job description here...",
    )

    requirements = st.text_area(
        "Requirements",
        value="No experience required",
        height=120,
        placeholder="Paste job requirements here...",
    )

    benefits = st.text_area(
        "Benefits",
        value="Flexible timing",
        height=120,
        placeholder="Paste benefits here...",
    )


input_data = {
    "title": title,
    "location": location,
    "department": department,
    "salary_range": salary_range,
    "company_profile": company_profile,
    "description": description,
    "requirements": requirements,
    "benefits": benefits,
    "employment_type": employment_type,
    "required_experience": required_experience,
    "required_education": required_education,
    "industry": industry,
    "function": function,
}


# ---------------------------------------------------------------------
# Local Explanation
# ---------------------------------------------------------------------

st.divider()

if st.button("Explain Prediction", type="primary", use_container_width=True):
    if is_input_empty(input_data):
        st.warning(
            "Please enter at least a job title, description, requirements, benefits, or company profile before generating an explanation."
        )

    else:
        combined_text = create_combined_text(input_data)

        prediction = int(model.predict([combined_text])[0])
        fraud_probability = float(model.predict_proba([combined_text])[0][1])

        fake_terms, genuine_terms, full_explanation = explain_prediction(
            model=model,
            combined_text=combined_text,
            top_n=15,
        )

        st.subheader("2. Prediction Summary")

        pred_col1, pred_col2, pred_col3 = st.columns(3)

        with pred_col1:
            if prediction == 1:
                st.error("🚨 Fake Job")
            else:
                st.success("✅ Genuine Job")

        with pred_col2:
            st.metric(
                "Fraud Probability",
                f"{fraud_probability * 100:.2f}%",
            )

        with pred_col3:
            st.metric(
                "Prediction",
                "Fake" if prediction == 1 else "Genuine",
            )

        st.progress(fraud_probability)

        st.divider()

        st.subheader("3. Words Influencing This Prediction")

        if full_explanation.empty:
            st.warning(
                "No matching TF-IDF terms were found for this input. Try adding more detailed job text."
            )

        else:
            left_col, right_col = st.columns(2)

            with left_col:
                st.markdown("### 🚨 Words Pushing Toward Fake Job")

                if fake_terms.empty:
                    st.info("No strong fake-pushing words found.")
                else:
                    fig_fake = px.bar(
                        fake_terms,
                        x="contribution",
                        y="term",
                        orientation="h",
                        title="Top Words Pushing Toward Fake Job",
                    )
                    fig_fake.update_layout(yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(fig_fake, use_container_width=True)

                    st.dataframe(
                        fake_terms[
                            [
                                "term",
                                "tfidf_value",
                                "coefficient",
                                "contribution",
                            ]
                        ],
                        use_container_width=True,
                    )

            with right_col:
                st.markdown("### ✅ Words Pushing Toward Genuine Job")

                if genuine_terms.empty:
                    st.info("No strong genuine-pushing words found.")
                else:
                    fig_genuine = px.bar(
                        genuine_terms,
                        x="positive_importance",
                        y="term",
                        orientation="h",
                        title="Top Words Pushing Toward Genuine Job",
                    )
                    fig_genuine.update_layout(yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(fig_genuine, use_container_width=True)

                    st.dataframe(
                        genuine_terms[
                            [
                                "term",
                                "tfidf_value",
                                "coefficient",
                                "contribution",
                            ]
                        ],
                        use_container_width=True,
                    )

            st.divider()

            st.subheader("4. How to Interpret This")

            st.markdown(
                """
                - **Positive contribution** means the word pushed the prediction toward **Fake Job**.
                - **Negative contribution** means the word pushed the prediction toward **Genuine Job**.
                - **Larger absolute contribution** means stronger influence on this specific prediction.
                - This is a **local explanation**, so it explains only the current input, not the entire model globally.
                """
            )

            st.divider()

            st.subheader("5. Full Local Contribution Table")

            st.dataframe(
                full_explanation[
                    [
                        "term",
                        "tfidf_value",
                        "coefficient",
                        "contribution",
                        "absolute_contribution",
                    ]
                ].head(100),
                use_container_width=True,
            )

        with st.expander("View Combined Text Sent to Model"):
            st.write(combined_text)


st.caption("Local Explanation | Fake Job Posting Detector")