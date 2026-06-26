from pathlib import Path

import pandas as pd
import requests
import streamlit as st


# ---------------------------------------------------------------------
# Project Paths and API Configuration
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "raw" / "fake_job_postings.csv"

# FastAPI prediction endpoint
API_URL = "http://127.0.0.1:8000/predict"


# ---------------------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Fake Job Posting Detector",
    page_icon="🕵️",
    layout="wide",
)


# ---------------------------------------------------------------------
# Data Loading Utilities
# ---------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_raw_data() -> pd.DataFrame:
    """
    Load the raw dataset for dropdown values only.

    The Streamlit app does not perform model inference directly.
    Prediction is handled by the FastAPI backend.
    """
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    return pd.DataFrame()


def get_column_options(
    df: pd.DataFrame,
    column_name: str,
    limit: int = 150,
) -> list[str]:
    """
    Extract unique dropdown options from a dataset column.

    If the dataset or column is unavailable, a blank option is returned
    so the application can continue running safely.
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


def call_prediction_api(input_data: dict) -> dict:
    """
    Send job posting input to the FastAPI prediction endpoint.

    Returns:
        dict: Prediction response containing class label and fraud probability.
    """
    response = requests.post(
        API_URL,
        json=input_data,
        timeout=15,
    )

    response.raise_for_status()

    return response.json()


def is_input_empty(input_data: dict) -> bool:
    """
    Check whether the user has provided enough text for prediction.
    """
    important_fields = [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits",
    ]

    return all(str(input_data.get(field, "")).strip() == "" for field in important_fields)


# ---------------------------------------------------------------------
# Load Dataset for Dropdown Options
# ---------------------------------------------------------------------

raw_df = load_raw_data()

employment_type_options = get_column_options(raw_df, "employment_type")
required_experience_options = get_column_options(raw_df, "required_experience")
required_education_options = get_column_options(raw_df, "required_education")
industry_options = get_column_options(raw_df, "industry")
function_options = get_column_options(raw_df, "function")


# ---------------------------------------------------------------------
# Page Header
# ---------------------------------------------------------------------

st.title("🕵️ Fake Job Posting Detector")

st.write(
    "Analyze job posting details and predict whether the posting is genuine or potentially fraudulent."
)


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------

with st.sidebar:
    st.header("Project Overview")

    st.write("**Task:** Binary Classification")
    st.write("**Target:** Fraudulent Job Detection")
    st.write("**Model:** TF-IDF + Logistic Regression")
    st.write("**Experiment Tracking:** MLflow")
    st.write("**Backend:** FastAPI")
    st.write("**Frontend:** Streamlit")

    st.divider()

    st.header("Model Input")

    st.write(
        "The model combines multiple job posting fields into a single text feature. "
        "This includes job title, location, salary range, company profile, description, "
        "requirements, benefits, employment type, experience, education, industry, and function."
    )

    st.divider()

    st.header("System Status")

    if DATA_PATH.exists():
        st.success("Dataset loaded for dropdown options.")
    else:
        st.warning("Dataset not found. Dropdown fields may be empty.")

    st.info("FastAPI must be running before prediction.")


# ---------------------------------------------------------------------
# Input Form
# ---------------------------------------------------------------------

st.subheader("Job Posting Details")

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
        placeholder="Example: New York, Remote, London",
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
# Prediction Section
# ---------------------------------------------------------------------

st.divider()

predict_button = st.button(
    "Predict Job Posting",
    type="primary",
    use_container_width=True,
)


if predict_button:
    if is_input_empty(input_data):
        st.warning(
            "Please enter at least a job title, description, requirements, benefits, or company profile before prediction."
        )

    else:
        try:
            with st.spinner("Analyzing job posting..."):
                result = call_prediction_api(input_data)

            prediction = result.get("prediction")
            label = result.get("label")
            fraud_probability = float(result.get("fraud_probability", 0.0))

            st.subheader("Prediction Result")

            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:
                if prediction == 1:
                    st.error("🚨 Fake Job")
                else:
                    st.success("✅ Genuine Job")

            with result_col2:
                st.metric(
                    label="Fraud Probability",
                    value=f"{fraud_probability * 100:.2f}%",
                )

            with result_col3:
                st.metric(
                    label="Prediction Label",
                    value=label,
                )

            st.progress(fraud_probability)

            if prediction == 1:
                st.warning(
                    "This posting looks suspicious based on the model's learned fraud patterns."
                )
            else:
                st.info(
                    "This posting looks genuine based on the model's learned patterns."
                )

            with st.expander("View Raw API Response"):
                st.json(result)

            with st.expander("View Input Sent to API"):
                st.json(input_data)

        except requests.exceptions.ConnectionError:
            st.error("FastAPI server is not running.")
            st.write("Start the backend server first using:")
            st.code("uv run uvicorn app.main:app --reload", language="bash")

        except requests.exceptions.Timeout:
            st.error("API request timed out. Please try again.")

        except requests.exceptions.HTTPError as e:
            st.error("API returned an error.")
            st.write(str(e))

        except Exception as e:
            st.error(f"Something went wrong: {e}")


# ---------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------

st.divider()

st.caption(
    "Fake Job Posting Detector | TF-IDF + Logistic Regression | FastAPI + Streamlit + MLflow"
)