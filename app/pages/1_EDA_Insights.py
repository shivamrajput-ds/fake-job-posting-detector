from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer


# ---------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "raw" / "fake_job_postings.csv"


# ---------------------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="EDA Insights",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------------------
# Feature Groups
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


TEXT_LENGTH_COLS = [
    "company_profile",
    "description",
    "requirements",
    "benefits",
]


BINARY_COLS = [
    "telecommuting",
    "has_company_logo",
    "has_questions",
]


CATEGORY_COLS = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]


# ---------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """
    Load the raw fake job postings dataset.

    Returns:
        pd.DataFrame: Loaded dataset. Returns an empty DataFrame if the file is missing.
    """
    if not DATA_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(DATA_PATH)


# ---------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------

def clean_string_column(series: pd.Series) -> pd.Series:
    """
    Clean a string column by handling missing and blank values.
    """
    return (
        series
        .fillna("Missing")
        .astype(str)
        .str.strip()
        .replace("", "Missing")
    )


def make_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a readable job label from the binary target column.

    fraudulent:
        0 -> Genuine
        1 -> Fake
    """
    df = df.copy()
    df["job_label"] = np.where(df["fraudulent"] == 1, "Fake", "Genuine")
    return df


def create_length_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create text length and text availability features for EDA.
    """
    df = df.copy()

    for col in TEXT_LENGTH_COLS:
        if col in df.columns:
            df[f"{col}_length"] = (
                df[col]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.len()
            )

            df[f"has_{col}"] = np.where(
                df[f"{col}_length"] > 0,
                1,
                0,
            )

    return df


def fraud_rate_by_column(
    df: pd.DataFrame,
    column: str,
    min_count: int = 20,
) -> pd.DataFrame:
    """
    Calculate fraud rate for each category of a given column.

    Args:
        df: Input dataset.
        column: Column used for grouping.
        min_count: Minimum number of rows required to keep a category.

    Returns:
        pd.DataFrame: Category-level fraud statistics.
    """
    if column not in df.columns:
        return pd.DataFrame()

    temp = df.copy()
    temp[column] = clean_string_column(temp[column])

    result = (
        temp.groupby(column)
        .agg(
            total_jobs=("fraudulent", "count"),
            fake_jobs=("fraudulent", "sum"),
        )
        .reset_index()
    )

    result = result[result["total_jobs"] >= min_count].copy()

    if result.empty:
        return result

    result["genuine_jobs"] = result["total_jobs"] - result["fake_jobs"]
    result["fraud_rate_pct"] = (
        result["fake_jobs"] / result["total_jobs"] * 100
    )

    result = result.sort_values("fraud_rate_pct", ascending=False)

    return result


def binary_insight_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Calculate fraud rate for binary indicator columns.
    """
    if column not in df.columns:
        return pd.DataFrame()

    temp = df.copy()
    temp[column] = temp[column].fillna(0).astype(int).astype(str)

    result = (
        temp.groupby(column)
        .agg(
            total_jobs=("fraudulent", "count"),
            fake_jobs=("fraudulent", "sum"),
        )
        .reset_index()
    )

    result["genuine_jobs"] = result["total_jobs"] - result["fake_jobs"]
    result["fraud_rate_pct"] = (
        result["fake_jobs"] / result["total_jobs"] * 100
    )

    result[column] = result[column].replace(
        {
            "0": f"{column} = No / 0",
            "1": f"{column} = Yes / 1",
        }
    )

    return result.sort_values("fraud_rate_pct", ascending=False)


def availability_insight_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare fraud rate based on whether important text fields are present or missing.
    """
    rows = []

    for col in TEXT_LENGTH_COLS:
        flag_col = f"has_{col}"

        if flag_col not in df.columns:
            continue

        temp = (
            df.groupby(flag_col)
            .agg(
                total_jobs=("fraudulent", "count"),
                fake_jobs=("fraudulent", "sum"),
            )
            .reset_index()
        )

        temp["genuine_jobs"] = temp["total_jobs"] - temp["fake_jobs"]
        temp["fraud_rate_pct"] = temp["fake_jobs"] / temp["total_jobs"] * 100
        temp["feature"] = col
        temp["status"] = np.where(
            temp[flag_col] == 1,
            f"{col} present",
            f"{col} missing",
        )

        rows.append(
            temp[
                [
                    "feature",
                    "status",
                    "total_jobs",
                    "fake_jobs",
                    "genuine_jobs",
                    "fraud_rate_pct",
                ]
            ]
        )

    if not rows:
        return pd.DataFrame()

    return pd.concat(rows, ignore_index=True).sort_values(
        "fraud_rate_pct",
        ascending=False,
    )


def create_combined_text(df: pd.DataFrame) -> pd.Series:
    """
    Combine available text fields into a single text column for word analysis.
    """
    available_cols = [col for col in TEXT_COLS if col in df.columns]

    if not available_cols:
        return pd.Series([""] * len(df), index=df.index)

    return (
        df[available_cols]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )


def get_top_words(
    text_series: pd.Series,
    top_n: int = 25,
    ngram_range: tuple = (1, 2),
) -> pd.DataFrame:
    """
    Extract the most frequent words or phrases from text data.
    """
    text_series = text_series.fillna("").astype(str)

    if text_series.empty or text_series.str.strip().eq("").all():
        return pd.DataFrame(columns=["term", "count"])

    vectorizer = CountVectorizer(
        stop_words="english",
        max_features=8000,
        ngram_range=ngram_range,
        min_df=2,
    )

    matrix = vectorizer.fit_transform(text_series)
    terms = vectorizer.get_feature_names_out()
    counts = matrix.sum(axis=0).A1

    word_df = pd.DataFrame(
        {
            "term": terms,
            "count": counts,
        }
    )

    return word_df.sort_values("count", ascending=False).head(top_n)


def get_discriminative_words(
    fake_text: pd.Series,
    genuine_text: pd.Series,
    top_n: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Identify terms that are disproportionately more common in fake or genuine jobs.

    This is not model coefficient analysis.
    It is a frequency-ratio based EDA technique.
    """
    all_text = pd.concat([fake_text, genuine_text], ignore_index=True)

    if all_text.empty or all_text.fillna("").astype(str).str.strip().eq("").all():
        empty = pd.DataFrame(
            columns=[
                "term",
                "fake_count",
                "genuine_count",
                "score",
            ]
        )
        return empty, empty

    vectorizer = CountVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
    )

    fake_matrix = vectorizer.fit_transform(fake_text.fillna("").astype(str))
    terms = vectorizer.get_feature_names_out()

    genuine_matrix = vectorizer.transform(genuine_text.fillna("").astype(str))

    fake_counts = fake_matrix.sum(axis=0).A1 + 1
    genuine_counts = genuine_matrix.sum(axis=0).A1 + 1

    fake_total = fake_counts.sum()
    genuine_total = genuine_counts.sum()

    score = np.log((fake_counts / fake_total) / (genuine_counts / genuine_total))

    result = pd.DataFrame(
        {
            "term": terms,
            "fake_count": fake_counts - 1,
            "genuine_count": genuine_counts - 1,
            "score": score,
        }
    )

    fake_specific = (
        result[result["fake_count"] >= 3]
        .sort_values("score", ascending=False)
        .head(top_n)
    )

    genuine_specific = (
        result[result["genuine_count"] >= 3]
        .sort_values("score", ascending=True)
        .head(top_n)
    )

    genuine_specific["score"] = genuine_specific["score"].abs()

    return fake_specific, genuine_specific


# ---------------------------------------------------------------------
# Load and Validate Dataset
# ---------------------------------------------------------------------

df = load_data()

st.title("📊 Exploratory Data Analysis - Fake Job Posting Detector")

if df.empty:
    st.error("Dataset not found. Please check: data/raw/fake_job_postings.csv")
    st.stop()

if "fraudulent" not in df.columns:
    st.error("Target column 'fraudulent' not found.")
    st.stop()

df = make_label(df)
df = create_length_features(df)


# ---------------------------------------------------------------------
# KPI Summary
# ---------------------------------------------------------------------

total_jobs = len(df)
fake_jobs = int(df["fraudulent"].sum())
genuine_jobs = total_jobs - fake_jobs
fake_rate = fake_jobs / total_jobs * 100

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

kpi1.metric("Total Jobs", f"{total_jobs:,}")
kpi2.metric("Genuine Jobs", f"{genuine_jobs:,}")
kpi3.metric("Fake Jobs", f"{fake_jobs:,}")
kpi4.metric("Fake Rate", f"{fake_rate:.2f}%")

st.info(
    "Key insight: The dataset is highly imbalanced. Therefore, accuracy alone is not sufficient. "
    "Fraud Precision, Fraud Recall, Fraud F1-score, and ROC-AUC are more reliable metrics for evaluating model performance."
)

st.divider()


# ---------------------------------------------------------------------
# Class Distribution Analysis
# ---------------------------------------------------------------------

st.subheader("1. Class Imbalance")

class_df = pd.DataFrame(
    {
        "Job Type": ["Genuine", "Fake"],
        "Count": [genuine_jobs, fake_jobs],
    }
)

fig = px.bar(
    class_df,
    x="Job Type",
    y="Count",
    text="Count",
    title="Genuine vs Fake Job Distribution",
)
st.plotly_chart(fig, use_container_width=True)

st.divider()


# ---------------------------------------------------------------------
# Text Field Availability Analysis
# ---------------------------------------------------------------------

st.subheader("2. Company Profile / Description / Requirements / Benefits Availability")

availability_df = availability_insight_table(df)

if not availability_df.empty:
    fig = px.bar(
        availability_df,
        x="fraud_rate_pct",
        y="status",
        orientation="h",
        color="feature",
        text="fraud_rate_pct",
        title="Fraud Rate by Text Field Availability",
    )
    fig.update_traces(texttemplate="%{text:.2f}%")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(availability_df, use_container_width=True)

    st.success(
        "Insight: The presence or absence of company profile, job description, requirements, and benefits can act as useful fraud signals. "
        "Fake postings often contain incomplete, vague, or weak company/job information."
    )
else:
    st.warning("Text availability columns could not be created.")

st.divider()


# ---------------------------------------------------------------------
# Text Length Analysis
# ---------------------------------------------------------------------

st.subheader("3. Text Length Analysis")

available_length_cols = [
    f"{col}_length"
    for col in TEXT_LENGTH_COLS
    if f"{col}_length" in df.columns
]

if available_length_cols:
    selected_length = st.selectbox(
        "Select Text Length Feature",
        available_length_cols,
    )

    avg_length_df = (
        df.groupby("job_label")[selected_length]
        .mean()
        .reset_index()
        .sort_values(selected_length, ascending=False)
    )

    c1, c2 = st.columns(2)

    with c1:
        fig_avg = px.bar(
            avg_length_df,
            x="job_label",
            y=selected_length,
            text=selected_length,
            title=f"Average {selected_length} by Job Type",
        )
        fig_avg.update_traces(texttemplate="%{text:.0f}")
        st.plotly_chart(fig_avg, use_container_width=True)

    with c2:
        fig_box = px.box(
            df,
            x="job_label",
            y=selected_length,
            points=False,
            title=f"{selected_length} Distribution by Job Type",
        )
        st.plotly_chart(fig_box, use_container_width=True)

    st.info(
        "Insight: Text length features were not directly included in the final V2 model, but they were useful during EDA. "
        "Very short, empty, or abnormal company profiles and requirements may indicate suspicious job postings."
    )

st.divider()


# ---------------------------------------------------------------------
# Binary Feature Analysis
# ---------------------------------------------------------------------

st.subheader("4. Binary Feature Fraud Patterns")

available_binary_cols = [col for col in BINARY_COLS if col in df.columns]

if available_binary_cols:
    selected_binary = st.selectbox(
        "Select Binary Feature",
        available_binary_cols,
    )

    binary_df = binary_insight_table(df, selected_binary)

    fig = px.bar(
        binary_df,
        x=selected_binary,
        y="fraud_rate_pct",
        text="fraud_rate_pct",
        title=f"Fraud Rate by {selected_binary}",
    )
    fig.update_traces(texttemplate="%{text:.2f}%")
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(binary_df, use_container_width=True)

    st.success(
        "Insight: Features such as company logo availability, screening questions, and telecommuting status are useful EDA signals. "
        "However, adding binary features to the final model reduced precision, so the deployed model was kept as a text-based TF-IDF model."
    )
else:
    st.warning("Binary columns not found.")

st.divider()


# ---------------------------------------------------------------------
# Categorical Feature Analysis
# ---------------------------------------------------------------------

st.subheader("5. Categorical Fraud Patterns")

available_category_cols = [col for col in CATEGORY_COLS if col in df.columns]

if available_category_cols:
    selected_category = st.selectbox(
        "Select Categorical Feature",
        available_category_cols,
    )

    category_df = fraud_rate_by_column(
        df,
        selected_category,
        min_count=20,
    ).head(25)

    if not category_df.empty:
        fig = px.bar(
            category_df,
            x="fraud_rate_pct",
            y=selected_category,
            orientation="h",
            text="fraud_rate_pct",
            title=f"Top Fraud Rates by {selected_category}",
        )
        fig.update_traces(texttemplate="%{text:.2f}%")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(category_df, use_container_width=True)

        st.success(
            "Insight: Structured text fields such as employment type, industry, required experience, required education, and function provide valuable context. "
            "These fields were included in the final combined text feature used by the V2 model."
        )
    else:
        st.warning("Not enough rows after min_count filter.")
else:
    st.warning("Categorical columns not found.")

st.divider()


# ---------------------------------------------------------------------
# Detailed EDA Signal Analysis
# ---------------------------------------------------------------------

st.subheader("6. Important EDA Signals - Detailed View")

tabs = st.tabs(
    [
        "Company Profile",
        "Requirements",
        "Industry",
        "Employment Type",
        "Education",
        "Experience",
        "Function",
        "Logo / Questions / Remote",
    ]
)

with tabs[0]:
    if "company_profile_length" in df.columns:
        st.markdown("### Company Profile Length")

        temp = (
            df.groupby("job_label")["company_profile_length"]
            .agg(["mean", "median", "max"])
            .reset_index()
        )

        st.dataframe(temp, use_container_width=True)

        fig = px.histogram(
            df,
            x="company_profile_length",
            color="job_label",
            nbins=60,
            histnorm="percent",
            title="Company Profile Length Distribution",
        )
        st.plotly_chart(fig, use_container_width=True)

with tabs[1]:
    if "requirements_length" in df.columns:
        st.markdown("### Requirements Length")

        temp = (
            df.groupby("job_label")["requirements_length"]
            .agg(["mean", "median", "max"])
            .reset_index()
        )

        st.dataframe(temp, use_container_width=True)

        fig = px.histogram(
            df,
            x="requirements_length",
            color="job_label",
            nbins=60,
            histnorm="percent",
            title="Requirements Length Distribution",
        )
        st.plotly_chart(fig, use_container_width=True)

with tabs[2]:
    if "industry" in df.columns:
        industry_df = fraud_rate_by_column(df, "industry", min_count=20).head(20)

        fig = px.bar(
            industry_df,
            x="fraud_rate_pct",
            y="industry",
            orientation="h",
            text="fraud_rate_pct",
            title="Industry-wise Fraud Rate",
        )
        fig.update_traces(texttemplate="%{text:.2f}%")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(industry_df, use_container_width=True)

with tabs[3]:
    if "employment_type" in df.columns:
        employment_df = fraud_rate_by_column(df, "employment_type", min_count=20)

        fig = px.bar(
            employment_df,
            x="employment_type",
            y="fraud_rate_pct",
            text="fraud_rate_pct",
            title="Employment Type Fraud Rate",
        )
        fig.update_traces(texttemplate="%{text:.2f}%")
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(employment_df, use_container_width=True)

with tabs[4]:
    if "required_education" in df.columns:
        education_df = fraud_rate_by_column(
            df,
            "required_education",
            min_count=20,
        ).head(20)

        fig = px.bar(
            education_df,
            x="fraud_rate_pct",
            y="required_education",
            orientation="h",
            text="fraud_rate_pct",
            title="Required Education Fraud Rate",
        )
        fig.update_traces(texttemplate="%{text:.2f}%")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(education_df, use_container_width=True)

with tabs[5]:
    if "required_experience" in df.columns:
        exp_df = fraud_rate_by_column(df, "required_experience", min_count=20)

        fig = px.bar(
            exp_df,
            x="fraud_rate_pct",
            y="required_experience",
            orientation="h",
            text="fraud_rate_pct",
            title="Required Experience Fraud Rate",
        )
        fig.update_traces(texttemplate="%{text:.2f}%")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(exp_df, use_container_width=True)

with tabs[6]:
    if "function" in df.columns:
        function_df = fraud_rate_by_column(df, "function", min_count=20).head(20)

        fig = px.bar(
            function_df,
            x="fraud_rate_pct",
            y="function",
            orientation="h",
            text="fraud_rate_pct",
            title="Function-wise Fraud Rate",
        )
        fig.update_traces(texttemplate="%{text:.2f}%")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(function_df, use_container_width=True)

with tabs[7]:
    for col in available_binary_cols:
        st.markdown(f"### {col}")
        temp = binary_insight_table(df, col)

        fig = px.bar(
            temp,
            x=col,
            y="fraud_rate_pct",
            text="fraud_rate_pct",
            title=f"{col} Fraud Rate",
        )
        fig.update_traces(texttemplate="%{text:.2f}%")
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(temp, use_container_width=True)

st.divider()


# ---------------------------------------------------------------------
# Frequent Terms Analysis
# ---------------------------------------------------------------------

st.subheader("7. Top Fake vs Genuine Job Words")

df["combined_text"] = create_combined_text(df)

fake_text = df[df["fraudulent"] == 1]["combined_text"]
genuine_text = df[df["fraudulent"] == 0]["combined_text"]

fake_words_df = get_top_words(fake_text, top_n=25)
genuine_words_df = get_top_words(genuine_text, top_n=25)

w1, w2 = st.columns(2)

with w1:
    st.markdown("### 🚨 Frequent Words in Fake Jobs")

    fig = px.bar(
        fake_words_df,
        x="count",
        y="term",
        orientation="h",
        title="Top Fake Job Words",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(fake_words_df, use_container_width=True)

with w2:
    st.markdown("### ✅ Frequent Words in Genuine Jobs")

    fig = px.bar(
        genuine_words_df,
        x="count",
        y="term",
        orientation="h",
        title="Top Genuine Job Words",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(genuine_words_df, use_container_width=True)

st.info(
    "Note: These are frequency-based terms. They are not direct model coefficients, but they help identify common text patterns in fake and genuine job postings."
)

st.divider()


# ---------------------------------------------------------------------
# Discriminative Terms Analysis
# ---------------------------------------------------------------------

st.subheader("8. Most Distinctive Fake vs Genuine Terms")

fake_specific_df, genuine_specific_df = get_discriminative_words(
    fake_text,
    genuine_text,
    top_n=25,
)

d1, d2 = st.columns(2)

with d1:
    st.markdown("### 🚨 Fake-Specific Terms")

    fig = px.bar(
        fake_specific_df,
        x="score",
        y="term",
        orientation="h",
        title="Terms More Common in Fake Jobs",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(fake_specific_df, use_container_width=True)

with d2:
    st.markdown("### ✅ Genuine-Specific Terms")

    fig = px.bar(
        genuine_specific_df,
        x="score",
        y="term",
        orientation="h",
        title="Terms More Common in Genuine Jobs",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(genuine_specific_df, use_container_width=True)

st.success(
    "Insight: Distinctive terms are more informative than raw frequency because they highlight words that appear disproportionately more often in fake jobs compared to genuine jobs."
)

st.divider()


# ---------------------------------------------------------------------
# Final EDA Summary
# ---------------------------------------------------------------------

st.subheader("9. Final EDA Conclusions")

st.markdown(
    """
    **Important insights from EDA:**

    1. The dataset is highly imbalanced, so accuracy alone is not a reliable evaluation metric.
    2. Company profile availability and company profile length are strong indicators of job posting quality.
    3. Requirements length is an important signal because fake postings may contain vague, short, abnormal, or missing requirements.
    4. Features such as `has_company_logo`, `has_questions`, and `telecommuting` showed useful fraud-related patterns during EDA.
    5. Structured text fields such as `employment_type`, `industry`, `required_experience`, `required_education`, and `function` provide valuable context for fraud detection.
    6. Using only title and description created a limited text representation.
    7. Adding more structured text fields improved the TF-IDF representation and helped the final model capture richer fraud patterns.
    8. Binary and length-based features were useful for EDA, but adding them to the final model reduced precision.
    9. The final deployed model was kept as a text-based TF-IDF + Logistic Regression pipeline because it provided a strong balance of fraud recall, precision, probability scoring, and interpretability.
    10. MLflow was used to compare experiments and select the best configuration based on fraud-focused metrics.
    """
)

st.caption("EDA Insights | Fake Job Posting Detector")