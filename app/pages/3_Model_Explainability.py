import sys
from pathlib import Path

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


# ---------------------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Model Explainability",
    page_icon="🧠",
    layout="wide",
)


# ---------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model():
    """
    Load the trained TF-IDF + Logistic Regression pipeline.

    Returns:
        sklearn Pipeline or None: Loaded model pipeline if available.
    """
    if not MODEL_PATH.exists():
        return None

    return load_pickle(str(MODEL_PATH))


def validate_model_pipeline(model) -> bool:
    """
    Validate whether the loaded model contains the expected pipeline steps.
    """
    if not hasattr(model, "named_steps"):
        return False

    required_steps = ["tfidf", "classifier"]

    return all(step in model.named_steps for step in required_steps)


# ---------------------------------------------------------------------
# Explainability Utilities
# ---------------------------------------------------------------------

def extract_model_terms(model, top_n: int = 30):
    """
    Extract top positive and negative terms from the trained model.

    The final model is a TF-IDF + Logistic Regression pipeline.

    Interpretation:
        Positive coefficient -> pushes prediction toward Fake Job.
        Negative coefficient -> pushes prediction toward Genuine Job.
        Larger absolute value -> stronger global influence.
    """
    tfidf = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    feature_names = tfidf.get_feature_names_out()
    coefficients = classifier.coef_[0]

    coef_df = pd.DataFrame(
        {
            "term": feature_names,
            "coefficient": coefficients,
        }
    )

    coef_df["importance"] = coef_df["coefficient"].abs()

    fake_terms = (
        coef_df
        .sort_values("coefficient", ascending=False)
        .head(top_n)
        .copy()
    )

    genuine_terms = (
        coef_df
        .sort_values("coefficient", ascending=True)
        .head(top_n)
        .copy()
    )

    genuine_terms["importance"] = genuine_terms["coefficient"].abs()
    fake_terms["importance"] = fake_terms["coefficient"].abs()

    return fake_terms, genuine_terms, coef_df


# ---------------------------------------------------------------------
# Page Header
# ---------------------------------------------------------------------

st.title("🧠 Model Explainability")

st.write(
    "This page explains the global behavior of the final Logistic Regression model by showing "
    "which words and phrases push predictions toward fake or genuine job postings."
)


# ---------------------------------------------------------------------
# Load and Validate Model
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

st.success(f"Loaded trained model from: `{MODEL_PATH}`")


# ---------------------------------------------------------------------
# User Controls
# ---------------------------------------------------------------------

top_n = st.slider(
    "Select number of top terms",
    min_value=10,
    max_value=50,
    value=30,
    step=5,
)


fake_terms_df, genuine_terms_df, all_coef_df = extract_model_terms(
    model=model,
    top_n=top_n,
)

st.divider()


# ---------------------------------------------------------------------
# Explanation Guide
# ---------------------------------------------------------------------

st.subheader("1. How to Read This Page")

st.markdown(
    """
    The final model is a **TF-IDF + Logistic Regression** pipeline.

    Logistic Regression assigns a coefficient to every TF-IDF word or phrase in the vocabulary.

    - **Positive coefficient** → pushes prediction toward **Fake Job**
    - **Negative coefficient** → pushes prediction toward **Genuine Job**
    - **Larger absolute coefficient** → stronger global influence
    - This page explains **global model behavior**, not a single prediction
    """
)

st.info(
    "For single-prediction reasoning, use the Local Explanation page. "
    "This page focuses on overall model-level patterns learned during training."
)

st.divider()


# ---------------------------------------------------------------------
# Top Fake and Genuine Terms
# ---------------------------------------------------------------------

st.subheader("2. Top Model Terms")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🚨 Terms Pushing Toward Fake Job")

    fig_fake = px.bar(
        fake_terms_df,
        x="coefficient",
        y="term",
        orientation="h",
        title="Top Fake Job Indicators",
    )
    fig_fake.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_fake, use_container_width=True)

    st.dataframe(
        fake_terms_df[
            [
                "term",
                "coefficient",
                "importance",
            ]
        ],
        use_container_width=True,
    )

with col2:
    st.markdown("### ✅ Terms Pushing Toward Genuine Job")

    fig_genuine = px.bar(
        genuine_terms_df,
        x="importance",
        y="term",
        orientation="h",
        title="Top Genuine Job Indicators",
    )
    fig_genuine.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_genuine, use_container_width=True)

    st.dataframe(
        genuine_terms_df[
            [
                "term",
                "coefficient",
                "importance",
            ]
        ],
        use_container_width=True,
    )


st.info(
    "These terms come directly from the trained Logistic Regression coefficients. "
    "They are closer to actual model behavior than simple word-frequency charts."
)

st.divider()


# ---------------------------------------------------------------------
# Term Search
# ---------------------------------------------------------------------

st.subheader("3. Search Any Word or Phrase")

search_term = st.text_input(
    "Search term",
    placeholder="Example: remote, salary, experience, assistant, work home",
)

if search_term:
    cleaned_search_term = search_term.strip().lower()

    search_results = all_coef_df[
        all_coef_df["term"].str.contains(
            cleaned_search_term,
            case=False,
            na=False,
            regex=False,
        )
    ].copy()

    search_results["importance"] = search_results["coefficient"].abs()
    search_results = search_results.sort_values("importance", ascending=False)

    if search_results.empty:
        st.warning("No matching TF-IDF term found in the model vocabulary.")
    else:
        st.dataframe(
            search_results[
                [
                    "term",
                    "coefficient",
                    "importance",
                ]
            ].head(50),
            use_container_width=True,
        )

        top_match = search_results.iloc[0]

        if top_match["coefficient"] > 0:
            st.success(
                f"The strongest matching term `{top_match['term']}` pushes the model toward **Fake Job**."
            )
        elif top_match["coefficient"] < 0:
            st.info(
                f"The strongest matching term `{top_match['term']}` pushes the model toward **Genuine Job**."
            )
        else:
            st.warning(
                f"The strongest matching term `{top_match['term']}` has almost no directional influence."
            )

st.divider()


# ---------------------------------------------------------------------
# Coefficient Distribution
# ---------------------------------------------------------------------

st.subheader("4. Coefficient Distribution")

fig_dist = px.histogram(
    all_coef_df,
    x="coefficient",
    nbins=80,
    title="Distribution of Logistic Regression Coefficients",
)

st.plotly_chart(fig_dist, use_container_width=True)

st.markdown(
    """
    Most terms have coefficients close to zero, meaning they have weak influence on the final prediction.  
    A smaller number of terms have strong positive or negative coefficients and contribute more strongly to fake or genuine classification.
    """
)

st.divider()


# ---------------------------------------------------------------------
# Explainability Conclusion
# ---------------------------------------------------------------------

st.subheader("5. Explainability Conclusion")

st.markdown(
    """
    **Key takeaway:**

    The final model is not a black-box classifier. Since it uses Logistic Regression on top of TF-IDF features, its learned coefficients provide direct insight into how the model makes decisions.

    This explainability is useful for:

    1. Understanding suspicious words and phrases associated with fake job postings.
    2. Explaining why the model may flag certain job descriptions.
    3. Debugging false positives and false negatives.
    4. Supporting recruiter-facing or compliance-facing fraud review workflows.
    5. Building trust in the deployed prediction system.
    """
)

st.caption("Model Explainability | Fake Job Posting Detector")