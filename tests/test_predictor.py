import pytest

from src.predictor import FakeJobPredictor


@pytest.fixture(scope="module")
def predictor():
    return FakeJobPredictor()


def test_predictor_loads_model(predictor):
    assert predictor.model is not None


def test_predictor_returns_expected_keys(predictor):
    sample_input = {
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
        "function": "Administrative",
    }

    result = predictor.predict(sample_input)

    assert isinstance(result, dict)
    assert "prediction" in result
    assert "label" in result
    assert "fraud_probability" in result


def test_predictor_output_types(predictor):
    sample_input = {
        "title": "Machine Learning Engineer",
        "location": "Bengaluru, India",
        "department": "Data Science",
        "salary_range": "1200000-1800000",
        "company_profile": "A technology company building AI products.",
        "description": "Build and deploy machine learning models.",
        "requirements": "Python, scikit-learn, APIs, ML deployment.",
        "benefits": "Health insurance, paid leave, flexible work.",
        "employment_type": "Full-time",
        "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree",
        "industry": "Information Technology",
        "function": "Engineering",
    }

    result = predictor.predict(sample_input)

    assert result["prediction"] in [0, 1]
    assert result["label"] in ["Genuine Job", "Fake Job"]
    assert isinstance(result["fraud_probability"], float)
    assert 0.0 <= result["fraud_probability"] <= 1.0


def test_fake_job_sample_has_high_probability(predictor):
    sample_input = {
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
        "function": "Administrative",
    }

    result = predictor.predict(sample_input)

    assert result["fraud_probability"] >= 0.5