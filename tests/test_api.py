from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert isinstance(response.json(), dict)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()
    assert "status" in data
    assert "model_loaded" in data


def test_predict_fake_job():
    payload = {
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

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()
    assert "prediction" in data
    assert "label" in data
    assert "fraud_probability" in data

    assert data["prediction"] in [0, 1]
    assert data["label"] in ["Genuine Job", "Fake Job"]
    assert 0.0 <= data["fraud_probability"] <= 1.0


def test_predict_genuine_job():
    payload = {
        "title": "Machine Learning Engineer",
        "location": "Bengaluru, India",
        "department": "Data Science",
        "salary_range": "1200000-1800000",
        "company_profile": "A technology company building AI products for enterprise customers.",
        "description": "We are looking for a Machine Learning Engineer to build and deploy production ML models.",
        "requirements": "Experience with Python, scikit-learn, model deployment, APIs, and cloud platforms.",
        "benefits": "Health insurance, paid leave, flexible work environment, learning budget.",
        "employment_type": "Full-time",
        "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree",
        "industry": "Information Technology",
        "function": "Engineering",
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()
    assert data["prediction"] in [0, 1]
    assert data["label"] in ["Genuine Job", "Fake Job"]
    assert 0.0 <= data["fraud_probability"] <= 1.0


def test_empty_input_returns_400():
    payload = {
        "title": "",
        "location": "",
        "department": "",
        "salary_range": "",
        "company_profile": "",
        "description": "",
        "requirements": "",
        "benefits": "",
        "employment_type": "",
        "required_experience": "",
        "required_education": "",
        "industry": "",
        "function": "",
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    assert "detail" in response.json()