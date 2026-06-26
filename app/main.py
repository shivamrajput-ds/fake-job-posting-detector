from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predictor import FakeJobPredictor


# ---------------------------------------------------------------------
# FastAPI Application Configuration
# ---------------------------------------------------------------------

app = FastAPI(
    title="Fake Job Posting Detector API",
    description=(
        "A machine learning API that predicts whether a job posting is "
        "genuine or potentially fraudulent using TF-IDF and Logistic Regression."
    ),
    version="1.0.0",
)


# ---------------------------------------------------------------------
# Model Initialization
# ---------------------------------------------------------------------

try:
    predictor = FakeJobPredictor()
except Exception as e:
    predictor = None
    model_load_error = str(e)
else:
    model_load_error = None


# ---------------------------------------------------------------------
# Request and Response Schemas
# ---------------------------------------------------------------------

class JobPostingInput(BaseModel):
    """
    Input schema for a job posting prediction request.
    Each field is optional because real job postings may have missing sections.
    """

    title: str = Field(default="", description="Job title")
    location: str = Field(default="", description="Job location")
    department: str = Field(default="", description="Department name")
    salary_range: str = Field(default="", description="Salary range")
    company_profile: str = Field(default="", description="Company profile text")
    description: str = Field(default="", description="Job description")
    requirements: str = Field(default="", description="Job requirements")
    benefits: str = Field(default="", description="Job benefits")
    employment_type: str = Field(default="", description="Employment type")
    required_experience: str = Field(default="", description="Required experience")
    required_education: str = Field(default="", description="Required education")
    industry: str = Field(default="", description="Industry")
    function: str = Field(default="", description="Job function")


class PredictionResponse(BaseModel):
    """
    Response schema returned by the prediction endpoint.
    """

    prediction: int
    label: str
    fraud_probability: float


# ---------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------

def is_empty_request(input_data: dict) -> bool:
    """
    Validate whether the request contains enough meaningful text.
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
# API Routes
# ---------------------------------------------------------------------

@app.get("/")
def home():
    """
    Root endpoint for basic API information.
    """
    return {
        "message": "Fake Job Posting Detector API is running",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health")
def health_check():
    """
    Health check endpoint to verify API and model availability.
    """
    return {
        "status": "healthy" if predictor is not None else "unhealthy",
        "model_loaded": predictor is not None and predictor.model is not None,
        "model_load_error": model_load_error,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_job(data: JobPostingInput):
    """
    Predict whether a job posting is genuine or fraudulent.
    """
    if predictor is None or predictor.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please train the model first or check model path.",
        )

    input_data = data.model_dump()

    if is_empty_request(input_data):
        raise HTTPException(
            status_code=400,
            detail=(
                "Please provide at least one meaningful field such as title, "
                "company_profile, description, requirements, or benefits."
            ),
        )

    try:
        result = predictor.predict(input_data)
        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}",
        )