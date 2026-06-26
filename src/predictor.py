import re
import sys
from pathlib import Path

from src.config_loader import config
from src.exception import FakeJobException
from src.logger import logger
from src.utils import load_pickle


# ---------------------------------------------------------------------
# Prediction Component
# ---------------------------------------------------------------------

class FakeJobPredictor:
    """
    Prediction component for the Fake Job Posting Detector.

    This class:
    1. Loads the trained ML pipeline.
    2. Combines incoming job posting fields into a single text input.
    3. Generates prediction and fraud probability.
    """

    def __init__(self):
        self.model_path = Path(config["paths"]["model_path"])
        self.text_columns = config["features"]["text_columns"]
        self.combined_text_column = config["features"]["combined_text_column"]

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at path: {self.model_path}. "
                "Please train the model first using python train.py"
            )

        logger.info(f"Loading model from: {self.model_path}")
        self.model = load_pickle(self.model_path)

        if not hasattr(self.model, "predict"):
            raise AttributeError("Loaded model does not have predict method.")

        if not hasattr(self.model, "predict_proba"):
            raise AttributeError(
                "Loaded model does not support predict_proba. "
                "Logistic Regression pipeline is required for probability output."
            )

        logger.info("Model loaded successfully.")

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Clean text by removing extra whitespace.
        """
        text = str(text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def prepare_input(self, input_data: dict) -> str:
        """
        Prepare combined text input from raw job posting dictionary.

        Parameters
        ----------
        input_data : dict
            Job posting fields from API or Streamlit UI.

        Returns
        -------
        str
            Combined text used by the trained model.
        """
        try:
            values = []

            for col in self.text_columns:
                value = input_data.get(col, "")
                values.append(str(value))

            combined_text = " ".join(values)
            combined_text = self.clean_text(combined_text)

            if not combined_text:
                raise ValueError(
                    "Input text is empty. Please provide at least one job posting field."
                )

            return combined_text

        except Exception as e:
            raise FakeJobException(e, sys)

    def predict(self, input_data: dict) -> dict:
        """
        Predict whether a job posting is genuine or fake.

        Parameters
        ----------
        input_data : dict
            Job posting fields.

        Returns
        -------
        dict
            Prediction result containing class label and fraud probability.
        """
        try:
            combined_text = self.prepare_input(input_data)

            prediction = int(self.model.predict([combined_text])[0])
            fraud_probability = float(self.model.predict_proba([combined_text])[0][1])

            result = {
                "prediction": prediction,
                "label": "Fake Job" if prediction == 1 else "Genuine Job",
                "fraud_probability": fraud_probability,
            }

            logger.info(f"Prediction result: {result}")

            return result

        except Exception as e:
            raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Manual Test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    sample_input = {
        "title": "Data Entry Operator",
        "location": "Remote",
        "department": "",
        "salary_range": "5000-10000",
        "company_profile": "",
        "description": "Work from home and earn money easily",
        "requirements": "No experience required",
        "benefits": "Flexible timing",
        "employment_type": "Part-time",
        "required_experience": "Not Applicable",
        "required_education": "High School or equivalent",
        "industry": "",
        "function": "Administrative",
    }

    predictor = FakeJobPredictor()
    print(predictor.predict(sample_input))