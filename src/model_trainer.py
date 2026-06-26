import sys
from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config_loader import config
from src.exception import FakeJobException
from src.logger import logger
from src.utils import save_pickle


# ---------------------------------------------------------------------
# Model Trainer Component
# ---------------------------------------------------------------------

class ModelTrainer:
    """
    Model trainer component responsible for:

    1. Splitting data into train and test sets
    2. Building the TF-IDF + Logistic Regression pipeline
    3. Training the model
    4. Saving the trained model artifact
    """

    def __init__(self):
        self.random_state = config["project"]["random_state"]
        self.test_size = config["project"]["test_size"]

        self.text_column = config["features"]["combined_text_column"]
        self.target_column = config["features"]["target_column"]

        self.model_path = Path(config["paths"]["model_path"])
        self.model_path.parent.mkdir(parents=True, exist_ok=True)

    def train(self, df: pd.DataFrame):
        """
        Train the final TF-IDF + Logistic Regression model.

        Parameters
        ----------
        df : pd.DataFrame
            Feature-engineered dataframe containing combined text and target.

        Returns
        -------
        tuple
            trained model, X_test, y_test
        """
        try:
            logger.info("Starting model training...")

            if df.empty:
                raise ValueError("Training dataframe is empty.")

            required_columns = [self.text_column, self.target_column]
            missing_columns = [
                col for col in required_columns if col not in df.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing required columns for model training: {missing_columns}"
                )

            X = df[self.text_column].fillna("").astype(str)
            y = df[self.target_column].astype(int)

            logger.info(f"Input data shape: {df.shape}")
            logger.info(f"Target distribution: {y.value_counts().to_dict()}")

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=y,
            )

            logger.info(f"Training samples: {len(X_train)}")
            logger.info(f"Testing samples: {len(X_test)}")

            model = Pipeline(
                steps=[
                    (
                        "tfidf",
                        TfidfVectorizer(
                            max_features=config["tfidf"]["max_features"],
                            min_df=config["tfidf"]["min_df"],
                            max_df=config["tfidf"]["max_df"],
                            ngram_range=tuple(config["tfidf"]["ngram_range"]),
                            stop_words=config["tfidf"]["stop_words"],
                        ),
                    ),
                    (
                        "classifier",
                        LogisticRegression(
                            class_weight=config["model"]["class_weight"],
                            max_iter=config["model"]["max_iter"],
                            solver=config["model"]["solver"],
                            C=config["model"]["C"],
                            random_state=self.random_state,
                        ),
                    ),
                ]
            )

            model.fit(X_train, y_train)

            save_pickle(model, self.model_path)

            logger.info(
                f"Model training completed successfully. Model saved at: {self.model_path}"
            )

            return model, X_test, y_test

        except Exception as e:
            raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Manual Test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    from src.data_ingestion import DataIngestion
    from src.data_validation import DataValidation
    from src.feature_engineering import FeatureEngineering
    from src.preprocessing import DataPreprocessor

    raw_df = DataIngestion().load_data()

    DataValidation().validate(raw_df)

    processed_df = DataPreprocessor().preprocess(raw_df)

    featured_df = FeatureEngineering().create_features(processed_df)

    model, X_test, y_test = ModelTrainer().train(featured_df)

    print("Model trained successfully.")
    print("Test size:", len(X_test))