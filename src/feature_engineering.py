import re
import sys

import pandas as pd

from src.config_loader import config
from src.exception import FakeJobException
from src.logger import logger


# ---------------------------------------------------------------------
# Feature Engineering Component
# ---------------------------------------------------------------------

class FeatureEngineering:
    """
    Feature engineering component responsible for creating the final model input.

    The selected text-based columns are combined into a single text feature.
    This combined feature is then used by the TF-IDF vectorizer.
    """

    def __init__(self):
        self.text_columns = config["features"]["text_columns"]
        self.target_column = config["features"]["target_column"]
        self.combined_text_column = config["features"]["combined_text_column"]

    @staticmethod
    def clean_combined_text(text: str) -> str:
        """
        Clean combined text by removing extra whitespace.

        Parameters
        ----------
        text : str
            Raw combined text.

        Returns
        -------
        str
            Cleaned text.
        """
        text = str(text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create final model-ready dataframe.

        Steps:
        1. Combine selected text columns.
        2. Clean extra spaces.
        3. Keep only combined text and target column.

        Parameters
        ----------
        df : pd.DataFrame
            Preprocessed dataframe.

        Returns
        -------
        pd.DataFrame
            Final dataframe containing combined text and target column.
        """
        try:
            logger.info("Starting feature engineering...")

            df = df.copy()

            missing_columns = [
                col for col in self.text_columns + [self.target_column]
                if col not in df.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing required columns for feature engineering: {missing_columns}"
                )

            df[self.combined_text_column] = (
                df[self.text_columns]
                .fillna("")
                .astype(str)
                .agg(" ".join, axis=1)
                .apply(self.clean_combined_text)
            )

            final_df = df[
                [self.combined_text_column, self.target_column]
            ].copy()

            if final_df[self.combined_text_column].str.len().eq(0).all():
                raise ValueError("All combined text values are empty.")

            logger.info(
                f"Feature engineering completed successfully. Final shape: {final_df.shape}"
            )

            return final_df

        except Exception as e:
            raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Manual Test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    from src.data_ingestion import DataIngestion
    from src.data_validation import DataValidation
    from src.preprocessing import DataPreprocessor

    ingestion = DataIngestion()
    raw_df = ingestion.load_data()

    validator = DataValidation()
    validator.validate(raw_df)

    preprocessor = DataPreprocessor()
    processed_df = preprocessor.preprocess(raw_df)

    feature_engineer = FeatureEngineering()
    featured_df = feature_engineer.create_features(processed_df)

    print(featured_df.head())
    print(featured_df.shape)