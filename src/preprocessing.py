import re
import sys
from pathlib import Path

import pandas as pd

from src.config_loader import config
from src.exception import FakeJobException
from src.logger import logger


# ---------------------------------------------------------------------
# Data Preprocessing Component
# ---------------------------------------------------------------------

class DataPreprocessor:
    """
    Data preprocessing component responsible for preparing the raw dataset
    before feature engineering.

    Steps:
    1. Keep only required columns.
    2. Remove duplicate rows.
    3. Fill missing text values.
    4. Clean extra whitespace from text columns.
    5. Convert target column to integer.
    6. Save processed dataset.
    """

    def __init__(self):
        self.text_columns = config["features"]["text_columns"]
        self.target_column = config["features"]["target_column"]
        self.processed_data_path = Path(config["paths"]["processed_data_path"])
        self.processed_data_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def clean_text_value(text: str) -> str:
        """
        Clean a single text value by removing extra whitespace.
        """
        text = str(text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess the raw dataframe.

        Parameters
        ----------
        df : pd.DataFrame
            Raw input dataframe.

        Returns
        -------
        pd.DataFrame
            Preprocessed dataframe containing selected text columns and target.
        """
        try:
            logger.info("Starting data preprocessing...")

            if df.empty:
                raise ValueError("Input dataframe is empty.")

            required_columns = self.text_columns + [self.target_column]

            missing_columns = [
                col for col in required_columns if col not in df.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing required columns for preprocessing: {missing_columns}"
                )

            df = df[required_columns].copy()

            before_duplicates = df.shape[0]
            df.drop_duplicates(inplace=True)
            after_duplicates = df.shape[0]

            removed_duplicates = before_duplicates - after_duplicates

            logger.info(f"Duplicate rows removed: {removed_duplicates}")

            for col in self.text_columns:
                df[col] = (
                    df[col]
                    .fillna("")
                    .astype(str)
                    .apply(self.clean_text_value)
                )

            df[self.target_column] = pd.to_numeric(
                df[self.target_column],
                errors="coerce",
            )

            if df[self.target_column].isnull().any():
                invalid_count = df[self.target_column].isnull().sum()
                raise ValueError(
                    f"Target column contains invalid values after conversion: {invalid_count}"
                )

            df[self.target_column] = df[self.target_column].astype(int)

            if not set(df[self.target_column].unique()).issubset({0, 1}):
                raise ValueError(
                    f"Target column must contain only 0 and 1. Found: {set(df[self.target_column].unique())}"
                )

            df.to_csv(self.processed_data_path, index=False)

            logger.info(f"Processed data saved at: {self.processed_data_path}")
            logger.info(f"Preprocessing completed successfully. Final shape: {df.shape}")

            return df

        except Exception as e:
            raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Manual Test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    from src.data_ingestion import DataIngestion
    from src.data_validation import DataValidation

    ingestion = DataIngestion()
    raw_df = ingestion.load_data()

    validator = DataValidation()
    validator.validate(raw_df)

    preprocessor = DataPreprocessor()
    processed_df = preprocessor.preprocess(raw_df)

    print(processed_df.head())
    print(processed_df.shape)