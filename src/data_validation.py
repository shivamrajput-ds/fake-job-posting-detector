import sys

import pandas as pd

from src.config_loader import config
from src.exception import FakeJobException
from src.logger import logger


# ---------------------------------------------------------------------
# Data Validation Component
# ---------------------------------------------------------------------

class DataValidation:
    """
    Data validation component responsible for checking whether the raw dataset
    contains all required columns and a valid binary target column.
    """

    def __init__(self):
        self.text_columns = config["features"]["text_columns"]
        self.target_column = config["features"]["target_column"]

    def validate(self, df: pd.DataFrame) -> bool:
        """
        Validate the raw dataset.

        Validation checks:
        1. Dataset is not empty.
        2. All required feature columns are present.
        3. Target column is present.
        4. Target column has no missing values.
        5. Target column contains only binary values: 0 and 1.

        Parameters
        ----------
        df : pd.DataFrame
            Raw input dataframe.

        Returns
        -------
        bool
            True if validation passes.

        Raises
        ------
        FakeJobException
            If validation fails.
        """
        try:
            logger.info("Starting data validation...")

            if df.empty:
                raise ValueError("Dataset is empty.")

            required_columns = self.text_columns + [self.target_column]

            missing_columns = [
                col for col in required_columns if col not in df.columns
            ]

            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")

            if df[self.target_column].isnull().any():
                null_count = df[self.target_column].isnull().sum()
                raise ValueError(
                    f"Target column has missing values: {null_count}"
                )

            target_values = pd.to_numeric(
                df[self.target_column],
                errors="coerce",
            )

            if target_values.isnull().any():
                invalid_count = target_values.isnull().sum()
                raise ValueError(
                    f"Target column contains non-numeric values: {invalid_count}"
                )

            unique_targets = set(target_values.astype(int).unique())

            if not unique_targets.issubset({0, 1}):
                raise ValueError(
                    f"Target column must contain only 0 and 1. Found: {unique_targets}"
                )

            logger.info("Data validation completed successfully.")
            return True

        except Exception as e:
            raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Manual Test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    from src.data_ingestion import DataIngestion

    ingestion = DataIngestion()
    raw_df = ingestion.load_data()

    validator = DataValidation()
    validator.validate(raw_df)

    print("Data validation passed successfully.")