import sys
from pathlib import Path

import pandas as pd

from src.config_loader import config
from src.exception import FakeJobException
from src.logger import logger


# ---------------------------------------------------------------------
# Data Ingestion Component
# ---------------------------------------------------------------------

class DataIngestion:
    """
    Data ingestion component responsible for loading the raw dataset.

    The raw dataset path is read from config.yaml.
    """

    def __init__(self):
        self.raw_data_path = Path(config["paths"]["raw_data_path"])

    def load_data(self) -> pd.DataFrame:
        """
        Load the raw fake job postings dataset from CSV.

        Returns
        -------
        pd.DataFrame
            Loaded raw dataset.

        Raises
        ------
        FakeJobException
            If the dataset file is missing, empty, or cannot be loaded.
        """
        try:
            logger.info(f"Loading dataset from: {self.raw_data_path}")

            if not self.raw_data_path.exists():
                raise FileNotFoundError(
                    f"Raw dataset not found at path: {self.raw_data_path}"
                )

            df = pd.read_csv(self.raw_data_path)

            if df.empty:
                raise ValueError("Loaded dataset is empty.")

            logger.info(f"Dataset loaded successfully. Shape: {df.shape}")

            return df

        except Exception as e:
            raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Manual Test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    ingestion = DataIngestion()
    data = ingestion.load_data()

    print(data.head())
    print(data.shape)