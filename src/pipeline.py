import sys
from typing import Dict

from src.data_ingestion import DataIngestion
from src.data_validation import DataValidation
from src.exception import FakeJobException
from src.feature_engineering import FeatureEngineering
from src.logger import logger
from src.model_evaluation import ModelEvaluation
from src.model_trainer import ModelTrainer
from src.preprocessing import DataPreprocessor


# ---------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------

class TrainingPipeline:
    """
    End-to-end training pipeline for the Fake Job Posting Detector.

    Pipeline stages:
    1. Data ingestion
    2. Data validation
    3. Data preprocessing
    4. Feature engineering
    5. Model training
    6. Model evaluation
    """

    def run_pipeline(self) -> Dict:
        """
        Run the full training pipeline.

        Returns
        -------
        Dict
            Final evaluation metrics.
        """
        try:
            logger.info("Training pipeline started.")

            logger.info("Step 1/6: Data ingestion started.")
            raw_df = DataIngestion().load_data()
            logger.info("Step 1/6: Data ingestion completed.")

            logger.info("Step 2/6: Data validation started.")
            DataValidation().validate(raw_df)
            logger.info("Step 2/6: Data validation completed.")

            logger.info("Step 3/6: Data preprocessing started.")
            processed_df = DataPreprocessor().preprocess(raw_df)
            logger.info("Step 3/6: Data preprocessing completed.")

            logger.info("Step 4/6: Feature engineering started.")
            featured_df = FeatureEngineering().create_features(processed_df)
            logger.info("Step 4/6: Feature engineering completed.")

            logger.info("Step 5/6: Model training started.")
            model, X_test, y_test = ModelTrainer().train(featured_df)
            logger.info("Step 5/6: Model training completed.")

            logger.info("Step 6/6: Model evaluation started.")
            metrics = ModelEvaluation().evaluate(model, X_test, y_test)
            logger.info("Step 6/6: Model evaluation completed.")

            logger.info("Training pipeline completed successfully.")
            logger.info(f"Final metrics: {metrics}")

            return metrics

        except Exception as e:
            raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Manual Run
# ---------------------------------------------------------------------

if __name__ == "__main__":
    pipeline = TrainingPipeline()
    metrics = pipeline.run_pipeline()

    print("Training completed successfully.")
    print(metrics)