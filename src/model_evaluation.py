import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config_loader import config
from src.exception import FakeJobException
from src.logger import logger
from src.utils import save_json


# ---------------------------------------------------------------------
# Model Evaluation Component
# ---------------------------------------------------------------------

class ModelEvaluation:
    """
    Model evaluation component responsible for evaluating the trained model,
    saving metrics, logging MLflow experiments, and storing evaluation reports.
    """

    def __init__(self):
        self.metrics_path = Path(config["paths"]["metrics_path"])
        self.classification_report_path = Path(
            config["paths"]["classification_report_path"]
        )

        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self.classification_report_path.parent.mkdir(parents=True, exist_ok=True)

    def evaluate(self, model, X_test: pd.Series, y_test: pd.Series) -> dict:
        """
        Evaluate trained model on test data.

        Parameters
        ----------
        model : sklearn Pipeline
            Trained TF-IDF + Logistic Regression pipeline.

        X_test : pd.Series
            Test text data.

        y_test : pd.Series
            True labels.

        Returns
        -------
        dict
            Evaluation metrics.
        """
        try:
            logger.info("Starting model evaluation...")

            y_pred = model.predict(X_test)

            if not hasattr(model, "predict_proba"):
                raise AttributeError(
                    "The selected model does not support predict_proba. "
                    "Probability output is required for ROC-AUC and API confidence score."
                )

            y_proba = model.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "fraud_precision": precision_score(
                    y_test,
                    y_pred,
                    pos_label=1,
                    zero_division=0,
                ),
                "fraud_recall": recall_score(
                    y_test,
                    y_pred,
                    pos_label=1,
                    zero_division=0,
                ),
                "fraud_f1": f1_score(
                    y_test,
                    y_pred,
                    pos_label=1,
                    zero_division=0,
                ),
                "roc_auc": roc_auc_score(y_test, y_proba),
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            }

            save_json(metrics, self.metrics_path)

            report = classification_report(
                y_test,
                y_pred,
                target_names=["Genuine Job", "Fake Job"],
                zero_division=0,
            )

            with open(self.classification_report_path, "w", encoding="utf-8") as file:
                file.write(report)

            mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
            mlflow.set_experiment(config["mlflow"]["experiment_name"])

            with mlflow.start_run(run_name="final_model_evaluation"):
                mlflow.log_params(
                    {
                        "tfidf_max_features": config["tfidf"]["max_features"],
                        "tfidf_min_df": config["tfidf"]["min_df"],
                        "tfidf_max_df": config["tfidf"]["max_df"],
                        "tfidf_ngram_range": str(tuple(config["tfidf"]["ngram_range"])),
                        "model_name": config["model"]["name"],
                        "class_weight": config["model"]["class_weight"],
                        "max_iter": config["model"]["max_iter"],
                        "solver": config["model"]["solver"],
                        "C": config["model"]["C"],
                        "test_size": config["project"]["test_size"],
                        "random_state": config["project"]["random_state"],
                    }
                )

                mlflow.log_metric("accuracy", metrics["accuracy"])
                mlflow.log_metric("fraud_precision", metrics["fraud_precision"])
                mlflow.log_metric("fraud_recall", metrics["fraud_recall"])
                mlflow.log_metric("fraud_f1", metrics["fraud_f1"])
                mlflow.log_metric("roc_auc", metrics["roc_auc"])

                mlflow.log_dict(
                    {"confusion_matrix": metrics["confusion_matrix"]},
                    "confusion_matrix.json",
                )

                mlflow.log_artifact(str(self.metrics_path))
                mlflow.log_artifact(str(self.classification_report_path))

                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="model",
                )

            logger.info("Classification Report:")
            logger.info("\n" + report)

            logger.info(f"Metrics saved at: {self.metrics_path}")
            logger.info(
                f"Classification report saved at: {self.classification_report_path}"
            )
            logger.info("MLflow logging completed successfully.")

            return metrics

        except Exception as e:
            raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Manual Test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    from src.data_ingestion import DataIngestion
    from src.data_validation import DataValidation
    from src.feature_engineering import FeatureEngineering
    from src.model_trainer import ModelTrainer
    from src.preprocessing import DataPreprocessor

    raw_df = DataIngestion().load_data()

    DataValidation().validate(raw_df)

    processed_df = DataPreprocessor().preprocess(raw_df)

    featured_df = FeatureEngineering().create_features(processed_df)

    model, X_test, y_test = ModelTrainer().train(featured_df)

    metrics = ModelEvaluation().evaluate(model, X_test, y_test)

    print(metrics)