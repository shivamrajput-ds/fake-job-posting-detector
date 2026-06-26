import sys
from typing import Dict, List, Tuple

import mlflow
import mlflow.sklearn

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config_loader import config
from src.data_ingestion import DataIngestion
from src.data_validation import DataValidation
from src.exception import FakeJobException
from src.feature_engineering import FeatureEngineering
from src.logger import logger
from src.preprocessing import DataPreprocessor
from src.utils import save_json, save_pickle


# ---------------------------------------------------------------------
# MLflow Tuning Configuration
# ---------------------------------------------------------------------

PARAM_GRID: List[Dict] = [
    {
        "max_features": 50000,
        "min_df": 2,
        "max_df": 0.95,
        "ngram_range": (1, 2),
        "C": 1.0,
        "solver": "liblinear",
    },
    {
        "max_features": 70000,
        "min_df": 2,
        "max_df": 0.95,
        "ngram_range": (1, 2),
        "C": 2.0,
        "solver": "liblinear",
    },
    {
        "max_features": 70000,
        "min_df": 3,
        "max_df": 0.95,
        "ngram_range": (1, 2),
        "C": 2.0,
        "solver": "liblinear",
    },
    {
        "max_features": 50000,
        "min_df": 2,
        "max_df": 0.90,
        "ngram_range": (1, 2),
        "C": 2.0,
        "solver": "liblinear",
    },
    {
        "max_features": 70000,
        "min_df": 2,
        "max_df": 0.95,
        "ngram_range": (1, 1),
        "C": 2.0,
        "solver": "liblinear",
    },
    {
        "max_features": 70000,
        "min_df": 2,
        "max_df": 0.95,
        "ngram_range": (1, 2),
        "C": 5.0,
        "solver": "liblinear",
    },
]


# ---------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------

def build_model(params: Dict) -> Pipeline:
    """
    Build TF-IDF + Logistic Regression pipeline using given parameters.
    """
    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=params["max_features"],
                    min_df=params["min_df"],
                    max_df=params["max_df"],
                    ngram_range=params["ngram_range"],
                    stop_words=config["tfidf"]["stop_words"],
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight=config["model"]["class_weight"],
                    max_iter=config["model"]["max_iter"],
                    solver=params["solver"],
                    C=params["C"],
                    random_state=config["project"]["random_state"],
                ),
            ),
        ]
    )

    return model


def calculate_metrics(y_test, y_pred, y_proba) -> Dict:
    """
    Calculate model evaluation metrics.
    """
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
    }

    return metrics


def prepare_training_data() -> Tuple:
    """
    Run ingestion, validation, preprocessing, and feature engineering.
    """
    raw_df = DataIngestion().load_data()
    DataValidation().validate(raw_df)

    processed_df = DataPreprocessor().preprocess(raw_df)
    featured_df = FeatureEngineering().create_features(processed_df)

    X = featured_df[config["features"]["combined_text_column"]]
    y = featured_df[config["features"]["target_column"]]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["project"]["test_size"],
        random_state=config["project"]["random_state"],
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------
# Main MLflow Tuning Function
# ---------------------------------------------------------------------

def run_mlflow_tuning():
    """
    Run MLflow experiments for TF-IDF + Logistic Regression tuning.

    The best model is selected using Fraud F1-score and saved to the
    configured model path.
    """
    try:
        logger.info("MLflow tuning started.")

        X_train, X_test, y_train, y_test = prepare_training_data()

        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["mlflow"]["experiment_name"])

        best_f1 = -1.0
        best_model = None
        best_metrics = None
        best_params = None
        best_confusion_matrix = None

        for run_number, params in enumerate(PARAM_GRID, start=1):
            run_name = f"tfidf_lr_run_{run_number}"

            with mlflow.start_run(run_name=run_name):
                logger.info(f"Running MLflow experiment: {run_name}")
                logger.info(f"Parameters: {params}")

                model = build_model(params)
                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1]

                metrics = calculate_metrics(y_test, y_pred, y_proba)
                cm = confusion_matrix(y_test, y_pred).tolist()

                mlflow.log_params(params)
                mlflow.log_param("class_weight", config["model"]["class_weight"])
                mlflow.log_param("test_size", config["project"]["test_size"])
                mlflow.log_param("random_state", config["project"]["random_state"])

                mlflow.log_metrics(metrics)

                mlflow.log_dict(
                    {"confusion_matrix": cm},
                    "confusion_matrix.json",
                )

                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="model",
                )

                logger.info(f"Metrics: {metrics}")
                logger.info(f"Confusion Matrix: {cm}")

                if metrics["fraud_f1"] > best_f1:
                    best_f1 = metrics["fraud_f1"]
                    best_model = model
                    best_metrics = metrics
                    best_params = params
                    best_confusion_matrix = cm

        if best_model is None:
            raise ValueError("No best model found during MLflow tuning.")

        save_pickle(best_model, config["paths"]["model_path"])

        tuning_summary = {
            "best_params": best_params,
            "best_metrics": best_metrics,
            "confusion_matrix": best_confusion_matrix,
            "selection_metric": "fraud_f1",
        }

        save_json(
            tuning_summary,
            "artifacts/mlflow_tuning_summary.json",
        )

        logger.info("Best model saved successfully.")
        logger.info(f"Best Params: {best_params}")
        logger.info(f"Best Metrics: {best_metrics}")
        logger.info(f"Best Confusion Matrix: {best_confusion_matrix}")

        print("\nBEST PARAMS:")
        print(best_params)

        print("\nBEST METRICS:")
        print(best_metrics)

        print("\nCONFUSION MATRIX:")
        print(best_confusion_matrix)

        return best_params, best_metrics

    except Exception as e:
        raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Manual Run
# ---------------------------------------------------------------------

if __name__ == "__main__":
    run_mlflow_tuning()