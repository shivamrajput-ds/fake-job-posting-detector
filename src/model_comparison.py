import sys
from pathlib import Path
from typing import Dict

import mlflow
import mlflow.sklearn
import pandas as pd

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
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config_loader import config
from src.data_ingestion import DataIngestion
from src.data_validation import DataValidation
from src.exception import FakeJobException
from src.feature_engineering import FeatureEngineering
from src.logger import logger
from src.preprocessing import DataPreprocessor
from src.utils import save_json


# ---------------------------------------------------------------------
# Metric Calculation
# ---------------------------------------------------------------------

def get_scores(model: Pipeline, X_test, y_test) -> Dict:
    """
    Calculate evaluation metrics for a trained model pipeline.

    For models with predict_proba, probability scores are used for ROC-AUC.
    For models without predict_proba, decision_function scores are used.
    """
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = model.decision_function(X_test)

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
        "roc_auc": roc_auc_score(y_test, y_score),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    return metrics


# ---------------------------------------------------------------------
# Data Preparation
# ---------------------------------------------------------------------

def prepare_data():
    """
    Run the same data pipeline used for final model training.

    Steps:
    1. Data ingestion
    2. Data validation
    3. Preprocessing
    4. Feature engineering
    5. Train-test split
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
# Model Comparison
# ---------------------------------------------------------------------

def run_model_comparison() -> pd.DataFrame:
    """
    Compare multiple baseline machine learning models using the same TF-IDF
    representation.

    Compared models:
    - Multinomial Naive Bayes
    - Logistic Regression
    - LinearSVC

    Results are saved to artifacts/model_comparison.json.
    """
    try:
        logger.info("Model comparison started.")

        artifact_dir = Path(config["paths"]["artifact_dir"])
        artifact_dir.mkdir(parents=True, exist_ok=True)

        X_train, X_test, y_train, y_test = prepare_data()

        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        mlflow.set_experiment("Fake Job Model Comparison")

        tfidf_params = {
            "max_features": config["tfidf"]["max_features"],
            "min_df": config["tfidf"]["min_df"],
            "max_df": config["tfidf"]["max_df"],
            "ngram_range": tuple(config["tfidf"]["ngram_range"]),
            "stop_words": config["tfidf"]["stop_words"],
        }

        models = {
            "MultinomialNB": MultinomialNB(),
            "LogisticRegression": LogisticRegression(
                class_weight=config["model"]["class_weight"],
                max_iter=config["model"]["max_iter"],
                solver=config["model"]["solver"],
                C=config["model"]["C"],
                random_state=config["project"]["random_state"],
            ),
            "LinearSVC": LinearSVC(
                class_weight=config["model"]["class_weight"],
                C=config["model"]["C"],
                random_state=config["project"]["random_state"],
            ),
        }

        results = []

        for model_name, classifier in models.items():
            logger.info(f"Training model: {model_name}")

            pipeline = Pipeline(
                steps=[
                    (
                        "tfidf",
                        TfidfVectorizer(**tfidf_params),
                    ),
                    (
                        "classifier",
                        classifier,
                    ),
                ]
            )

            pipeline.fit(X_train, y_train)

            metrics = get_scores(pipeline, X_test, y_test)

            result = {
                "model_name": model_name,
                **metrics,
            }

            results.append(result)

            with mlflow.start_run(run_name=model_name):
                mlflow.log_param("model_name", model_name)

                for key, value in tfidf_params.items():
                    mlflow.log_param(f"tfidf_{key}", str(value))

                if model_name in ["LogisticRegression", "LinearSVC"]:
                    mlflow.log_param("C", config["model"]["C"])
                    mlflow.log_param(
                        "class_weight",
                        config["model"]["class_weight"],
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

                mlflow.sklearn.log_model(
                    sk_model=pipeline,
                    artifact_path="model",
                )

            logger.info(f"{model_name} metrics: {metrics}")

        results_df = pd.DataFrame(results)

        results_df = results_df.sort_values(
            by="fraud_f1",
            ascending=False,
        ).reset_index(drop=True)

        output_path = config["paths"].get(
            "model_comparison_path",
            "artifacts/model_comparison.json",
        )

        save_json(
            results_df.to_dict(orient="records"),
            output_path,
        )

        best_model = results_df.iloc[0]

        logger.info(f"Model comparison saved at: {output_path}")
        logger.info(f"Best comparison model: {best_model['model_name']}")

        print("\nMODEL COMPARISON RESULTS")
        print(results_df)

        print("\nBEST MODEL BY FRAUD F1")
        print(f"Model: {best_model['model_name']}")
        print(f"Fraud Precision: {best_model['fraud_precision']:.4f}")
        print(f"Fraud Recall: {best_model['fraud_recall']:.4f}")
        print(f"Fraud F1: {best_model['fraud_f1']:.4f}")
        print(f"ROC-AUC: {best_model['roc_auc']:.4f}")
        print(f"Confusion Matrix: {best_model['confusion_matrix']}")

        return results_df

    except Exception as e:
        raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Manual Run
# ---------------------------------------------------------------------

if __name__ == "__main__":
    run_model_comparison()