from pathlib import Path


def test_model_artifact_exists():
    model_path = Path("models/fake_job_tfidf_logistic.pkl")
    assert model_path.exists(), (
        "Model artifact is missing. Run `python train.py` before running tests."
    )


def test_metrics_artifact_exists():
    metrics_path = Path("artifacts/metrics.json")
    assert metrics_path.exists(), (
        "metrics.json is missing. Run `python train.py` before running tests."
    )


def test_model_comparison_artifact_exists():
    comparison_path = Path("artifacts/model_comparison.json")
    assert comparison_path.exists(), (
        "model_comparison.json is missing. Run `python -m src.model_comparison` first."
    )