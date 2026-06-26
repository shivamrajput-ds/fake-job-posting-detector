from pathlib import Path

import yaml


def test_config_file_exists():
    config_path = Path("config.yaml")
    assert config_path.exists(), "config.yaml file is missing"


def test_config_has_required_sections():
    with open("config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    required_sections = [
        "project",
        "paths",
        "features",
        "tfidf",
        "model",
        "mlflow",
    ]

    for section in required_sections:
        assert section in config, f"Missing config section: {section}"


def test_config_paths_exist_or_are_valid_strings():
    with open("config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    paths = config["paths"]

    required_path_keys = [
        "raw_data_path",
        "processed_data_path",
        "model_dir",
        "artifact_dir",
        "log_dir",
        "model_path",
        "metrics_path",
    ]

    for key in required_path_keys:
        assert key in paths, f"Missing path key in config.yaml: {key}"
        assert isinstance(paths[key], str), f"{key} must be a string"


def test_feature_config_is_valid():
    with open("config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    features = config["features"]

    assert "target_column" in features
    assert "combined_text_column" in features
    assert "text_columns" in features

    assert features["target_column"] == "fraudulent"
    assert isinstance(features["text_columns"], list)
    assert len(features["text_columns"]) > 0