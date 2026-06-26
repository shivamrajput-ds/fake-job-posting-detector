import sys
from pathlib import Path
from typing import Any, Dict

import yaml

from src.exception import FakeJobException
from src.logger import logger


# ---------------------------------------------------------------------
# Config Loader
# ---------------------------------------------------------------------

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load project configuration from a YAML file.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.

    Returns
    -------
    Dict[str, Any]
        Loaded configuration dictionary.
    """
    try:
        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if config is None:
            raise ValueError(f"Configuration file is empty: {config_path}")

        required_sections = [
            "project",
            "paths",
            "features",
            "tfidf",
            "model",
            "mlflow",
        ]

        missing_sections = [
            section for section in required_sections if section not in config
        ]

        if missing_sections:
            raise ValueError(
                f"Missing required config sections: {missing_sections}"
            )

        logger.info(f"Configuration loaded successfully from: {config_path}")

        return config

    except Exception as e:
        raise FakeJobException(e, sys)


# Global config object used across the project
config = load_config()


# ---------------------------------------------------------------------
# Manual Test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    print(config)