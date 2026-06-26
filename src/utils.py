import json
import pickle
import sys
from pathlib import Path
from typing import Any, Iterable, Union

from src.exception import FakeJobException
from src.logger import logger


PathLike = Union[str, Path]


# ---------------------------------------------------------------------
# Directory Utilities
# ---------------------------------------------------------------------

def create_directories(paths: Iterable[PathLike]) -> None:
    """
    Create directories if they do not already exist.
    """
    try:
        for path in paths:
            path = Path(path)
            path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Directory created/verified: {path}")

    except Exception as e:
        raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Pickle Utilities
# ---------------------------------------------------------------------

def save_pickle(obj: Any, file_path: PathLike) -> None:
    """
    Save a Python object as a pickle file.
    """
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        with open(file_path, "wb") as file:
            pickle.dump(obj, file)

        logger.info(f"Pickle file saved: {file_path}")

    except Exception as e:
        raise FakeJobException(e, sys)


def load_pickle(file_path: PathLike) -> Any:
    """
    Load a Python object from a pickle file.
    """
    try:
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Pickle file not found: {file_path}")

        with open(file_path, "rb") as file:
            obj = pickle.load(file)

        logger.info(f"Pickle file loaded: {file_path}")
        return obj

    except Exception as e:
        raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# JSON Utilities
# ---------------------------------------------------------------------

def save_json(data: Any, file_path: PathLike) -> None:
    """
    Save data as a JSON file.

    Supports dictionaries, lists, and other JSON-serializable objects.
    """
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

        logger.info(f"JSON file saved: {file_path}")

    except Exception as e:
        raise FakeJobException(e, sys)


def load_json(file_path: PathLike) -> Any:
    """
    Load data from a JSON file.
    """
    try:
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"JSON file not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        logger.info(f"JSON file loaded: {file_path}")
        return data

    except Exception as e:
        raise FakeJobException(e, sys)


# ---------------------------------------------------------------------
# Manual Test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    create_directories(["artifacts", "models", "logs"])

    sample_data = {
        "project": "Fake Job Posting Detector",
        "status": "testing",
    }

    save_json(sample_data, "artifacts/test.json")
    print(load_json("artifacts/test.json"))

    save_pickle(sample_data, "artifacts/test.pkl")
    print(load_pickle("artifacts/test.pkl"))