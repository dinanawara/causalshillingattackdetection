"""
Input/Output utilities for loading and saving data.

Handles JSON, CSV, and model output serialization.
"""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import numpy as np


def load_json(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load JSON data from file.

    Args:
        file_path: Path to JSON file

    Returns:
        Dictionary containing JSON data

    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If file is not valid JSON
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Dict[str, Any], file_path: Union[str, Path], indent: int = 2) -> None:
    """
    Save data to JSON file.

    Args:
        data: Dictionary to save
        file_path: Path to output file
        indent: JSON indentation level
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_csv(file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """
    Load CSV data from file.

    Args:
        file_path: Path to CSV file
        **kwargs: Additional arguments passed to pd.read_csv

    Returns:
        DataFrame containing CSV data
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    return pd.read_csv(file_path, **kwargs)


def save_csv(data: pd.DataFrame, file_path: Union[str, Path], **kwargs) -> None:
    """
    Save DataFrame to CSV file.

    Args:
        data: DataFrame to save
        file_path: Path to output file
        **kwargs: Additional arguments passed to pd.to_csv
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    data.to_csv(file_path, index=False, **kwargs)


def load_pickle(file_path: Union[str, Path]) -> Any:
    """
    Load pickled object from file.

    Args:
        file_path: Path to pickle file

    Returns:
        Unpickled object
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "rb") as f:
        return pickle.load(f)


def save_pickle(obj: Any, file_path: Union[str, Path]) -> None:
    """
    Save object to pickle file.

    Args:
        obj: Object to pickle
        file_path: Path to output file
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "wb") as f:
        pickle.dump(obj, f)


def load_model_output(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load model output (detection results, embeddings, etc.).

    Args:
        file_path: Path to model output file

    Returns:
        Dictionary containing model outputs
    """
    # TODO: Implement model output loading
    # This should handle various output formats (JSON, pickle, numpy arrays)
    file_path = Path(file_path)
    if file_path.suffix == ".json":
        return load_json(file_path)
    elif file_path.suffix == ".pkl":
        return load_pickle(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")


def save_model_output(
    data: Dict[str, Any],
    file_path: Union[str, Path],
    format: str = "json",
) -> None:
    """
    Save model output to file.

    Args:
        data: Model output data
        file_path: Path to output file
        format: Output format ("json" or "pkl")
    """
    # TODO: Implement model output saving
    # This should handle various output formats
    if format == "json":
        save_json(data, file_path)
    elif format == "pkl":
        save_pickle(data, file_path)
    else:
        raise ValueError(f"Unsupported format: {format}")

