"""Reusable Exploratory Data Analysis (EDA) helper functions."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd


def load_data(file_path: str) -> pd.DataFrame:
    """Safely load a CSV file into a pandas DataFrame.

    Args:
        file_path: Path to the CSV file to load.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file exists but cannot be parsed as CSV.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Path is not a file: {file_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 — surface parse errors clearly
        raise ValueError(f"Failed to load CSV at {file_path}: {exc}") from exc

    return df


def get_missing_values_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing-value counts and percentages for columns with nulls.

    Args:
        df: Input DataFrame to analyze.

    Returns:
        DataFrame with columns ``missing_count`` and ``missing_percentage``,
        indexed by column name, sorted by descending missing count.
        Empty DataFrame if there are no missing values.
    """
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)

    report = pd.DataFrame(
        {
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
        }
    )
    report = report[report["missing_count"] > 0].sort_values(
        by="missing_count",
        ascending=False,
    )
    return report


def categorize_features(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Split DataFrame columns into numerical and categorical lists.

    Numerical columns include integer and float dtypes.
    Categorical columns include object, category, and boolean dtypes.

    Args:
        df: Input DataFrame whose columns will be classified.

    Returns:
        A tuple of ``(numerical_columns, categorical_columns)``.
    """
    numerical_columns: List[str] = df.select_dtypes(
        include=["number"]
    ).columns.tolist()
    categorical_columns: List[str] = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    return numerical_columns, categorical_columns
