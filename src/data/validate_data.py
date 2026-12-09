"""Validation and source-data inspection summaries."""

from collections import Counter
from typing import Any, Iterable

import pandas as pd

from src.preprocessing.label_mapping import LABEL_IDS


def validate_source_dataset(
    frame: pd.DataFrame,
    *,
    language: str,
    required_columns: Iterable[str],
    text_column: str,
    label_column: str,
    allowed_labels: Iterable[str],
) -> dict[str, Any]:
    """Validate required schema and labels, then return non-destructive counts."""
    missing_columns = sorted(set(required_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(
            f"{language}: missing required columns: {', '.join(missing_columns)}"
        )

    missing_labels = int(frame[label_column].isna().sum())
    if missing_labels:
        raise ValueError(f"{language}: {missing_labels} rows have missing labels")

    observed_labels = set(frame[label_column].astype(str).unique())
    invalid_labels = sorted(observed_labels - set(allowed_labels))
    if invalid_labels:
        raise ValueError(f"{language}: unsupported labels: {invalid_labels}")

    text = frame[text_column]
    return {
        "language": language,
        "rows": int(len(frame)),
        "missing_text": int(text.isna().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_text_rows": int(text.duplicated().sum()),
        "label_counts": dict(Counter(frame[label_column].astype(str))),
        "columns": list(frame.columns),
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
    }


def validate_unified_dataset(frame: pd.DataFrame) -> None:
    """Ensure the combined frame has the required schema and valid labels."""
    required_columns = {"text", "label", "language", "source_dataset"}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Unified dataset is missing columns: {missing_columns}")
    if frame["label"].isna().any():
        raise ValueError("Unified dataset contains missing labels")

    labels = set(frame["label"].unique())
    if not labels <= set(LABEL_IDS):
        raise ValueError(f"Unified dataset contains invalid labels: {sorted(labels)}")
