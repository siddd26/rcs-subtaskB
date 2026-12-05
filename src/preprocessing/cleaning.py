"""Conservative text cleaning that preserves original comments."""

import re
from collections.abc import Mapping
from typing import Any, Optional

import pandas as pd

from src.preprocessing.label_mapping import map_hate_speech_labels


def clean_text(value: Any) -> Optional[str]:
    """Collapse whitespace and trim edges without changing other characters."""
    if pd.isna(value):
        return None
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    return cleaned or None


def clean_source_dataset(
    frame: pd.DataFrame,
    *,
    language: str,
    source_dataset: str,
    identifier_column: str,
    text_column: str,
    label_column: str,
    label_mapping: Mapping[str, int],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean one source while retaining original text and distinct source IDs."""
    initial_rows = len(frame)
    missing_text = int(frame[text_column].isna().sum())
    cleaned_all = frame[text_column].map(clean_text)
    empty_text = int((cleaned_all.isna() & frame[text_column].notna()).sum())

    duplicate_rows = int(frame.duplicated().sum())
    deduplicated = frame.loc[~frame.duplicated(keep="first")].copy()
    cleaned = deduplicated[text_column].map(clean_text)
    nonempty = cleaned.notna()
    retained = deduplicated.loc[nonempty].copy()
    retained_clean_text = cleaned.loc[nonempty]
    labels = map_hate_speech_labels(retained[label_column], label_mapping)

    result = pd.DataFrame(
        {
            "text": retained[text_column].to_numpy(),
            "clean_text": retained_clean_text.to_numpy(),
            "label": labels.to_numpy(),
            "language": language,
            "source_dataset": source_dataset,
            "source_id": retained[identifier_column].to_numpy(),
        }
    )
    report = {
        "initial_rows": int(initial_rows),
        "missing_text": missing_text,
        "empty_text": empty_text,
        "duplicate_rows_removed": duplicate_rows,
        "invalid_label_count": 0,
        "final_rows": int(len(result)),
    }
    return result, report
