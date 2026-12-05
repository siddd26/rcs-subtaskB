"""Combine validated language datasets into the project-wide schema."""

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from src.data.validate_data import validate_source_dataset, validate_unified_dataset
from src.preprocessing.label_mapping import map_hate_speech_labels


def combine_datasets(
    datasets: Mapping[str, pd.DataFrame],
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """Create `text`, binary `label`, `language`, and `source_dataset` columns."""
    mapping = config["binary_label_mapping"]
    required_columns = config["required_source_columns"]
    text_column = config["columns"]["text"]
    label_column = config["columns"]["hate_speech"]
    combined: list[pd.DataFrame] = []

    for language, frame in datasets.items():
        if language not in config["datasets"]:
            raise ValueError(f"Language is not configured: {language}")
        validate_source_dataset(
            frame,
            language=language,
            required_columns=required_columns,
            text_column=text_column,
            label_column=label_column,
            allowed_labels=mapping.keys(),
        )

        source_name = Path(config["datasets"][language]["path"]).stem
        combined.append(
            pd.DataFrame(
                {
                    "text": frame[text_column].copy(),
                    "label": map_hate_speech_labels(frame[label_column], mapping),
                    "language": language,
                    "source_dataset": source_name,
                }
            )
        )

    if not combined:
        raise ValueError("No datasets were provided for combination")

    result = pd.concat(combined, ignore_index=True)
    validate_unified_dataset(result)
    return result
