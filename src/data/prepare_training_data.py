"""Join preprocessed model inputs to immutable split assignments."""

from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd

from src.preprocessing.cleaning import clean_text


def build_context_frame(
    source_datasets: Mapping[str, pd.DataFrame],
    dataset_config: Mapping[str, Any],
    preprocess: Callable[[str, str], str],
) -> pd.DataFrame:
    """Return `language`, `source_id`, `context_text` from each video's title and description.

    The task classifies comments using the video title and description as context.
    Both are whitespace-cleaned, joined as "title | description" and passed through the
    same model-text preprocessing as the comment (language of the comment's source).
    """
    identifier_column = dataset_config["columns"]["identifier"]
    rows = []
    for language, frame in source_datasets.items():
        for row in frame.itertuples(index=False):
            values = row._asdict()
            parts = [
                clean_text(values.get(column, "")) or ""
                for column in ("yt_title", "yt_description")
            ]
            context = " | ".join(part for part in parts if part)
            rows.append(
                {
                    "language": language,
                    "source_id": str(values[identifier_column]),
                    "context_text": preprocess(context, language) if context else "",
                }
            )
    result = pd.DataFrame(rows, columns=["language", "source_id", "context_text"])
    if result.duplicated(["language", "source_id"]).any():
        raise ValueError("Source IDs must be unique within each language")
    return result


def attach_model_text(
    split_frame: pd.DataFrame,
    preprocessed_frame: pd.DataFrame,
    text_column: str,
) -> pd.DataFrame:
    """Join model text without changing or re-creating split assignments."""
    keys = ["source_dataset", "source_id"]
    required_split = set(keys + ["split", "label", "language"])
    required_preprocessed = set(keys + [text_column, "label", "language"])
    missing_split = required_split - set(split_frame.columns)
    missing_preprocessed = required_preprocessed - set(preprocessed_frame.columns)
    if missing_split:
        raise ValueError(f"Split data is missing columns: {sorted(missing_split)}")
    if missing_preprocessed:
        raise ValueError(
            f"Preprocessed data is missing columns: {sorted(missing_preprocessed)}"
        )
    if split_frame.duplicated(keys).any() or preprocessed_frame.duplicated(keys).any():
        raise ValueError("Source dataset and source ID must uniquely identify each row")

    text_frame = preprocessed_frame[
        keys + [text_column, "label", "language"]
    ].rename(
        columns={
            "label": "preprocessed_label",
            "language": "preprocessed_language",
        }
    )
    result = split_frame.merge(
        text_frame,
        on=keys,
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if (
        len(result) != len(split_frame)
        or result[
            [text_column, "preprocessed_label", "preprocessed_language"]
        ].isna().any().any()
    ):
        raise ValueError("Every split row must have exactly one preprocessed record")

    labels_match = result["label"].astype(int).eq(
        result["preprocessed_label"].astype(int)
    )
    languages_match = result["language"].astype(str).eq(
        result["preprocessed_language"].astype(str)
    )
    if not labels_match.all() or not languages_match.all():
        raise ValueError("Preprocessed labels and languages must match the split rows")
    return result.drop(columns=["preprocessed_label", "preprocessed_language"])
