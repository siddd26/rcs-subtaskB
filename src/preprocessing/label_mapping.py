"""Explicit source-to-class label mapping for Subtask B (multiclass hate speech)."""

from collections.abc import Mapping

import pandas as pd

LABEL_IDS = (0, 1, 2)
LABEL_NAMES = {0: "NOT_HATE", 1: "IMPLICIT_HATE", 2: "EXPLICIT_HATE"}


def map_hate_speech_labels(
    labels: pd.Series,
    mapping: Mapping[str, int],
) -> pd.Series:
    """Map source `hate_speech` categories, rejecting any unmapped value."""
    mapped = labels.map(mapping)
    if mapped.isna().any():
        invalid = sorted(labels[mapped.isna()].astype(str).unique())
        raise ValueError(f"Unmapped hate_speech labels: {invalid}")

    invalid_targets = set(mapped.unique()) - set(LABEL_IDS)
    if invalid_targets:
        raise ValueError(
            f"Label mapping must produce only {list(LABEL_IDS)}: {invalid_targets}"
        )
    return mapped.astype("int8")
