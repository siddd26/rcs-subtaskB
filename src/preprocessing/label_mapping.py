"""Explicit source-to-binary label mapping."""

from collections.abc import Mapping

import pandas as pd


def map_hate_speech_labels(
    labels: pd.Series,
    mapping: Mapping[str, int],
) -> pd.Series:
    """Map source `hate_speech` categories, rejecting any unmapped value."""
    mapped = labels.map(mapping)
    if mapped.isna().any():
        invalid = sorted(labels[mapped.isna()].astype(str).unique())
        raise ValueError(f"Unmapped hate_speech labels: {invalid}")

    invalid_targets = set(mapped.unique()) - {0, 1}
    if invalid_targets:
        raise ValueError(f"Binary label mapping must produce only 0 or 1: {invalid_targets}")
    return mapped.astype("int8")
