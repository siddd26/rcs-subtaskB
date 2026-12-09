"""Classification metrics shared by baseline training and final evaluation."""

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.preprocessing.label_mapping import LABEL_IDS


def classification_metrics(
    true_labels: Sequence[int],
    predicted_labels: Sequence[int],
) -> dict[str, Any]:
    """Calculate multiclass metrics; macro scores average over all classes."""
    if len(true_labels) == 0:
        raise ValueError("Cannot calculate metrics for an empty label sequence")
    if len(true_labels) != len(predicted_labels):
        raise ValueError("True and predicted labels must have equal lengths")
    labels = list(LABEL_IDS)
    if not set(true_labels) <= set(labels) or not set(predicted_labels) <= set(labels):
        raise ValueError(f"Evaluation labels must be in {labels}")

    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=labels,
        zero_division=0,
    )
    confusion = confusion_matrix(true_labels, predicted_labels, labels=labels)
    results: dict[str, Any] = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "confusion_matrix": confusion.tolist(),
    }
    for index, label in enumerate(labels):
        results[f"precision_class_{label}"] = float(precision[index])
        results[f"recall_class_{label}"] = float(recall[index])
        results[f"f1_class_{label}"] = float(f1[index])
        results[f"support_class_{label}"] = int(support[index])
    return results


def metrics_by_language(
    frame: pd.DataFrame,
    predicted_labels: Sequence[int],
) -> dict[str, dict[str, Any]]:
    """Calculate overall and per-language metrics for aligned predictions."""
    required = {"label", "language"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Evaluation data is missing columns: {sorted(missing_columns)}")
    if len(frame) != len(predicted_labels):
        raise ValueError("Evaluation rows and predictions must have equal lengths")

    results = {
        "overall": classification_metrics(
            frame["label"].tolist(),
            list(predicted_labels),
        )
    }
    for language in sorted(frame["language"].unique()):
        mask = frame["language"].eq(language).to_numpy()
        positions = np.flatnonzero(mask)
        results[str(language)] = classification_metrics(
            frame.iloc[positions]["label"].tolist(),
            [predicted_labels[position] for position in positions],
        )
    return results
