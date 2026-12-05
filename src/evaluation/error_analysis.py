"""Build and export row-level test predictions for manual error analysis."""

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd


_ERROR_CATEGORIES = {
    "false_positives": (0, 1),
    "false_negatives": (1, 0),
    "correct_hate_predictions": (1, 1),
    "correct_non_hate_predictions": (0, 0),
}


def build_prediction_frame(
    frame: pd.DataFrame,
    predicted_labels: Sequence[int],
    confidences: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Create aligned original/processed comment predictions and outcomes."""
    required = {
        "text",
        "model_text",
        "label",
        "language",
        "source_dataset",
        "source_id",
    }
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Prediction data is missing columns: {sorted(missing_columns)}")
    if len(frame) != len(predicted_labels):
        raise ValueError("Prediction rows and labels must have equal lengths")
    if confidences is not None and len(frame) != len(confidences):
        raise ValueError("Prediction rows and confidences must have equal lengths")
    if frame["label"].isna().any() or not set(frame["label"].astype(int)) <= {0, 1}:
        raise ValueError("True labels must be binary (0 or 1)")
    if not set(predicted_labels) <= {0, 1}:
        raise ValueError("Predicted labels must be binary (0 or 1)")

    confidence_values = (
        list(confidences) if confidences is not None else [np.nan] * len(frame)
    )
    result = pd.DataFrame(
        {
            "original_text": frame["text"].astype(str).to_numpy(),
            "processed_text": frame["model_text"].astype(str).to_numpy(),
            "true_label": frame["label"].astype(int).to_numpy(),
            "predicted_label": list(predicted_labels),
            "language": frame["language"].astype(str).to_numpy(),
            "source_dataset": frame["source_dataset"].astype(str).to_numpy(),
            "source_id": frame["source_id"].astype(str).to_numpy(),
            "prediction_confidence": confidence_values,
        }
    )
    return result


def categorize_predictions(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return false-positive, false-negative, and correct-prediction subsets."""
    required = {"true_label", "predicted_label"}
    missing_columns = required - set(predictions.columns)
    if missing_columns:
        raise ValueError(
            f"Prediction results are missing columns: {sorted(missing_columns)}"
        )
    return {
        name: predictions.loc[
            (predictions["true_label"] == true_label)
            & (predictions["predicted_label"] == predicted_label)
        ].copy()
        for name, (true_label, predicted_label) in _ERROR_CATEGORIES.items()
    }


def write_error_analysis(predictions: pd.DataFrame, output_directory: Path) -> None:
    """Write all predictions and the four required outcome subsets."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(
        output_directory / "test_predictions.csv",
        index=False,
        encoding="utf-8",
    )
    for name, subset in categorize_predictions(predictions).items():
        subset.to_csv(
            output_directory / f"{name}.csv",
            index=False,
            encoding="utf-8",
        )
