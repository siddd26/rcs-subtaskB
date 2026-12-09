"""Build and export row-level test predictions for manual error analysis."""

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd


from src.preprocessing.label_mapping import LABEL_IDS

# Outcome subsets for the Subtask B classes: 0 NOT_HATE, 1 IMPLICIT_HATE, 2 EXPLICIT_HATE.
_ERROR_CATEGORIES = {
    "missed_hate": lambda true, pred: (true > 0) & (pred == 0),
    "false_alarms": lambda true, pred: (true == 0) & (pred > 0),
    "hate_type_confusions": lambda true, pred: (true > 0) & (pred > 0) & (true != pred),
    "correct_predictions": lambda true, pred: true == pred,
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
    if frame["label"].isna().any() or not set(frame["label"].astype(int)) <= set(LABEL_IDS):
        raise ValueError(f"True labels must be in {list(LABEL_IDS)}")
    if not set(predicted_labels) <= set(LABEL_IDS):
        raise ValueError(f"Predicted labels must be in {list(LABEL_IDS)}")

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
    """Return missed-hate, false-alarm, hate-type-confusion, and correct subsets."""
    required = {"true_label", "predicted_label"}
    missing_columns = required - set(predictions.columns)
    if missing_columns:
        raise ValueError(
            f"Prediction results are missing columns: {sorted(missing_columns)}"
        )
    true = predictions["true_label"].astype(int)
    pred = predictions["predicted_label"].astype(int)
    return {
        name: predictions.loc[select(true, pred)].copy()
        for name, select in _ERROR_CATEGORIES.items()
    }


def write_error_analysis(predictions: pd.DataFrame, output_directory: Path) -> None:
    """Write all predictions and the four outcome subsets."""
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
