"""Select by validation macro-F1, then evaluate once on the held-out test split."""

import json
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

from src.data.prepare_training_data import attach_model_text
from src.evaluation.error_analysis import (
    build_prediction_frame,
    write_error_analysis,
)
from src.evaluation.metrics import metrics_by_language
from scripts.train_baselines import load_config


ROOT = Path(__file__).resolve().parents[1]


def select_best_model(validation_results: pd.DataFrame) -> tuple[str, float]:
    """Select the highest overall validation macro-F1, with a stable tie break."""
    required = {"model", "language", "macro_f1"}
    missing_columns = required - set(validation_results.columns)
    if missing_columns:
        raise ValueError(
            f"Validation results are missing columns: {sorted(missing_columns)}"
        )
    overall = validation_results.loc[validation_results["language"] == "overall"]
    if overall.empty:
        raise ValueError("Validation results must include overall metrics")
    if overall["model"].duplicated().any():
        raise ValueError("Validation results must contain one overall row per model")
    scores = pd.to_numeric(overall["macro_f1"], errors="raise")
    if not np.isfinite(scores).all():
        raise ValueError("Validation macro-F1 scores must be finite")
    ranked = overall.assign(macro_f1=scores).sort_values(
        ["macro_f1", "model"],
        ascending=[False, True],
        kind="mergesort",
    )
    best = ranked.iloc[0]
    return str(best["model"]), float(best["macro_f1"])


def predict_with_confidence(
    model: Any,
    texts: Sequence[str],
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Predict labels and, when supported, the confidence of each prediction."""
    predictions = np.asarray(model.predict(texts), dtype=np.int64)
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(texts), dtype=np.float64)
        if probabilities.ndim != 2 or probabilities.shape[0] != len(predictions):
            raise ValueError("Model returned invalid class probabilities")
        confidences = probabilities.max(axis=1)
        return predictions, confidences
    return predictions, None


def _metric_rows(
    model_name: str,
    metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for language, values in metrics.items():
        row = {"model": model_name, "language": language}
        row.update(
            {
                key: json.dumps(value) if key == "confusion_matrix" else value
                for key, value in values.items()
            }
        )
        rows.append(row)
    return rows


def build_evaluation_report(
    model_name: str,
    validation_macro_f1: float,
    metrics: dict[str, dict[str, Any]],
) -> str:
    """Render the selected model's measured test metrics and limitations."""
    overall = metrics["overall"]
    lines = [
        "# Held-out test evaluation",
        "",
        f"- Model selected using validation macro-F1: `{model_name}`",
        f"- Validation macro-F1: {validation_macro_f1:.4f}",
        "- The test split was not used for model selection or fitting.",
        "",
        "## Test metrics",
        "",
        "| Language | Rows | Accuracy | HATE precision | HATE recall | Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for language, values in metrics.items():
        rows = values["support_class_0"] + values["support_class_1"]
        lines.append(
            f"| {language} | {rows} | {values['accuracy']:.4f} "
            f"| {values['precision']:.4f} | {values['recall']:.4f} "
            f"| {values['macro_f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Confusion matrices and per-class precision, recall, F1, and support "
            "are recorded in `test_metrics.csv`.",
            "",
            f"The overall test set contains "
            f"{overall['support_class_0'] + overall['support_class_1']} comments. "
            "The Farsi-only estimate is especially uncertain because its test subset "
            "contains very few comments; it must not be interpreted as reliable "
            "standalone Farsi performance.",
            "",
            "This evaluation does not establish sarcasm detection as a capability. "
            "Review the exported false positives and false negatives for sarcasm, "
            "irony, emoji, informal spelling, abbreviations, and indirect hate speech.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    config = load_config()
    split_path = ROOT / config["data"]["split_path"]
    preprocessed_path = ROOT / config["data"]["preprocessed_path"]
    validation_path = ROOT / config["output"]["validation_results"]
    model_directory = ROOT / config["output"]["model_directory"]
    metrics_path = ROOT / config["output"]["test_metrics"]
    report_path = ROOT / config["output"]["evaluation_report"]
    prediction_directory = ROOT / config["output"]["prediction_directory"]

    validation_results = pd.read_csv(validation_path, encoding="utf-8")
    model_name, validation_macro_f1 = select_best_model(validation_results)
    model_path = model_directory / f"{model_name}.joblib"
    model = joblib.load(model_path)

    split_frame = pd.read_csv(split_path, keep_default_na=False, encoding="utf-8")
    preprocessed_frame = pd.read_csv(
        preprocessed_path,
        keep_default_na=False,
        encoding="utf-8",
    )
    frame = attach_model_text(
        split_frame,
        preprocessed_frame,
        config["data"]["text_column"],
    )
    test = frame.loc[frame["split"] == "test"].copy()
    if test.empty:
        raise ValueError("The test split contains no rows")

    predictions, confidence = predict_with_confidence(
        model,
        test[config["data"]["text_column"]].astype(str),
    )
    metrics = metrics_by_language(test, predictions)
    prediction_frame = build_prediction_frame(test, predictions, confidence)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_metric_rows(model_name, metrics)).to_csv(
        metrics_path,
        index=False,
        encoding="utf-8",
    )
    report_path.write_text(
        build_evaluation_report(model_name, validation_macro_f1, metrics),
        encoding="utf-8",
    )
    write_error_analysis(prediction_frame, prediction_directory)
    print(f"Selected {model_name} by validation macro-F1 {validation_macro_f1:.4f}.")
    print(f"Held-out test metrics -> {metrics_path}")
    print(f"Test evaluation report -> {report_path}")
    print(f"Error-analysis files -> {prediction_directory}")


if __name__ == "__main__":
    main()
