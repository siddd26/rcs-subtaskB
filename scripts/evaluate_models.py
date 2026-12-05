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
    validation_results: pd.DataFrame,
    metrics: dict[str, dict[str, Any]],
) -> str:
    """Render aggregate validation and test results for research review."""
    overall = metrics["overall"]
    validation_languages = validation_results.loc[
        validation_results["language"] != "overall"
    ].copy()
    validation_languages["rows"] = (
        validation_languages["support_class_0"]
        + validation_languages["support_class_1"]
    )
    farsi_validation_support = validation_languages.loc[
        validation_languages["language"] == "fa",
        ["support_class_0", "support_class_1"],
    ].drop_duplicates()
    if len(farsi_validation_support) > 1:
        raise ValueError("Farsi validation support differs between baseline models")
    if farsi_validation_support.empty:
        farsi_validation_rows = 0
    else:
        farsi_validation_rows = int(farsi_validation_support.sum(axis=1).iloc[0])
    farsi_test = metrics.get("fa")
    if farsi_test is None:
        farsi_limitation = "No Farsi test subset is present in this evaluation."
    else:
        farsi_test_rows = farsi_test["support_class_0"] + farsi_test["support_class_1"]
        farsi_limitation = (
            f"The Farsi test subset has only {farsi_test_rows} comments "
            f"({farsi_test['support_class_0']} NOT_HATE and "
            f"{farsi_test['support_class_1']} HATE); its score is highly uncertain "
            "and is not reliable standalone evidence of Farsi performance."
        )
    lines = [
        "# Traditional baseline results",
        "",
        "Six CPU TF-IDF baselines were fit on the training split and compared on "
        "validation data. Macro-F1 is the primary comparison metric and model "
        "selection criterion; accuracy and class-specific metrics are supporting "
        "measures. The highest overall validation macro-F1 selected the "
        "candidate evaluated once on the held-out test split. The test split was "
        "not used for fitting or model selection.",
        "",
        "HATE precision, recall, and F1 use HATE (label 1) as the positive class. "
        "Macro-F1 is the unweighted mean of the NOT_HATE and HATE F1 scores.",
        "",
        "## Validation comparison",
        "",
        "| Model | TF-IDF features | Macro-F1 | Accuracy | HATE precision | HATE recall |",
        "|---|---|---:|---:|---:|---:|",
    ]
    validation_overall = validation_results.loc[
        validation_results["language"] == "overall"
    ].sort_values(["macro_f1", "model"], ascending=[False, True])
    model_names = {
        "logistic_regression": "Logistic Regression",
        "linear_svm": "Linear SVM",
        "complement_nb": "Complement Naive Bayes",
    }
    for row in validation_overall.itertuples(index=False):
        base_name, feature_name = row.model.rsplit("_", maxsplit=1)
        feature_label = {
            "word": "Word unigrams/bigrams",
            "character": "Character 3-5-grams",
        }[feature_name]
        lines.append(
            f"| {model_names[base_name]} | {feature_label} | {row.macro_f1:.4f} "
            f"| {row.accuracy:.4f} | {row.precision:.4f} | {row.recall:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Selected model: `{model_name}` (validation macro-F1 "
            f"{validation_macro_f1:.4f}). Per-language validation scores are "
            f"reported below; Farsi has {farsi_validation_rows} validation comments.",
            "",
            "## Per-language validation metrics",
            "",
            "| Language | Model | Rows | Macro-F1 | NOT_HATE F1 | HATE F1 | Accuracy | HATE precision | HATE recall |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    validation_languages = validation_languages.sort_values(
        ["language", "macro_f1", "model"],
        ascending=[True, False, True],
    )
    for row in validation_languages.itertuples(index=False):
        base_name, feature_name = row.model.rsplit("_", maxsplit=1)
        lines.append(
            f"| {row.language} | {model_names[base_name]} "
            f"({feature_name}) | {row.rows} | {row.macro_f1:.4f} "
            f"| {row.f1_class_0:.4f} | {row.f1_class_1:.4f} "
            f"| {row.accuracy:.4f} | {row.precision:.4f} | {row.recall:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Held-out test metrics",
            "",
            "| Language | Rows | Macro-F1 | Accuracy | HATE precision | HATE recall |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for language, values in metrics.items():
        rows = values["support_class_0"] + values["support_class_1"]
        lines.append(
            f"| {language} | {rows} | {values['macro_f1']:.4f} "
            f"| {values['accuracy']:.4f} | {values['precision']:.4f} "
            f"| {values['recall']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Held-out test per-class metrics",
            "",
            "| Language | Class | F1 | Precision | Recall | Support |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for language, values in metrics.items():
        for label, class_name in ((0, "NOT_HATE"), (1, "HATE")):
            lines.append(
                f"| {language} | {class_name} "
                f"| {values[f'f1_class_{label}']:.4f} "
                f"| {values[f'precision_class_{label}']:.4f} "
                f"| {values[f'recall_class_{label}']:.4f} "
                f"| {values[f'support_class_{label}']} |"
            )
    lines.extend(
        [
            "",
            "## Held-out test confusion matrices",
            "",
            "Rows are true labels and columns are predicted labels, ordered "
            "NOT_HATE then HATE.",
            "",
            "| Language | True negatives | False positives | False negatives | True positives |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for language, values in metrics.items():
        confusion = values["confusion_matrix"]
        lines.append(
            f"| {language} | {confusion[0][0]} | {confusion[0][1]} "
            f"| {confusion[1][0]} | {confusion[1][1]} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            f"The overall test set contains "
            f"{overall['support_class_0'] + overall['support_class_1']} comments.",
            farsi_limitation,
            "",
            "These results describe this dataset partition and do not establish "
            "generalization to other datasets or sarcasm detection as a capability. "
            "Sarcasm, irony, emoji, informal spelling, abbreviations, and indirect "
            "hate speech remain appropriate targets for qualitative error review.",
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
        build_evaluation_report(
            model_name,
            validation_macro_f1,
            validation_results,
            metrics,
        ),
        encoding="utf-8",
    )
    write_error_analysis(prediction_frame, prediction_directory)
    print(f"Selected {model_name} by validation macro-F1 {validation_macro_f1:.4f}.")
    print(f"Held-out test metrics -> {metrics_path}")
    print(f"Test evaluation report -> {report_path}")
    print(f"Error-analysis files -> {prediction_directory}")


if __name__ == "__main__":
    main()
