"""Train TF-IDF baselines on the training split and compare on validation."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml

from src.evaluation.metrics import metrics_by_language
from src.models.traditional_models import build_experiments


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "model_config.yaml"


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Model configuration must be a mapping: {CONFIG_PATH}")
    return config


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


def _result_rows(
    model_name: str,
    metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for language, values in metrics.items():
        row = {
            "model": model_name,
            "language": language,
        }
        row.update(
            {
                key: json.dumps(value) if key == "confusion_matrix" else value
                for key, value in values.items()
            }
        )
        rows.append(row)
    return rows


def main() -> None:
    config = load_config()
    split_path = ROOT / config["data"]["split_path"]
    preprocessed_path = ROOT / config["data"]["preprocessed_path"]
    results_path = ROOT / config["output"]["validation_results"]
    model_directory = ROOT / config["output"]["model_directory"]
    text_column = config["data"]["text_column"]

    split_frame = pd.read_csv(split_path, keep_default_na=False, encoding="utf-8")
    preprocessed_frame = pd.read_csv(
        preprocessed_path,
        keep_default_na=False,
        encoding="utf-8",
    )
    frame = attach_model_text(split_frame, preprocessed_frame, text_column)
    training = frame.loc[frame["split"] == "train"]
    validation = frame.loc[frame["split"] == "validation"]
    if training.empty or validation.empty:
        raise ValueError("Both training and validation rows are required")

    model_directory.mkdir(parents=True, exist_ok=True)
    result_rows = []
    experiments = build_experiments(config)
    for model_name, model in experiments.items():
        model.fit(
            training[text_column].astype(str),
            training["label"].astype(int),
        )
        predictions = model.predict(validation[text_column].astype(str))
        scores = metrics_by_language(validation, predictions)
        result_rows.extend(_result_rows(model_name, scores))
        joblib.dump(model, model_directory / f"{model_name}.joblib")

    results_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result_rows).to_csv(results_path, index=False, encoding="utf-8")
    print(f"Trained {len(experiments)} baselines.")
    print(f"Validation metrics -> {results_path}")
    print(f"Model artifacts -> {model_directory}")


if __name__ == "__main__":
    main()
