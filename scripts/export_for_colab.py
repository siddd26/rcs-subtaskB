"""Export the GPU-training CSV (comment, video context, label, split)."""

from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from scripts.preprocess_text import CONFIG_PATH as PREPROCESSING_CONFIG_PATH
from scripts.preprocess_text import load_abbreviation_dictionaries
from src.data.load_data import load_dataset_config, load_source_datasets
from src.data.prepare_training_data import attach_model_text, build_context_frame
from src.preprocessing.text_preprocessing import preprocess_text


ROOT = Path(__file__).resolve().parents[1]
SPLIT_PATH = ROOT / "data" / "processed" / "multilingual_split.csv"
PREPROCESSED_PATH = ROOT / "data" / "processed" / "multilingual_preprocessed.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "multilingual_colab.csv"
DATASET_CONFIG_PATH = ROOT / "configs" / "datasets.yaml"
EXPORT_COLUMNS = [
    "text",
    "clean_text",
    "model_text",
    "context_text",
    "label",
    "language",
    "source_dataset",
    "split",
]


def build_colab_export(
    split_frame: pd.DataFrame,
    preprocessed_frame: pd.DataFrame,
    context_frame: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Combine stable split assignments with all text forms, context and provenance."""
    frame = attach_model_text(split_frame, preprocessed_frame, "model_text")
    if context_frame is None:
        frame["context_text"] = ""
    else:
        frame = frame.merge(
            context_frame[["language", "source_id", "context_text"]],
            on=["language", "source_id"],
            how="left",
            validate="one_to_one",
            sort=False,
        )
        if frame["context_text"].isna().any():
            raise ValueError("Every exported row must have a context record")
    missing_columns = set(EXPORT_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Colab export is missing columns: {sorted(missing_columns)}")
    if frame[EXPORT_COLUMNS].isna().any().any():
        raise ValueError("Colab export fields must not contain missing values")
    if not set(frame["label"].astype(int)) <= {0, 1, 2}:
        raise ValueError("Colab labels must be 0, 1, or 2")
    if not set(frame["split"]) <= {"train", "validation", "test"}:
        raise ValueError("Colab split values must be train, validation, or test")
    if not set(frame["language"]) <= {"en", "it", "nl", "fa"}:
        raise ValueError("Colab language values must be en, it, nl, or fa")

    export = frame[EXPORT_COLUMNS].copy()
    export["label"] = export["label"].astype(int)
    return export


def main() -> None:
    split_frame = pd.read_csv(SPLIT_PATH, keep_default_na=False, encoding="utf-8")
    preprocessed_frame = pd.read_csv(
        PREPROCESSED_PATH,
        keep_default_na=False,
        encoding="utf-8",
    )
    dataset_config = load_dataset_config(DATASET_CONFIG_PATH)
    preprocessing_config = yaml.safe_load(
        PREPROCESSING_CONFIG_PATH.read_text(encoding="utf-8")
    )
    dictionaries = load_abbreviation_dictionaries()

    def preprocess(text: str, language: str) -> str:
        settings = {
            **preprocessing_config["defaults"],
            **preprocessing_config.get("languages", {}).get(language, {}),
        }
        return preprocess_text(
            text,
            language,
            settings,
            abbreviations=dictionaries.get(language, {}),
            spelling_corrections=preprocessing_config.get(
                "spelling_corrections", {}
            ).get(language, {}),
        )

    context_frame = build_context_frame(
        load_source_datasets(dataset_config, ROOT), dataset_config, preprocess
    )
    export = build_colab_export(split_frame, preprocessed_frame, context_frame)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    export.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Exported {len(export)} rows to {OUTPUT_PATH}")
    print("Rows by split and language:")
    print(export.groupby(["split", "language"]).size().to_string())


if __name__ == "__main__":
    main()
