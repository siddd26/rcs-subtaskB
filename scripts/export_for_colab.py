"""Export an upload-ready CSV for future Colab transformer experiments."""

from pathlib import Path

import pandas as pd

from src.data.prepare_training_data import attach_model_text


ROOT = Path(__file__).resolve().parents[1]
SPLIT_PATH = ROOT / "data" / "processed" / "multilingual_split.csv"
PREPROCESSED_PATH = ROOT / "data" / "processed" / "multilingual_preprocessed.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "multilingual_colab.csv"
EXPORT_COLUMNS = [
    "text",
    "clean_text",
    "model_text",
    "label",
    "language",
    "source_dataset",
    "split",
]


def build_colab_export(
    split_frame: pd.DataFrame,
    preprocessed_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Combine stable split assignments with all text forms and provenance."""
    frame = attach_model_text(split_frame, preprocessed_frame, "model_text")
    missing_columns = set(EXPORT_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Colab export is missing columns: {sorted(missing_columns)}")
    if frame[EXPORT_COLUMNS].isna().any().any():
        raise ValueError("Colab export fields must not contain missing values")
    if not set(frame["label"].astype(int)) <= {0, 1}:
        raise ValueError("Colab labels must be binary (0 or 1)")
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
    export = build_colab_export(split_frame, preprocessed_frame)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    export.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Exported {len(export)} rows to {OUTPUT_PATH}")
    print("Rows by split and language:")
    print(export.groupby(["split", "language"]).size().to_string())


if __name__ == "__main__":
    main()
