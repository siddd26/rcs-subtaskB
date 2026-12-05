"""Clean each configured dataset and write the preserved-text output."""

from pathlib import Path

import pandas as pd

from src.data.load_data import load_dataset_config, load_source_datasets
from src.data.validate_data import validate_source_dataset
from src.preprocessing.cleaning import clean_source_dataset


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "datasets.yaml"
OUTPUT_PATH = ROOT / "data" / "processed" / "multilingual_cleaned.csv"


def main() -> None:
    config = load_dataset_config(CONFIG_PATH)
    sources = load_source_datasets(config, ROOT)
    mapping = config["binary_label_mapping"]
    id_column = config["columns"]["identifier"]
    text_column = config["columns"]["text"]
    label_column = config["columns"]["hate_speech"]

    cleaned_parts = []
    reports = []
    for language, frame in sources.items():
        validate_source_dataset(
            frame,
            language=language,
            required_columns=config["required_source_columns"],
            text_column=text_column,
            label_column=label_column,
            allowed_labels=mapping.keys(),
        )
        source_name = Path(config["datasets"][language]["path"]).stem
        cleaned, report = clean_source_dataset(
            frame,
            language=language,
            source_dataset=source_name,
            identifier_column=id_column,
            text_column=text_column,
            label_column=label_column,
            label_mapping=mapping,
        )
        cleaned_parts.append(cleaned)
        reports.append((language, report))

    result = pd.concat(cleaned_parts, ignore_index=True)
    repeated = result.groupby(["language", "clean_text"]).size()
    within_language_rows = int(repeated[repeated > 1].sum())
    cross_language_counts = result.groupby("clean_text")["language"].nunique()
    cross_language_keys = cross_language_counts[cross_language_counts > 1].index
    cross_language_rows = int(result["clean_text"].isin(cross_language_keys).sum())
    duplicate_text_stats = {
        "within_language_rows": within_language_rows,
        "cross_language_rows": cross_language_rows,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Cleaned {len(result)} rows -> {OUTPUT_PATH}")
    for language, report in reports:
        print(
            f"{language}: {report['initial_rows']} -> {report['final_rows']} rows; "
            f"missing={report['missing_text']}, empty={report['empty_text']}, "
            f"exact duplicates removed={report['duplicate_rows_removed']}, "
            f"invalid labels={report['invalid_label_count']}"
        )
    print(
        "Repeated comment rows retained: "
        f"within language={duplicate_text_stats['within_language_rows']}, "
        f"across languages={duplicate_text_stats['cross_language_rows']}"
    )
    print("Final label counts by language:")
    print(result.groupby(["language", "label"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
