"""Clean each configured dataset and write the preserved-text output."""

from pathlib import Path

import pandas as pd

from src.data.load_data import load_dataset_config, load_source_datasets
from src.data.validate_data import validate_source_dataset
from src.preprocessing.cleaning import clean_source_dataset


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "datasets.yaml"
OUTPUT_PATH = ROOT / "data" / "processed" / "multilingual_cleaned.csv"
REPORT_PATH = ROOT / "reports" / "cleaning_report.md"


def build_report(
    reports: list[tuple[str, dict[str, int]]],
    cleaned: pd.DataFrame,
    duplicate_text_stats: dict[str, int],
) -> str:
    lines = [
        "# Dataset cleaning report",
        "",
        "Whitespace was collapsed and trimmed. Original comment text is retained in `text`; "
        "the cleaned version is in `clean_text`.",
        "",
        "| Language | Initial rows | Missing text | Empty text | Exact duplicate rows removed | Invalid labels | Final rows |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for language, report in reports:
        lines.append(
            f"| {language} | {report['initial_rows']} | {report['missing_text']} "
            f"| {report['empty_text']} | {report['duplicate_rows_removed']} "
            f"| {report['invalid_label_count']} | {report['final_rows']} |"
        )

    lines.extend(["", "## Final rows by language and label", ""])
    lines.append("| Language | NOT_HATE (0) | HATE (1) | Total |")
    lines.append("|---|---:|---:|---:|")
    counts = cleaned.groupby(["language", "label"]).size().unstack(fill_value=0)
    for language, row in counts.iterrows():
        not_hate = int(row.get(0, 0))
        hate = int(row.get(1, 0))
        lines.append(f"| {language} | {not_hate} | {hate} | {not_hate + hate} |")

    lines.extend(
        [
            "",
            "## Repeated cleaned comments",
            "",
            f"- Rows whose cleaned comment repeats within the same language: "
            f"{duplicate_text_stats['within_language_rows']}.",
            f"- Rows whose cleaned comment appears in multiple languages: "
            f"{duplicate_text_stats['cross_language_rows']}.",
            "- Repeated comment text was reported, not removed; only exact duplicate "
            "source records were removed.",
            "",
            "No language-specific Unicode, punctuation, emoji, or casing normalization "
            "was performed.",
            "",
        ]
    )
    return "\n".join(lines)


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
        summary = validate_source_dataset(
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
        report["invalid_label_count"] = 0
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
    REPORT_PATH.write_text(
        build_report(reports, result, duplicate_text_stats),
        encoding="utf-8",
    )
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Cleaned {len(result)} rows -> {OUTPUT_PATH}")
    print(f"Cleaning report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
