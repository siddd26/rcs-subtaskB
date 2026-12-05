"""Validate, combine, and summarize the configured source datasets."""

from pathlib import Path

import pandas as pd

from src.data.combine_datasets import combine_datasets
from src.data.load_data import load_dataset_config, load_source_datasets
from src.data.validate_data import validate_source_dataset


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "datasets.yaml"
REPORT_PATH = ROOT / "reports" / "initial_dataset_inspection.md"
COMBINED_PATH = ROOT / "data" / "interim" / "multilingual_combined.csv"


def build_report(
    summaries: list[dict],
    combined: pd.DataFrame,
    label_names: dict,
) -> str:
    lines = [
        "# Initial dataset inspection",
        "",
        "Generated from the configured source files. Raw data was not modified.",
        "",
        "| Language | Rows | Missing text | Duplicate rows | Repeated text rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary['language']} | {summary['rows']} | {summary['missing_text']} "
            f"| {summary['duplicate_rows']} | {summary['duplicate_text_rows']} |"
        )

    lines.extend(["", "## Source label counts", ""])
    for summary in summaries:
        counts = ", ".join(
            f"`{label}`: {count}"
            for label, count in sorted(summary["label_counts"].items())
        )
        lines.append(f"- `{summary['language']}`: {counts}")

    lines.extend(
        [
            "",
            "## Binary label counts after configured mapping",
            "",
            "| Label | Count |",
            "|---|---:|",
        ]
    )
    label_counts = combined["label"].value_counts().sort_index()
    for label, count in label_counts.items():
        lines.append(f"| `{label_names[int(label)]}` ({label}) | {int(count)} |")

    lines.extend(
        [
            "",
            "## Source schemas",
            "",
        ]
    )
    for summary in summaries:
        schema = ", ".join(
            f"`{column}` ({dtype})"
            for column, dtype in summary["dtypes"].items()
        )
        lines.append(f"- `{summary['language']}`: {schema}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    config = load_dataset_config(CONFIG_PATH)
    datasets = load_source_datasets(config, ROOT)
    mapping = config["binary_label_mapping"]
    summaries = [
        validate_source_dataset(
            frame,
            language=language,
            required_columns=config["required_source_columns"],
            text_column=config["columns"]["text"],
            label_column=config["columns"]["hate_speech"],
            allowed_labels=mapping.keys(),
        )
        for language, frame in datasets.items()
    ]
    combined = combine_datasets(datasets, config)

    COMBINED_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(COMBINED_PATH, index=False, encoding="utf-8")
    REPORT_PATH.write_text(
        build_report(summaries, combined, config["binary_label_names"]),
        encoding="utf-8",
    )
    print(f"Combined {len(combined)} rows -> {COMBINED_PATH}")
    print(f"Inspection report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
