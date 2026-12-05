"""Create reproducible train, validation, and test assignments."""

from pathlib import Path

import pandas as pd
import yaml

from src.data.load_data import load_dataset_config, load_source_datasets
from src.data.splitting import attach_source_groups, build_source_group_map, split_dataset


ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG_PATH = ROOT / "configs" / "datasets.yaml"
SPLIT_CONFIG_PATH = ROOT / "configs" / "split_config.yaml"
INPUT_PATH = ROOT / "data" / "processed" / "multilingual_cleaned.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "multilingual_split.csv"
REPORT_PATH = ROOT / "reports" / "split_report.md"


def build_report(frame: pd.DataFrame) -> str:
    counts = frame.groupby(["split", "language", "label"]).size()
    totals = frame["split"].value_counts()
    lines = [
        "# Dataset split report",
        "",
        "Splits are grouped by source title/description and identical cleaned comments, "
        "then stratified by language and binary label.",
        "",
        "| Split | Rows | Percent |",
        "|---|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        count = int(totals.get(split, 0))
        lines.append(f"| {split} | {count} | {count / len(frame) * 100:.2f}% |")

    lines.extend(
        [
            "",
            "## Rows by split, language, and label",
            "",
            "| Split | Language | NOT_HATE (0) | HATE (1) | Total |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for split in ("train", "validation", "test"):
        for language in sorted(frame["language"].unique()):
            not_hate = int(counts.get((split, language, 0), 0))
            hate = int(counts.get((split, language, 1), 0))
            lines.append(
                f"| {split} | {language} | {not_hate} | {hate} "
                f"| {not_hate + hate} |"
            )

    farsi_test = int(
        ((frame["language"] == "fa") & (frame["split"] == "test")).sum()
    )
    farsi_test_hate = int(
        (
            (frame["language"] == "fa")
            & (frame["split"] == "test")
            & (frame["label"] == 1)
        ).sum()
    )
    lines.extend(
        [
            "",
            f"Farsi test size is {farsi_test} rows, including {farsi_test_hate} HATE "
            "examples; this is too small for a statistically reliable Farsi-only "
            "performance estimate.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    dataset_config = load_dataset_config(DATASET_CONFIG_PATH)
    split_config = yaml.safe_load(SPLIT_CONFIG_PATH.read_text(encoding="utf-8"))
    cleaned = pd.read_csv(INPUT_PATH, keep_default_na=False, encoding="utf-8")
    sources = load_source_datasets(dataset_config, ROOT)
    group_map = build_source_group_map(sources, dataset_config)
    grouped = attach_source_groups(cleaned, group_map)
    result = split_dataset(grouped, **split_config)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_report(result), encoding="utf-8")
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Split {len(result)} rows -> {OUTPUT_PATH}")
    print(f"Split report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
