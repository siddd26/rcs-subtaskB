"""Dataset summaries, vocabulary analysis, and plots."""

from collections import Counter
from pathlib import Path
from typing import Any

import emoji
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import regex
import seaborn as sns

_WORD_PATTERN = regex.compile(r"[\p{L}\p{N}_]+")
_REPEATED_PUNCTUATION = regex.compile(r"([!?])\1{2,}")
_REPEATED_LETTER = regex.compile(r"(\p{L})\1{2,}", flags=regex.IGNORECASE)


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in _WORD_PATTERN.findall(text)]


def _vocabulary_counts(
    frame: pd.DataFrame,
    text_column: str,
    group_columns: list[str],
    top_n: int,
) -> dict[tuple, list[tuple[str, int]]]:
    result = {}
    for key, group in frame.groupby(group_columns, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        counts: Counter[str] = Counter()
        for text in group[text_column]:
            counts.update(_tokens(str(text)))
        result[key] = counts.most_common(top_n)
    return result


def summarize_dataset(frame: pd.DataFrame, top_n: int = 10) -> dict[str, Any]:
    """Compute real descriptive statistics without printing comment contents."""
    required = {"text", "clean_text", "label", "language"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"EDA data is missing columns: {sorted(missing_columns)}")

    text = frame["clean_text"].fillna("").astype(str)
    character_lengths = text.str.len()
    word_counts = text.map(lambda value: len(_tokens(value)))
    measured = frame.assign(
        character_length=character_lengths,
        word_count=word_counts,
    )
    language_counts = frame["language"].value_counts().sort_index()
    label_counts = frame["label"].value_counts().sort_index()
    language_label_counts = (
        frame.groupby(["language", "label"]).size().unstack(fill_value=0).sort_index()
    )
    language_label_percentages = language_label_counts.div(
        language_counts,
        axis=0,
    ) * 100
    length_by_language = measured.groupby("language")["character_length"].agg(
        ["mean", "median", "min", "max"]
    )
    length_by_label = measured.groupby("label")["character_length"].agg(
        ["mean", "median", "min", "max"]
    )
    length_by_language_label = measured.groupby(
        ["language", "label"]
    )["character_length"].agg(["mean", "median", "min", "max"])
    word_by_language = measured.groupby("language")["word_count"].agg(
        ["mean", "median", "min", "max"]
    )
    vocabulary_by_language = _vocabulary_counts(
        measured,
        "clean_text",
        ["language"],
        top_n,
    )
    vocabulary_by_label = _vocabulary_counts(
        measured,
        "clean_text",
        ["language", "label"],
        top_n,
    )

    exact_duplicate_rows = int(frame.duplicated().sum())
    repeated_text_rows = int(frame["clean_text"].duplicated().sum())
    conflicting_labels = frame.groupby("clean_text")["label"].nunique()
    conflicting_texts = set(conflicting_labels[conflicting_labels > 1].index)
    conflicting_label_rows = int(frame["clean_text"].isin(conflicting_texts).sum())
    cross_language = frame.groupby("clean_text")["language"].nunique()
    cross_language_texts = set(cross_language[cross_language > 1].index)
    cross_language_rows = int(frame["clean_text"].isin(cross_language_texts).sum())
    short_text_rows = int((character_lengths < 3).sum())
    long_threshold = float(character_lengths.quantile(0.99))
    unusually_long_rows = int((character_lengths > long_threshold).sum())

    signal_rows = []
    for index, row in frame.iterrows():
        value = str(row["clean_text"])
        signals = []
        if _REPEATED_PUNCTUATION.search(value):
            signals.append("repeated_punctuation")
        if _REPEATED_LETTER.search(value):
            signals.append("repeated_characters")
        if len(emoji.emoji_list(value)) >= 2:
            signals.append("emoji_heavy")
        if signals:
            signal_rows.append(
                {
                    "row_index": index,
                    "signals": signals,
                }
            )

    return {
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "missing_values": {
            column: int(frame[column].isna().sum()) for column in frame.columns
        },
        "unique_comments": int(frame["clean_text"].nunique(dropna=True)),
        "exact_duplicate_rows": exact_duplicate_rows,
        "repeated_text_rows": repeated_text_rows,
        "cross_language_duplicate_rows": cross_language_rows,
        "conflicting_label_duplicate_rows": conflicting_label_rows,
        "language_counts": language_counts,
        "language_percentages": language_counts / max(len(frame), 1) * 100,
        "label_counts": label_counts,
        "language_label_counts": language_label_counts,
        "language_label_percentages": language_label_percentages,
        "character_length_by_language": length_by_language,
        "character_length_by_label": length_by_label,
        "character_length_by_language_label": length_by_language_label,
        "word_count_by_language": word_by_language,
        "vocabulary_by_language": vocabulary_by_language,
        "vocabulary_by_label": vocabulary_by_label,
        "short_text_rows": short_text_rows,
        "long_text_threshold_99th_percentile": long_threshold,
        "unusually_long_rows": unusually_long_rows,
        "sarcasm_signal_rows": signal_rows,
    }


def write_figures(frame: pd.DataFrame, output_directory: Path) -> None:
    """Create separate language, label, and length plots."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.countplot(data=frame, x="language", order=sorted(frame["language"].unique()))
    plt.title("Comment count by language")
    plt.xlabel("Language")
    plt.ylabel("Comments")
    plt.tight_layout()
    plt.savefig(output_directory / "language_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(data=frame, x="language", hue="label")
    plt.title("Label counts by language")
    plt.xlabel("Language")
    plt.ylabel("Comments")
    plt.tight_layout()
    plt.savefig(output_directory / "labels_by_language.png", dpi=150)
    plt.close()

    lengths = frame.assign(
        character_length=frame["clean_text"].fillna("").astype(str).str.len()
    )
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=lengths, x="language", y="character_length")
    plt.title("Comment character lengths by language")
    plt.xlabel("Language")
    plt.ylabel("Characters")
    plt.tight_layout()
    plt.savefig(output_directory / "lengths_by_language.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=lengths, x="label", y="character_length")
    plt.title("Comment character lengths by label")
    plt.xlabel("Label")
    plt.ylabel("Characters")
    plt.tight_layout()
    plt.savefig(output_directory / "lengths_by_label.png", dpi=150)
    plt.close()


def build_summary_markdown(summary: dict[str, Any]) -> str:
    """Render aggregate EDA results without including raw comment examples."""
    lines = [
        "# Exploratory data analysis report",
        "",
        "All statistics below are computed from the current preprocessed dataset. "
        "Vocabulary lists are kept separate by language.",
        "",
        f"- Rows: {summary['rows']}",
        f"- Columns: {', '.join(summary['columns'])}",
        f"- Unique cleaned comments: {summary['unique_comments']}",
        f"- Exact duplicate rows: {summary['exact_duplicate_rows']}",
        f"- Repeated comment rows: {summary['repeated_text_rows']}",
        f"- Cross-language repeated-comment rows: {summary['cross_language_duplicate_rows']}",
        f"- Repeated-comment rows with conflicting labels: {summary['conflicting_label_duplicate_rows']}",
        f"- Comments shorter than 3 characters: {summary['short_text_rows']}",
        f"- 99th-percentile length threshold: {summary['long_text_threshold_99th_percentile']:.1f} characters",
        f"- Rows above that threshold: {summary['unusually_long_rows']}",
        "",
        "## Language distribution",
        "",
        "| Language | Rows | Percent |",
        "|---|---:|---:|",
    ]
    for language, count in summary["language_counts"].items():
        lines.append(
            f"| {language} | {int(count)} | "
            f"{summary['language_percentages'][language]:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Overall label distribution",
            "",
            "| Label | Rows | Percent |",
            "|---|---:|---:|",
        ]
    )
    for label, count in summary["label_counts"].items():
        percent = int(count) / max(summary["rows"], 1) * 100
        lines.append(f"| {int(label)} | {int(count)} | {percent:.2f}% |")

    lines.extend(
        [
            "",
            "## Missing values by column",
            "",
            "| Column | Missing |",
            "|---|---:|",
        ]
    )
    for column, count in summary["missing_values"].items():
        lines.append(f"| {column} | {count} |")

    lines.extend(
        [
            "",
            "## Label counts by language",
            "",
            "| Language | Label | Rows | Percent within language |",
            "|---|---|---:|---:|",
        ]
    )
    for language, counts in summary["language_label_counts"].iterrows():
        for label, count in counts.items():
            percent = summary["language_label_percentages"].loc[language, label]
            lines.append(
                f"| {language} | {int(label)} | {int(count)} | {percent:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## Text length statistics",
            "",
            "### Characters by language",
            "",
            "| Language | Mean | Median | Min | Max |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for language, row in summary["character_length_by_language"].iterrows():
        lines.append(
            f"| {language} | {row['mean']:.2f} | {row['median']:.2f} "
            f"| {row['min']:.0f} | {row['max']:.0f} |"
        )

    lines.extend(
        [
            "",
            "### Characters by label",
            "",
            "| Label | Mean | Median | Min | Max |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, row in summary["character_length_by_label"].iterrows():
        lines.append(
            f"| {int(label)} | {row['mean']:.2f} | {row['median']:.2f} "
            f"| {row['min']:.0f} | {row['max']:.0f} |"
        )

    lines.extend(
        [
            "",
            "### Words by language",
            "",
            "| Language | Mean | Median | Min | Max |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for language, row in summary["word_count_by_language"].iterrows():
        lines.append(
            f"| {language} | {row['mean']:.2f} | {row['median']:.2f} "
            f"| {row['min']:.0f} | {row['max']:.0f} |"
        )

    lines.extend(
        [
            "",
            "### Lengths by language and label",
            "",
            "| Language | Label | Mean characters | Median characters |",
            "|---|---|---:|---:|",
        ]
    )
    for (language, label), row in summary["character_length_by_language_label"].iterrows():
        lines.append(f"| {language} | {int(label)} | {row['mean']:.2f} | {row['median']:.2f} |")

    lines.extend(["", "## Most frequent terms by language", ""])
    for (language,), terms in summary["vocabulary_by_language"].items():
        lines.append(
            f"- `{language}`: "
            + ", ".join(f"`{word}` ({count})" for word, count in terms)
        )

    lines.extend(["", "## Most frequent terms by language and label", ""])
    for (language, label), terms in summary["vocabulary_by_label"].items():
        lines.append(
            f"- `{language}`, label `{label}`: "
            + ", ".join(f"`{word}` ({count})" for word, count in terms)
        )

    lines.extend(
        [
            "",
            "## Data-quality and sarcasm-review indicators",
            "",
            "| Indicator | Rows |",
            "|---|---:|",
        ]
    )
    for signal in ("repeated_punctuation", "repeated_characters", "emoji_heavy"):
        count = sum(signal in row["signals"] for row in summary["sarcasm_signal_rows"])
        lines.append(f"| {signal} | {count} |")
    lines.extend(
        [
            "",
            "These indicators only identify candidates for manual review; they do not "
            "classify comments as sarcastic.",
            "",
        ]
    )
    return "\n".join(lines)
