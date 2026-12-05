"""Generate EDA statistics, figures, and a local candidate-review file."""

from pathlib import Path

import pandas as pd

from src.visualization.eda import build_summary_markdown, summarize_dataset, write_figures


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "multilingual_preprocessed.csv"
SUMMARY_PATH = ROOT / "reports" / "dataset_summary.md"
FIGURES_PATH = ROOT / "reports" / "figures"
SARCASM_CANDIDATES_PATH = ROOT / "reports" / "error_analysis" / "sarcasm_candidates.csv"


def main() -> None:
    frame = pd.read_csv(INPUT_PATH, keep_default_na=False, encoding="utf-8")
    summary = summarize_dataset(frame)
    write_figures(frame, FIGURES_PATH)
    SUMMARY_PATH.write_text(build_summary_markdown(summary), encoding="utf-8")

    candidate_indices = [row["row_index"] for row in summary["sarcasm_signal_rows"]]
    candidates = frame.loc[candidate_indices].copy()
    candidates["review_signals"] = [
        ", ".join(row["signals"]) for row in summary["sarcasm_signal_rows"]
    ]
    SARCASM_CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(SARCASM_CANDIDATES_PATH, index=False, encoding="utf-8")
    print(f"EDA summary -> {SUMMARY_PATH}")
    print(f"Figures -> {FIGURES_PATH}")
    print(f"Local sarcasm-review candidates -> {SARCASM_CANDIDATES_PATH}")


if __name__ == "__main__":
    main()
