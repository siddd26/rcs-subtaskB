import pandas as pd

from src.visualization.eda import build_summary_markdown, summarize_dataset


def test_eda_reports_separate_language_vocabulary_and_sarcasm_signals():
    frame = pd.DataFrame(
        {
            "text": ["soooo! 😂😂", "salut"],
            "clean_text": ["soooo! 😂😂", "salut"],
            "model_text": ["soooo! 😂😂", "salut"],
            "label": [1, 0],
            "language": ["en", "fa"],
        }
    )

    summary = summarize_dataset(frame, top_n=3)
    report = build_summary_markdown(summary)

    assert summary["rows"] == 2
    assert summary["language_counts"].to_dict() == {"en": 1, "fa": 1}
    assert summary["language_label_percentages"].loc["en", 1] == 100.0
    assert ("en",) in summary["vocabulary_by_language"]
    assert ("fa",) in summary["vocabulary_by_language"]
    assert len(summary["sarcasm_signal_rows"]) == 1
    assert "classify comments as sarcastic" in report
