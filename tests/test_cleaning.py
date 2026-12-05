import pandas as pd

from src.preprocessing.cleaning import clean_source_dataset, clean_text


def test_clean_text_only_normalizes_whitespace():
    original = "  Héllo\t世界 👋!!!\n"

    assert clean_text(original) == "Héllo 世界 👋!!!"
    assert original == "  Héllo\t世界 👋!!!\n"


def test_clean_text_handles_missing_and_empty_comments():
    assert clean_text(None) is None
    assert clean_text(float("nan")) is None
    assert clean_text(" \t\n ") is None


def test_clean_source_preserves_original_and_distinct_duplicate_comments():
    frame = pd.DataFrame(
        {
            "id": ["one", "two", "two"],
            "comment": ["  same   comment  ", "same comment", "same comment"],
            "hate_speech": ["no", "yes_explicit", "yes_explicit"],
        }
    )
    result, report = clean_source_dataset(
        frame,
        language="en",
        source_dataset="sample",
        identifier_column="id",
        text_column="comment",
        label_column="hate_speech",
        label_mapping={"no": 0, "yes_explicit": 1, "yes_implicit": 1},
    )

    assert result["text"].tolist() == ["  same   comment  ", "same comment"]
    assert result["clean_text"].tolist() == ["same comment", "same comment"]
    assert result["source_id"].tolist() == ["one", "two"]
    assert report["duplicate_rows_removed"] == 1
    assert report["final_rows"] == 2


def test_clean_source_drops_empty_comments_and_reports_counts():
    frame = pd.DataFrame(
        {
            "id": ["one", "two"],
            "comment": ["   ", "good"],
            "hate_speech": ["no", "no"],
        }
    )
    result, report = clean_source_dataset(
        frame,
        language="fa",
        source_dataset="sample",
        identifier_column="id",
        text_column="comment",
        label_column="hate_speech",
        label_mapping={"no": 0},
    )

    assert result["source_id"].tolist() == ["two"]
    assert report["empty_text"] == 1
    assert report["final_rows"] == 1
