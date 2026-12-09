import pandas as pd
import pytest

from src.data.validate_data import validate_source_dataset, validate_unified_dataset


def valid_source():
    return pd.DataFrame(
        {
            "id": ["a", "b"],
            "text": ["One comment", "Another comment"],
            "hate_speech": ["no", "yes_explicit"],
        }
    )


def test_source_validation_reports_counts_without_rejecting_missing_text():
    frame = valid_source()
    frame.loc[1, "text"] = None

    summary = validate_source_dataset(
        frame,
        language="en",
        required_columns=["id", "text", "hate_speech"],
        text_column="text",
        label_column="hate_speech",
        allowed_labels={"no", "yes_explicit", "yes_implicit"},
    )

    assert summary["rows"] == 2
    assert summary["missing_text"] == 1
    assert summary["label_counts"] == {"no": 1, "yes_explicit": 1}


def test_source_validation_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        validate_source_dataset(
            valid_source().drop(columns="id"),
            language="en",
            required_columns=["id", "text", "hate_speech"],
            text_column="text",
            label_column="hate_speech",
            allowed_labels={"no", "yes_explicit", "yes_implicit"},
        )


def test_source_validation_rejects_unknown_labels():
    frame = valid_source()
    frame.loc[0, "hate_speech"] = "uncertain"

    with pytest.raises(ValueError, match="unsupported labels"):
        validate_source_dataset(
            frame,
            language="en",
            required_columns=["id", "text", "hate_speech"],
            text_column="text",
            label_column="hate_speech",
            allowed_labels={"no", "yes_explicit", "yes_implicit"},
        )


def test_unified_validation_requires_valid_labels_and_schema():
    valid = pd.DataFrame(
        {
            "text": ["comment"],
            "label": [1],
            "language": ["en"],
            "source_dataset": ["source"],
        }
    )
    validate_unified_dataset(valid)

    validate_unified_dataset(valid.assign(label=2))
    with pytest.raises(ValueError, match="invalid labels"):
        validate_unified_dataset(valid.assign(label=3))
