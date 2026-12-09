import pandas as pd
import pytest

from scripts.export_for_colab import build_colab_export


def example_sources():
    split = pd.DataFrame(
        {
            "text": ["original comment", "پيام"],
            "clean_text": ["original comment", "پيام"],
            "label": [0, 1],
            "language": ["en", "fa"],
            "source_dataset": ["en_train", "fa_dev"],
            "source_id": ["en-1", "fa-1"],
            "split": ["train", "test"],
        }
    )
    preprocessed = pd.DataFrame(
        {
            "text": ["original comment", "پيام"],
            "clean_text": ["original comment", "پيام"],
            "model_text": ["original comment", "پيام"],
            "label": [0, 1],
            "language": ["en", "fa"],
            "source_dataset": ["en_train", "fa_dev"],
            "source_id": ["en-1", "fa-1"],
        }
    )
    return split, preprocessed


def test_colab_export_has_required_schema_and_preserves_split_assignments():
    split, preprocessed = example_sources()

    exported = build_colab_export(split, preprocessed)

    assert exported.columns.tolist() == [
        "text",
        "clean_text",
        "model_text",
        "context_text",
        "label",
        "language",
        "source_dataset",
        "split",
    ]
    assert exported["text"].tolist() == split["text"].tolist()
    assert exported["split"].tolist() == ["train", "test"]
    assert exported["label"].tolist() == [0, 1]


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("label", 3, "0, 1, or 2"),
        ("split", "holdout", "split values"),
        ("language", "xx", "language values"),
    ],
)
def test_colab_export_rejects_invalid_values(column, value, error):
    split, preprocessed = example_sources()
    split.loc[0, column] = value
    if column in {"label", "language"}:
        preprocessed.loc[0, column] = value

    with pytest.raises(ValueError, match=error):
        build_colab_export(split, preprocessed)


def test_colab_export_attaches_video_context_per_source_row():
    split, preprocessed = example_sources()
    context = pd.DataFrame(
        {
            "language": ["fa", "en"],
            "source_id": ["fa-1", "en-1"],
            "context_text": ["fa title", "en title | en description"],
        }
    )

    exported = build_colab_export(split, preprocessed, context)

    assert exported["context_text"].tolist() == ["en title | en description", "fa title"]


def test_context_frame_joins_title_and_description_and_preprocesses():
    from src.data.prepare_training_data import build_context_frame

    sources = {
        "en": pd.DataFrame(
            {
                "StereoQueerEval_id": ["en-1", "en-2"],
                "yt_title": ["  A  title ", "Only title"],
                "yt_description": ["Some\ndescription", ""],
            }
        )
    }
    config = {"columns": {"identifier": "StereoQueerEval_id"}}

    frame = build_context_frame(sources, config, lambda text, language: text.upper())

    assert frame["context_text"].tolist() == ["A TITLE | SOME DESCRIPTION", "ONLY TITLE"]
