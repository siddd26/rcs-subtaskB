import pandas as pd

from src.data.combine_datasets import combine_datasets


def test_combine_datasets_emits_unified_schema_and_provenance():
    config = {
        "datasets": {
            "en": {"path": "source_en.tsv"},
            "fa": {"path": "source_fa.tsv"},
        },
        "columns": {
            "text": "yt_comment",
            "hate_speech": "hate_speech",
        },
        "required_source_columns": ["StereoQueerEval_id", "yt_comment", "hate_speech"],
        "binary_label_mapping": {
            "no": 0,
            "yes_explicit": 1,
            "yes_implicit": 1,
        },
    }
    sources = {
        "en": pd.DataFrame(
            {
                "StereoQueerEval_id": ["en-1", "en-2"],
                "yt_comment": ["Not hate", "Explicit hate"],
                "hate_speech": ["no", "yes_explicit"],
            }
        ),
        "fa": pd.DataFrame(
            {
                "StereoQueerEval_id": ["fa-1"],
                "yt_comment": ["Persian text"],
                "hate_speech": ["yes_implicit"],
            }
        ),
    }

    result = combine_datasets(sources, config)

    assert list(result.columns) == ["text", "label", "language", "source_dataset"]
    assert result["label"].tolist() == [0, 1, 1]
    assert result["language"].tolist() == ["en", "en", "fa"]
    assert result["source_dataset"].tolist() == ["source_en", "source_en", "source_fa"]
