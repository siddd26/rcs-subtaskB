import pandas as pd
import pytest

from src.preprocessing.label_mapping import map_hate_speech_labels


MAPPING = {"no": 0, "yes_explicit": 1, "yes_implicit": 1}


def test_maps_hate_speech_categories_to_binary_values():
    labels = pd.Series(["no", "yes_explicit", "yes_implicit"])

    result = map_hate_speech_labels(labels, MAPPING)

    assert result.tolist() == [0, 1, 1]
    assert str(result.dtype) == "int8"


def test_rejects_unmapped_source_label():
    with pytest.raises(ValueError, match="Unmapped hate_speech labels"):
        map_hate_speech_labels(pd.Series(["maybe"]), MAPPING)


def test_rejects_non_binary_mapping_target():
    with pytest.raises(ValueError, match="only 0 or 1"):
        map_hate_speech_labels(pd.Series(["yes"]), {"yes": 2})
