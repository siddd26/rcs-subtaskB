import pandas as pd
import pytest

from src.data.load_data import read_dataset


def test_read_dataset_supports_csv_and_tsv(tmp_path):
    expected = pd.DataFrame({"text": ["hello"], "label": ["no"]})
    csv_path = tmp_path / "sample.csv"
    tsv_path = tmp_path / "sample.tsv"
    expected.to_csv(csv_path, index=False)
    expected.to_csv(tsv_path, sep="\t", index=False)

    pd.testing.assert_frame_equal(read_dataset(csv_path), expected)
    pd.testing.assert_frame_equal(read_dataset(tsv_path), expected)


def test_read_dataset_rejects_unsupported_format(tmp_path):
    path = tmp_path / "sample.json"
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported dataset format"):
        read_dataset(path)


def test_read_dataset_preserves_text_that_looks_like_a_null_token(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("text,label\nNA,no\n", encoding="utf-8")

    assert read_dataset(path).loc[0, "text"] == "NA"
