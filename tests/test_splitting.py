import pandas as pd
import pytest

from src.data.splitting import (
    attach_source_groups,
    build_source_group_map,
    split_dataset,
)


def synthetic_frame():
    rows = []
    for language in ("en", "it", "nl", "fa"):
        for label in (0, 1):
            for group in range(20):
                text = f"{language}-{label}-sample-{group}"
                rows.append(
                    {
                        "text": text,
                        "clean_text": text,
                        "label": label,
                        "language": language,
                        "source_dataset": f"{language}_train",
                        "source_id": f"{language}-{label}-{group}",
                        "source_group": f"video-{language}-{group}",
                    }
                )
    rows.append(rows[0].copy())
    return pd.DataFrame(rows)


def test_grouped_split_is_reproducible_balanced_and_leakage_free():
    frame = synthetic_frame()

    first = split_dataset(frame)
    second = split_dataset(frame)

    assert first["split"].tolist() == second["split"].tolist()
    assert set(first["split"]) == {"train", "validation", "test"}
    assert 0.65 <= (first["split"] == "train").mean() <= 0.75
    assert 0.10 <= (first["split"] == "validation").mean() <= 0.20
    assert 0.10 <= (first["split"] == "test").mean() <= 0.20
    assert first.groupby("source_group")["split"].nunique().max() == 1
    assert first.groupby("clean_text")["split"].nunique().max() == 1


def test_identical_comments_join_source_groups_before_splitting():
    frame = synthetic_frame()
    frame.loc[0, "source_group"] = "different-video"
    frame.loc[len(frame) - 1, "source_group"] = "duplicate-video"
    frame.loc[len(frame) - 1, "clean_text"] = frame.loc[0, "clean_text"]

    result = split_dataset(frame)

    assert result.loc[0, "split"] == result.loc[len(frame) - 1, "split"]
    assert result.loc[0, "split_group_id"] == result.loc[len(frame) - 1, "split_group_id"]


def test_attach_source_groups_requires_mapping_for_every_record():
    frame = pd.DataFrame(
        {
            "language": ["en"],
            "source_id": ["unknown"],
        }
    )

    with pytest.raises(ValueError, match="no source group mapping"):
        attach_source_groups(frame, {})


def test_source_group_map_uses_shared_metadata_and_handles_blank_metadata():
    sources = {
        "en": pd.DataFrame(
            {
                "id": ["one", "two", "three"],
                "title": ["same video", "same video", ""],
                "description": ["description", "description", ""],
            }
        )
    }
    config = {
        "columns": {"identifier": "id"},
        "source_group_columns": ["title", "description"],
    }

    groups = build_source_group_map(sources, config)

    assert groups[("en", "one")] == groups[("en", "two")]
    assert groups[("en", "three")] != groups[("en", "one")]
    assert "same video" not in groups[("en", "one")]


def test_split_rejects_strata_too_small_for_requested_folds():
    frame = synthetic_frame().iloc[:8].copy()

    with pytest.raises(ValueError, match="needs at least"):
        split_dataset(frame)
