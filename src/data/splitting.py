"""Reproducible, source- and duplicate-aware dataset splitting."""

import hashlib
import itertools
import json
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def build_source_group_map(
    source_datasets: Mapping[str, pd.DataFrame],
    dataset_config: Mapping[str, Any],
) -> dict[tuple[str, str], str]:
    """Hash title/description source groups without retaining their raw text."""
    identifier_column = dataset_config["columns"]["identifier"]
    group_columns = dataset_config.get("source_group_columns", [])
    groups: dict[tuple[str, str], str] = {}

    for language, frame in source_datasets.items():
        missing_columns = set(group_columns) - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{language}: source grouping columns missing: {sorted(missing_columns)}"
            )
        for row in frame.itertuples(index=False):
            values = row._asdict()
            source_id = str(values[identifier_column])
            parts = tuple(str(values[column]) for column in group_columns)
            if parts and any(part.strip() for part in parts):
                group_material = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
            else:
                group_material = f"{language}\x1f{source_id}"
            group_id = hashlib.sha256(group_material.encode("utf-8")).hexdigest()
            groups[(language, source_id)] = group_id
    return groups


def attach_source_groups(
    frame: pd.DataFrame,
    source_group_map: Mapping[tuple[str, str], str],
) -> pd.DataFrame:
    """Attach the configured source group to each cleaned row."""
    result = frame.copy()
    keys = list(zip(result["language"].astype(str), result["source_id"].astype(str)))
    missing = [key for key in keys if key not in source_group_map]
    if missing:
        raise ValueError(f"Cleaned records have no source group mapping: {missing[:3]}")
    result["source_group"] = [source_group_map[key] for key in keys]
    return result


def _leakage_groups(frame: pd.DataFrame) -> np.ndarray:
    """Join rows sharing either a source or identical cleaned comment."""
    row_count = len(frame)
    parents = list(range(row_count))

    def find(value: int) -> int:
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    first_seen: dict[tuple[str, str], int] = {}
    for index, row in enumerate(frame.itertuples(index=False)):
        values = row._asdict()
        for column in ("source_group", "clean_text"):
            key = (column, str(values[column]))
            if key in first_seen:
                union(index, first_seen[key])
            else:
                first_seen[key] = index

    roots = [find(index) for index in range(row_count)]
    root_to_group: dict[int, int] = {}
    return np.array(
        [root_to_group.setdefault(root, len(root_to_group)) for root in roots],
        dtype=np.int64,
    )


def _choose_balanced_folds(
    candidate_folds: list[int],
    fold_counts: np.ndarray,
    target_counts: np.ndarray,
    fold_total: int,
) -> set[int]:
    """Choose folds closest to the requested language/label proportions."""
    best_folds = None
    best_score = float("inf")
    for selected in itertools.combinations(candidate_folds, fold_total):
        counts = fold_counts[list(selected)].sum(axis=0)
        relative_error = (counts - target_counts) / np.maximum(target_counts, 1)
        score = float(np.square(relative_error).sum())
        if score < best_score:
            best_score = score
            best_folds = selected
    if best_folds is None:
        raise ValueError("Not enough folds to create the requested split")
    return set(best_folds)


def split_dataset(
    frame: pd.DataFrame,
    *,
    random_seed: int = 42,
    fold_count: int = 20,
    validation_folds: int = 3,
    test_folds: int = 3,
) -> pd.DataFrame:
    """Assign approximate 70/15/15 splits without source or exact-text leakage."""
    required = {"clean_text", "label", "language", "source_group"}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Split input is missing columns: {missing_columns}")
    if frame.empty:
        raise ValueError("Cannot split an empty dataset")
    if validation_folds < 1 or test_folds < 1:
        raise ValueError("Validation and test folds must each be at least one")
    if fold_count <= validation_folds + test_folds:
        raise ValueError("fold_count must exceed validation_folds + test_folds")
    if frame[["clean_text", "label", "language", "source_group"]].isna().any().any():
        raise ValueError("Split input contains missing text, labels, languages, or groups")
    if not set(frame["label"].unique()) <= {0, 1, 2}:
        raise ValueError("Split labels must be 0, 1, or 2")

    # Stratify by language and hate / not-hate. The full class label is too sparse
    # for Farsi (17 implicit comments, fewer than fold_count), and this keeps the
    # split identical to the one used before the multiclass relabelling.
    hate_flag = (frame["label"].astype(int) > 0).astype(int)
    strata = frame["language"].astype(str) + "_" + hate_flag.astype(str)
    stratum_counts = strata.value_counts()
    too_small = stratum_counts[stratum_counts < fold_count]
    if not too_small.empty:
        raise ValueError(
            f"Each language/label stratum needs at least {fold_count} rows: "
            f"{too_small.to_dict()}"
        )

    groups = _leakage_groups(frame)
    splitter = StratifiedGroupKFold(
        n_splits=fold_count,
        shuffle=True,
        random_state=random_seed,
    )
    fold_assignment = np.full(len(frame), -1, dtype=np.int64)
    for fold_number, (_, validation_indices) in enumerate(
        splitter.split(frame, strata, groups)
    ):
        fold_assignment[validation_indices] = fold_number
    if (fold_assignment < 0).any():
        raise RuntimeError("The splitter did not assign every row to a fold")

    categories = sorted(strata.unique())
    category_indices = {category: index for index, category in enumerate(categories)}
    fold_counts = np.zeros((fold_count, len(categories)), dtype=np.int64)
    for fold_number, category in zip(fold_assignment, strata):
        fold_counts[fold_number, category_indices[category]] += 1
    total_counts = (
        strata.value_counts().reindex(categories).to_numpy(dtype=np.float64)
    )
    test_set = _choose_balanced_folds(
        list(range(fold_count)),
        fold_counts,
        total_counts * test_folds / fold_count,
        test_folds,
    )
    remaining_folds = [fold for fold in range(fold_count) if fold not in test_set]
    validation_set = _choose_balanced_folds(
        remaining_folds,
        fold_counts,
        total_counts * validation_folds / fold_count,
        validation_folds,
    )

    split_names = np.full(len(frame), "train", dtype=object)
    split_names[np.isin(fold_assignment, list(validation_set))] = "validation"
    split_names[np.isin(fold_assignment, list(test_set))] = "test"

    result = frame.copy()
    result["split_group_id"] = groups
    result["split"] = split_names
    for column in ("source_group", "clean_text"):
        overlap = result.groupby(column)["split"].nunique()
        if (overlap > 1).any():
            raise RuntimeError(f"Data leakage detected across splits by {column}")
    return result
