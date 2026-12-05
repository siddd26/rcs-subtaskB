"""Read source CSV and TSV datasets using the project configuration."""

from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml


def load_dataset_config(config_path: Path) -> dict[str, Any]:
    """Load and minimally validate the YAML dataset configuration."""
    config_path = Path(config_path)
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict) or not isinstance(config.get("datasets"), dict):
        raise ValueError(f"Dataset config must contain a 'datasets' mapping: {config_path}")
    return config


def read_dataset(path: Path) -> pd.DataFrame:
    """Read one CSV or TSV file, selecting its delimiter from the extension."""
    path = Path(path)
    if path.suffix.lower() not in {".csv", ".tsv"}:
        raise ValueError(f"Unsupported dataset format: {path.suffix or '<no extension>'}")
    separator = "\t" if path.suffix.lower() == ".tsv" else ","
    return pd.read_csv(
        path,
        sep=separator,
        encoding="utf-8",
        keep_default_na=False,
    )


def load_source_datasets(
    config: Mapping[str, Any],
    project_root: Path,
) -> dict[str, pd.DataFrame]:
    """Load each configured source file keyed by its language code."""
    project_root = Path(project_root)
    datasets: dict[str, pd.DataFrame] = {}
    for language, specification in config["datasets"].items():
        path = project_root / Path(specification["path"])
        datasets[language] = read_dataset(path)
    return datasets
