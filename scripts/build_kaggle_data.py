"""Rebuild `multilingual_colab.csv` on Kaggle from the raw StereoQueerEval TSVs.

Runs the project's own pipeline (inspect -> clean -> preprocess -> split -> export) with
the pinned library versions installed into a separate folder that is put first on
PYTHONPATH, so the Kaggle GPU image's own packages are left untouched. The result is compared with the
checksum of the locally generated export; any difference stops the notebook.

Usage (from a clone of this repository):
    python scripts/build_kaggle_data.py --raw-dir /kaggle/input/... --expected <md5>
"""

import argparse
import glob
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# file name -> (folder under data/raw, md5 of the original release)
RAW_FILES = {
    "StereoQueerEval_EN_training.tsv": ("english", "56228e2ac988d4771bdb88a71b3f9325"),
    "StereoQueerEval_IT_training.tsv": ("italian", "76d75f0310fa369efd67bbc1d1d59b5f"),
    "StereoQueerEval_NL_training.tsv": ("dutch", "e8e05792c0f8eae73966264165d5c917"),
    "StereoQueerEval_FA_development.tsv": ("farsi", "31db0cedbba3f1bea57bf34bc59ed2a8"),
}
PIPELINE_PACKAGES = [
    "pandas==2.3.3",
    "numpy==2.0.2",
    "scikit-learn==1.6.1",
    "ftfy==6.3.1",
    "emoji==2.16.0",
    "regex==2026.1.15",
    "PyYAML==6.0.3",
]
STAGES = ["inspect_datasets", "clean_datasets", "preprocess_text", "split_dataset", "export_for_colab"]


def md5(path: Path, normalize_newlines: bool = False) -> str:
    data = path.read_bytes()
    if normalize_newlines:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.md5(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="/kaggle/input")
    parser.add_argument("--expected", required=True, help="md5 of the local export (LF newlines)")
    parser.add_argument("--packages", default="/tmp/pipeline-packages")
    args = parser.parse_args()

    for name, (folder, expected) in RAW_FILES.items():
        target = ROOT / "data" / "raw" / folder
        target.mkdir(parents=True, exist_ok=True)
        matches = glob.glob(f"{args.raw_dir}/**/{name}", recursive=True)
        if not matches:
            raise FileNotFoundError(f"{name} not found under {args.raw_dir}")
        shutil.copyfile(matches[0], target / name)
        actual = md5(target / name)
        if actual != expected:
            raise ValueError(f"{name}: checksum {actual} does not match the original release")
    print("raw TSVs: 4 files, checksums match the original release", flush=True)

    packages = Path(args.packages)
    if not (packages / "pandas").exists():
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--target", str(packages),
             *PIPELINE_PACKAGES],
            check=True,
        )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(packages), str(ROOT)])}
    for stage in STAGES:
        subprocess.run(
            [sys.executable, "-m", f"scripts.{stage}"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
            env=env,
        )
        print(f"ran scripts.{stage}", flush=True)

    export = ROOT / "data" / "processed" / "multilingual_colab.csv"
    actual = md5(export, normalize_newlines=True)
    if actual != args.expected:
        raise ValueError(f"export checksum {actual} differs from the local export {args.expected}")
    print(f"export: {export} (checksum {actual} matches the local export)", flush=True)


if __name__ == "__main__":
    main()
