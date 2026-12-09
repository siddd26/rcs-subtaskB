"""Write the Kaggle notebooks in notebooks/kaggle/ from scripts/hf_benchmark.py.

Each notebook shows the full training code in a cell, copied verbatim from
scripts/hf_benchmark.py, so the code is readable on Kaggle and cannot drift from the
script (tests/test_kaggle_notebooks.py checks this). The data is built by cloning
this repository at COMMIT and running scripts/build_kaggle_data.py, which checks the
result against the local export.

Usage:
    python -m scripts.make_kaggle_notebooks
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "hf_benchmark.py"
NOTEBOOK_DIR = ROOT / "notebooks" / "kaggle"

REPO = "https://github.com/siddd26/rcs-subtaskB.git"
# Commit used for the data build; its scripts/hf_benchmark.py equals the embedded code.
COMMIT = "e88bff03a698061cbd27287e1a7e0b53e17d1a31"
EXPORT_MD5 = "c15e8724c47f9f147a9ef92930d6a97d"
# notebook name -> (model, USE_CONTEXT, description of the input)
VARIANTS = {
    "01-xlm-roberta-base": ("FacebookAI/xlm-roberta-base", 0, "comment only"),
    "02-twitter-xlm-roberta-base": ("cardiffnlp/twitter-xlm-roberta-base", 0, "comment only"),
    "03-mdeberta-v3-base": ("microsoft/mdeberta-v3-base", 0, "comment only"),
    "04-xlm-roberta-large": ("FacebookAI/xlm-roberta-large", 0, "comment only"),
    "05-mdeberta-v3-base_context": (
        "microsoft/mdeberta-v3-base", 1, "comment + video title/description"
    ),
}

SETUP_CELL = f'''import os
import subprocess

REPO = "{REPO}"
COMMIT = "{COMMIT}"
EXPORT_MD5 = "{EXPORT_MD5}"
CLONE = "/tmp/rcs-subtaskB"


def run(*cmd, **kwargs):
    subprocess.run(list(cmd), check=True, **kwargs)


run("rm", "-rf", CLONE)
run("git", "clone", "-q", REPO, CLONE)
run("git", "-C", CLONE, "checkout", "-q", COMMIT)
run("python", f"{{CLONE}}/scripts/build_kaggle_data.py",
    "--raw-dir", "/kaggle/input", "--expected", EXPORT_MD5)'''


def source_lines(text):
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": source_lines(text)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source_lines(text),
    }


def build_notebook(name, model, use_context, description, script):
    output_name = model.split("/")[-1] + ("_context" if use_context else "")
    cells = [
        markdown(
            f"# Subtask B: `{model}` ({description})\n\n"
            "Multiclass hate speech: 0 NOT_HATE, 1 IMPLICIT_HATE, 2 EXPLICIT_HATE.\n\n"
            "Kaggle GPU (T4) with internet. Input: the private dataset `rcs-dataset` "
            "(the original StereoQueerEval TSVs).\n\n"
            "1. **Data:** clone the project at a fixed commit and build "
            "`multilingual_colab.csv` with the project pipeline. The build stops unless "
            "the result matches the local export exactly.\n"
            "2. **Settings:** model and input for this run.\n"
            "3. **Training:** train on `train`, pick the best epoch by validation "
            "macro-F1 and evaluate `test` once. Outputs go to "
            f"`/kaggle/working/outputs/{output_name}/`."
        ),
        markdown("## 1. Data"),
        code(SETUP_CELL),
        markdown("## 2. Settings"),
        code(
            f'SELECTED_MODEL = "{model}"\n'
            f"USE_CONTEXT = {use_context}  # 1: add the video title and description as a second segment\n"
            'os.environ["DATA_PATH"] = f"{CLONE}/data/processed/multilingual_colab.csv"'
        ),
        markdown(
            "## 3. Training\n\n"
            "The code below is `scripts/hf_benchmark.py` from the project, unchanged."
        ),
        code(script.rstrip("\n")),
    ]
    # nbformat 4.5 requires cell ids; fixed ids keep the files stable.
    for index, cell in enumerate(cells):
        cell["id"] = f"{name}-{index}"
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    script = SCRIPT_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    for name, (model, use_context, description) in VARIANTS.items():
        notebook = build_notebook(name, model, use_context, description, script)
        path = NOTEBOOK_DIR / f"{name}.ipynb"
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(notebook, handle, indent=1, ensure_ascii=False)
            handle.write("\n")
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
