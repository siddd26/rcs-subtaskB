# Multilingual Hate Speech Detection

A reproducible local workflow for inspecting and preparing English, Italian, Dutch, and Farsi comments for hate-speech classification. Traditional machine-learning baselines and data analysis will run locally; transformer fine-tuning with `FacebookAI/xlm-roberta-base` is reserved for Google Colab. No transformer model is downloaded or trained locally.

## Classification objective

The target task is binary classification:

- `0` = `NOT_HATE`
- `1` = `HATE`

The source files contain a three-valued `hate_speech` annotation (`no`, `yes_explicit`, `yes_implicit`) and a separate binary `stereotype` annotation. A candidate mapping for the `hate_speech` field is `no` → `0`, and both `yes_explicit` and `yes_implicit` → `1`. This mapping has **not** been applied; it requires confirmation before data transformation. The `stereotype` field is not being treated as the hate-speech label.

## Dataset inspection

The original TSV files are in `StereoQueerEval_training/` and are preserved in place. Initial inspection found these schemas in all four files:

`StereoQueerEval_id`, `yt_title`, `yt_description`, `yt_comment`, `stereotype`, `hate_speech`, `target`.

| File | Split indicated by filename | Rows | `hate_speech` counts |
|---|---:|---:|---|
| `StereoQueerEval_EN_training.tsv` | training | 2,989 | `no`: 1,407; `yes_explicit`: 810; `yes_implicit`: 772 |
| `StereoQueerEval_IT_training.tsv` | training | 2,400 | `no`: 1,160; `yes_explicit`: 659; `yes_implicit`: 581 |
| `StereoQueerEval_NL_training.tsv` | training | 2,238 | `no`: 1,127; `yes_explicit`: 624; `yes_implicit`: 487 |
| `StereoQueerEval_FA_development.tsv` | development | 100 | `no`: 53; `yes_explicit`: 30; `yes_implicit`: 17 |

These are observed row counts, not assumptions from the approximate project description. No missing cells or exact duplicate rows were observed in the initial inspection. The Italian file contains one repeated `yt_comment` value. These files are local-only and excluded from Git.

## Setup (Windows / VS Code)

The project uses the `.venv` virtual environment in the repository root. To recreate it:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Activate it in PowerShell with:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run tests with `pytest -v` after test modules have been added. Local dependencies do not include PyTorch or Transformers.

The pinned local dependencies cover data processing (`pandas`, `numpy`), conservative text handling (`ftfy`, `emoji`, `regex`), CPU baselines (`scikit-learn`), visualization (`matplotlib`, `seaborn`), configuration (`PyYAML`), tests (`pytest`), and notebooks (`jupyter`, `ipykernel`). Shekar is deferred until its compatibility and behavior can be verified against all four languages.

## Current status

Stage 1 initializes the project scaffold, records the inspected dataset schemas and annotation values, and pins the tested local dependencies. No cleaning, preprocessing, label conversion, splitting, model training, or dataset export has been performed.

## Planned project layout

```text
data/
  raw/{english,italian,dutch,farsi}/
  interim/
  processed/
  README.md
notebooks/
src/{data,preprocessing,visualization,models,evaluation,utils}/
scripts/
configs/abbreviation_dictionaries/
reports/{figures,results,error_analysis}/
tests/
StereoQueerEval_training/  Original supplied TSV files (local only)
```

## Safety and scope

- Original dataset files are never overwritten and are ignored by Git.
- No binary labels are assigned until the annotation mapping is confirmed.
- Preserve language-specific spelling, script, punctuation, and emojis in future preprocessing.
- Do not train or download XLM-RoBERTa locally; transformer work belongs in Colab.
