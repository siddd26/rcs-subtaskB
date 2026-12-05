# Multilingual Hate Speech Detection

A reproducible local workflow for inspecting and preparing English, Italian, Dutch, and Farsi comments for hate-speech classification. Traditional machine-learning baselines and data analysis will run locally; transformer fine-tuning with `FacebookAI/xlm-roberta-base` is reserved for Google Colab. No transformer model is downloaded or trained locally.

## Classification objective

The target task is binary classification:

- `0` = `NOT_HATE`
- `1` = `HATE`

The source files contain a three-valued `hate_speech` annotation (`no`, `yes_explicit`, `yes_implicit`) and a separate binary `stereotype` annotation. For the binary hate-speech task, `no` maps to `0`, while both `yes_explicit` and `yes_implicit` map to `1`; the two affirmative hate categories are combined. This explicit mapping is in `configs/datasets.yaml`. The separate `stereotype` field is not used as the hate-speech label, and the original source annotations remain unchanged.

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

The combined interim dataset contains 7,727 rows with the schema `text`, `label`, `language`, `source_dataset`. Its binary counts are 3,747 `NOT_HATE` and 3,980 `HATE`. `reports/initial_dataset_inspection.md` is generated from the source TSVs and contains the per-file validation and label counts. The combined CSV is local output and is ignored by Git.

Cleaning is conservative: it collapses whitespace and trims edges into `clean_text`, while `text` remains byte-for-byte equivalent at the decoded-string level to the source comment. It removes only exact duplicate full source rows and drops missing or whitespace-only comments. The current datasets contain no missing/empty comments or exact duplicate rows; the two Italian rows with the same comment text have distinct source IDs and are both retained. No language-specific Unicode, punctuation, casing, or emoji normalization is performed. Run it with `python -m scripts.clean_datasets`; it writes `data/processed/multilingual_cleaned.csv` and `reports/cleaning_report.md`.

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

Run tests with:

```powershell
pytest -v
```

Inspect, validate, and combine configured data with:

```powershell
python -m scripts.inspect_datasets
```

Local dependencies do not include PyTorch or Transformers.

The pinned local dependencies cover data processing (`pandas`, `numpy`), conservative text handling (`ftfy`, `emoji`, `regex`), CPU baselines (`scikit-learn`), visualization (`matplotlib`, `seaborn`), configuration (`PyYAML`), tests (`pytest`), and notebooks (`jupyter`, `ipykernel`). Shekar is deferred until its compatibility and behavior can be verified against all four languages.

## Current status

Stages 1 through 3 are complete: project setup, dataset loading/validation/combination, and conservative cleaning are implemented and tested. Text preprocessing, EDA, splitting, baseline modeling, and Colab export have not been performed.

## Project layout

```text
data/
  raw/{english,italian,dutch,farsi}/
  interim/
    multilingual_combined.csv  Generated locally; ignored by Git
  processed/multilingual_cleaned.csv  Generated locally; ignored by Git
  README.md
notebooks/
src/
  data/{load_data,validate_data,combine_datasets}.py
  preprocessing/{label_mapping,cleaning}.py
  visualization/
  models/
  evaluation/
  utils/
scripts/{inspect_datasets,clean_datasets}.py
configs/datasets.yaml
configs/abbreviation_dictionaries/
reports/{figures,results,error_analysis}/
reports/{initial_dataset_inspection,cleaning_report}.md
tests/{test_data_loading,test_data_validation,test_label_mapping,test_combine_datasets,test_cleaning}.py
StereoQueerEval_training/  Original supplied TSV files (local only)
```

## Safety and scope

- Original dataset files are never overwritten and are ignored by Git.
- Source `hate_speech` labels are mapped using the explicit configuration; the original annotations are preserved in raw files.
- Preserve language-specific spelling, script, punctuation, and emojis in future preprocessing.
- Do not train or download XLM-RoBERTa locally; transformer work belongs in Colab.
