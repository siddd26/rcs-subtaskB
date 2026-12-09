# Multilingual Hate Speech Detection (Subtask B)

A reproducible project for **multiclass** hate-speech classification of YouTube comments in English, Italian, Dutch and Farsi (SemEval 2027 Task 8, StereoQueerEval, Subtask B). Each comment is classified as `NOT_HATE`, `IMPLICIT_HATE` or `EXPLICIT_HATE`. The work runs in two places:

- **Locally (CPU):** data inspection, cleaning, preprocessing, EDA, leakage-aware splitting, TF-IDF baselines, held-out evaluation, and export of the prepared dataset. No transformer model is downloaded or trained locally.
- **Kaggle (GPU):** fine-tuning of four multilingual transformers (`xlm-roberta-base`, `twitter-xlm-roberta-base`, `mdeberta-v3-base`, `xlm-roberta-large`) on the comment, plus one `mdeberta-v3-base` run with the video title and description as context.

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [Quick start](#quick-start)
3. [Data](#data)
4. [Local pipeline](#local-pipeline)
5. [Traditional CPU baselines](#traditional-cpu-baselines)
6. [Transformer on Kaggle](#transformer-on-kaggle)
7. [Problems faced and how they were resolved](#problems-faced-and-how-they-were-resolved)
8. [Verification](#verification)
9. [Project layout](#project-layout)
10. [Limitations, safety and scope](#limitations-safety-and-scope)

## Results at a glance

All models use the same split. Selection uses validation macro-F1 only; the test set is evaluated once per model.

| Model | Input | Where | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---:|---:|---:|
| Char 3-5-gram TF-IDF + Linear SVM (best baseline) | comment | Local CPU | 0.5036 | 0.5182 | 0.5946 |
| `FacebookAI/xlm-roberta-base` | comment | Kaggle T4 | 0.5491 | 0.5438 | 0.6216 |
| `cardiffnlp/twitter-xlm-roberta-base` | comment | Kaggle T4 | **0.5705** | **0.5771** | 0.6391 |
| `microsoft/mdeberta-v3-base` | comment | Kaggle T4 | 0.5624 | 0.5742 | 0.6399 |
| `FacebookAI/xlm-roberta-large` | comment | Kaggle T4 | 0.5622 | 0.5723 | **0.6495** |
| `microsoft/mdeberta-v3-base` + video context | comment + title/description | Kaggle T4 | 0.5508 | 0.5692 | 0.6321 |

Test F1 per class (595 `NOT_HATE`, 252 `IMPLICIT_HATE`, 300 `EXPLICIT_HATE` test comments):

| Model | NOT_HATE | IMPLICIT_HATE | EXPLICIT_HATE |
|---|---:|---:|---:|
| TF-IDF Linear SVM | 0.7239 | 0.3333 | 0.4974 |
| xlm-roberta-base | 0.7433 | 0.3407 | 0.5473 |
| twitter-xlm-roberta-base | 0.7470 | **0.3936** | 0.5906 |
| mdeberta-v3-base (comment) | 0.7645 | 0.3925 | 0.5656 |
| xlm-roberta-large | **0.7696** | 0.3541 | **0.5932** |
| mdeberta-v3-base (+ video context) | 0.7619 | 0.3844 | 0.5612 |

How to read these numbers:

- Every transformer beats the best CPU baseline (test macro-F1 0.5182); `twitter-xlm-roberta-base` has the best validation and test macro-F1, about 6 points above the baseline on test.
- The four comment-only transformers are within 0.034 test macro-F1 of each other (0.5438 to 0.5771).
- `IMPLICIT_HATE` is the hardest class for every model: most implicit comments are predicted as `NOT_HATE`.
- Each transformer was trained once with one seed, so differences of a point or two are indicative rather than conclusive.
- Farsi has only 14 test comments, so Farsi scores are not reliable estimates.

## Quick start

The local project uses Python 3.9 and the `.venv` virtual environment in the repository root:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
pytest -v
```

The local pipeline needs the original TSV files in `data/raw/<language>/` (paths in `configs/datasets.yaml`; the folder is Git-ignored). Run the stages in this order:

```powershell
python -m scripts.inspect_datasets   # validate sources, write data/interim/multilingual_combined.csv
python -m scripts.clean_datasets     # data/processed/multilingual_cleaned.csv
python -m scripts.preprocess_text    # data/processed/multilingual_preprocessed.csv
python -m scripts.run_eda            # reports/dataset_summary.md + reports/figures/
python -m scripts.split_dataset      # data/processed/multilingual_split.csv + reports/split_report.md
python -m scripts.train_baselines    # reports/results/baseline_validation.csv + models/traditional/
python -m scripts.evaluate_models    # reports/results/model_evaluation.md (test set, once)
python -m scripts.export_for_colab   # data/processed/multilingual_colab.csv (input for Kaggle)
```

The notebooks in `notebooks/` run the same stages and work when Jupyter is started from either the project root or `notebooks/`. The transformer stage runs on Kaggle; see [Transformer on Kaggle](#transformer-on-kaggle).

Local dependencies cover data processing (`pandas`, `numpy`), text handling (`ftfy`, `emoji`, `regex`), CPU baselines (`scikit-learn`), visualization (`matplotlib`, `seaborn`), configuration (`PyYAML`), tests (`pytest`), and notebooks (`jupyter`, `ipykernel`). PyTorch and Transformers are intentionally not local dependencies.

## Data

Full exploration tables and distributions: [EDA report](./reports/dataset_summary.md).

The four source TSVs share these columns: `StereoQueerEval_id`, `yt_title`, `yt_description`, `yt_comment`, `stereotype`, `hate_speech`, `target`. Comments are tied to YouTube video titles and descriptions. The source filenames mark English, Italian and Dutch as training data and the much smaller Farsi file as development data.

| Source file | Source split | Rows | `no` | `yes_implicit` | `yes_explicit` |
|---|---|---:|---:|---:|---:|
| `StereoQueerEval_EN_training.tsv` | training | 2,989 | 1,407 | 772 | 810 |
| `StereoQueerEval_IT_training.tsv` | training | 2,400 | 1,160 | 581 | 659 |
| `StereoQueerEval_NL_training.tsv` | training | 2,238 | 1,127 | 487 | 624 |
| `StereoQueerEval_FA_development.tsv` | development | 100 | 53 | 17 | 30 |

**Label mapping.** `hate_speech` = `no` → `0` (`NOT_HATE`), `yes_implicit` → `1` (`IMPLICIT_HATE`), `yes_explicit` → `2` (`EXPLICIT_HATE`), configured in `configs/datasets.yaml`. `stereotype` is a separate annotation and is not used as the label. The original annotations remain unchanged.

**Key observations**

- There are 7,727 comments: English 2,989 (38.7%), Italian 2,400 (31.1%), Dutch 2,238 (29.0%) and Farsi 100 (1.3%). The language distribution is strongly uneven.
- The classes are imbalanced: 3,747 `NOT_HATE` (48.5%), 1,857 `IMPLICIT_HATE` (24.0%) and 2,123 `EXPLICIT_HATE` (27.5%). Farsi has only 17 implicit comments.
- There are no missing cells and no exact duplicate rows. One Italian comment text appears twice under distinct source IDs, and both records are kept. There are 7,726 unique cleaned comments, with no cross-language repeats and no repeated-text label conflicts.
- Lengths are long-tailed: 78 rows exceed the 99th-percentile threshold of 950.2 characters.
- Comments may rely on video context, irony, emojis, slang or indirect phrasing. Implicit hate in particular often depends on what the video is about.

**Objective and metric.** The task is multiclass classification with one shared multilingual model. Macro-F1 over the three classes is the primary metric and is used for all model selection, so the smaller hate classes count as much as `NOT_HATE`. Accuracy, macro precision/recall, per-class precision/recall/F1 and confusion matrices are supporting metrics. The test set is never used for tuning.

## Local pipeline

### Cleaning

Cleaning is conservative. It collapses whitespace and trims edges into `clean_text`, while `text` keeps each source comment exactly as read. It removes only exact duplicate full rows and drops missing or whitespace-only comments; the data has none of either.

### Multilingual preprocessing

`scripts.preprocess_text` writes a separate `model_text` column next to the untouched `text` and `clean_text`; models are trained on `model_text`. Every step is configured in `configs/preprocessing.yaml` and applied in this order:

| Step | What it does | Why | Rows affected |
|---|---|---|---:|
| `ftfy` repair | Fixes mis-decoded text (mojibake) and curly quotes | Same character should look the same to the model | 463 |
| Unicode NFKC | Folds compatibility forms, e.g. `…` → `...`, full-width letters | Removes visually identical variants | 82 |
| Persian characters | Arabic `ي`/`ك` → Persian `ی`/`ک` | Standard Persian spelling | 0 (none present) |
| URLs and mentions | `<URL>` and `<USER>` placeholders | Links and user names carry no label signal and leak identities | 1 URL, 1 mention |
| Elongation | A letter or emoji repeated 3+ times is cut to 2 (`sooooo` → `soo`) | Keeps the emphasis signal while merging spelling variants; digits are left alone | 378 |
| Punctuation runs | `!!!!`, `????`, `,,,,` cut to 2; 4+ dots become `...` | Same reason as elongation | 329 |
| Emoji to text | 😂 → ` :face with tears of joy: ` | Gives tokenizers readable words instead of rare symbols | 1,205 |
| Invisible characters | Removes zero-width spaces/joiners, BOM, direction marks and variation selectors; **keeps ZWNJ** (U+200C), which is part of Persian spelling | Hidden characters split words without changing how they look | 233 |
| Whitespace | Collapses runs of spaces | Tidy input | — |

In total `model_text` differs from `clean_text` in 2,212 of 7,727 rows. Two optional steps stay **disabled**:

- **Spelling normalisation:** per-language maps exist but are empty, because no correction has been verified against the data; there is no automatic spell checker.
- **Abbreviation expansion:** small dictionaries exist (English `u`, `btw`, `idk`, `imo`, `omg`, `lol`; Italian `cmq`, `xke`, `xké`, `nn`, `tvb`; Dutch `mss`, `wss`, `idd`; Farsi empty), but expanding them was not shown to help and risks changing meaning (for example the ambiguous `ur`).

No translation, casing change or stop-word removal is applied, because the multilingual models were trained on natural text. The [Shekar](https://github.com/amirivojdan/shekar) Farsi `Normalizer` is not used: it can change spacing, punctuation and word forms in ways not verified against this dataset's Farsi slang and ZWNJ usage. [`reports/preprocessing_comparison.md`](./reports/preprocessing_comparison.md) shows each setting on synthetic examples, with no dataset comments copied.

### Video context

`scripts.export_for_colab` also writes `context_text`: the video title and description joined with ` | `, cleaned and preprocessed with the same settings as the comments. It is used only by the context variant of the transformer, as a second input segment.

### Exploratory data analysis

`scripts.run_eda` (or `notebooks/02_exploratory_data_analysis.ipynb`) writes [`reports/dataset_summary.md`](./reports/dataset_summary.md) and the language, label and length plots in `reports/figures/`. Vocabulary tables are computed per language and per language/label. Candidate comments for manual review are saved to the Git-ignored `reports/error_analysis/`.

### Splitting

`scripts.split_dataset` creates a reproducible 70/15/15 train/validation/test split, configured in `configs/split_config.yaml`.

- **Leakage prevention:** rows are grouped by source title/description and by identical cleaned text before folds are assigned, so comments under the same video never cross splits.
- **Balance:** folds are stratified by language and hate / not-hate. The full multiclass label is too sparse for this in Farsi (17 implicit comments for 20 folds), so the class proportions are checked instead of enforced.

| Split | Rows | NOT_HATE | IMPLICIT_HATE | EXPLICIT_HATE | EN | IT | NL | FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 5,405 (69.95%) | 2,615 | 1,306 | 1,484 | 2,124 | 1,657 | 1,553 | 71 |
| validation | 1,175 (15.21%) | 537 | 299 | 339 | 442 | 375 | 343 | 15 |
| test | 1,147 (14.84%) | 595 | 252 | 300 | 423 | 368 | 342 | 14 |

Details are in [`reports/split_report.md`](./reports/split_report.md).

### Export for GPU training

`scripts.export_for_colab` writes `data/processed/multilingual_colab.csv` with `text`, `clean_text`, `model_text`, `context_text`, `label`, `language`, `source_dataset` and `split`. It does not tokenize or train.

## Traditional CPU baselines

`scripts.train_baselines` trains Logistic Regression, Linear SVM and Complement Naive Bayes on word unigram/bigram and character 3-5-gram TF-IDF features of `model_text` (`configs/model_config.yaml`). Training uses only `train`; comparison uses `validation`.

Validation results (macro precision/recall are unweighted means over the three classes):

| Model | TF-IDF features | Macro-F1 | Accuracy | Macro precision | Macro recall |
|---|---|---:|---:|---:|---:|
| Linear SVM | Character 3-5-grams | **0.5036** | 0.5651 | 0.5185 | 0.5063 |
| Linear SVM | Word unigrams/bigrams | 0.4822 | 0.5438 | 0.4997 | 0.4852 |
| Complement Naive Bayes | Word unigrams/bigrams | 0.4788 | 0.5438 | 0.4993 | 0.4830 |
| Logistic Regression | Character 3-5-grams | 0.4695 | 0.5651 | 0.5476 | 0.4828 |
| Logistic Regression | Word unigrams/bigrams | 0.4463 | 0.5455 | 0.5217 | 0.4627 |
| Complement Naive Bayes | Character 3-5-grams | 0.3939 | 0.5226 | 0.5185 | 0.4265 |

`scripts.evaluate_models` picks the highest validation macro-F1 (character TF-IDF Linear SVM) and evaluates it once on the test set:

- **Overall:** test macro-F1 0.5182, accuracy 0.5946, macro precision 0.5328, macro recall 0.5150.
- **By language:** test macro-F1 0.5198 EN, 0.5098 IT, 0.5441 NL, 0.1667 FA (Farsi from 14 comments).
- **By class:** F1 0.7239 `NOT_HATE`, 0.3333 `IMPLICIT_HATE`, 0.4974 `EXPLICIT_HATE`.

Outputs:

- **Tracked report:** [`reports/results/model_evaluation.md`](./reports/results/model_evaluation.md), including per-class metrics and confusion matrices per language.
- **Git-ignored:** the metric CSVs, test predictions and error exports (`missed_hate`, `false_alarms`, `hate_type_confusions`, `correct_predictions`), because they contain comment text. `notebooks/04_error_analysis.ipynb` supports manual review of them.

## Transformer on Kaggle

### Models and settings

Four multilingual encoders that cover all four languages are fine-tuned on the comment: `FacebookAI/xlm-roberta-base`, `cardiffnlp/twitter-xlm-roberta-base` (XLM-R base further pre-trained on multilingual tweets), `microsoft/mdeberta-v3-base` and `FacebookAI/xlm-roberta-large`. `microsoft/mdeberta-v3-base` is also trained with the video context.

| Setting | Value |
|---|---|
| Input (comment only) | `model_text`, truncated to 256 tokens |
| Input (with context) | `model_text` as segment 1, `context_text` as segment 2, 384 tokens, longest segment truncated first |
| Learning rate / batch | xlm-roberta-base and twitter-xlm-roberta-base: 2e-5 / 16; mdeberta-v3-base: 3e-5 / 16; xlm-roberta-large: 1e-5 / 8 with 2-step gradient accumulation (effective 16) |
| Epochs | 4; best epoch chosen by validation macro-F1 |
| Optimizer | AdamW (weight decay 0.01), 10% linear warmup, gradient clipping at 1.0 |
| Precision | fp16 for the XLM-R models; fp32 for mdeberta-v3-base (DeBERTa-v3 is unstable under fp16) |
| Seed | 42 |

Training uses `train`; the best epoch's checkpoint is evaluated **once** on `test`.

### How it is organised

- **Training script:** [`scripts/hf_benchmark.py`](./scripts/hf_benchmark.py). `SELECTED_MODEL` picks the model and `USE_CONTEXT=1` switches on the context segment.
- **Data build:** [`scripts/build_kaggle_data.py`](./scripts/build_kaggle_data.py) runs the project pipeline on Kaggle from the original TSVs, with the pinned package versions, and stops unless the result is byte-identical to the local `multilingual_colab.csv` (MD5 `c15e8724c47f9f147a9ef92930d6a97d`, line endings normalised). It also checks the MD5 of each original TSV.
- **Notebooks:** [`notebooks/kaggle/`](./notebooks/kaggle/) has one numbered notebook per run, written by `scripts/make_kaggle_notebooks.py`. Each clones this repository at a fixed commit to build the data, then trains with the full code of `hf_benchmark.py` shown in the notebook; a test checks that this code matches the script. Notebooks stop at the first failing step.
- **Input:** the private Kaggle dataset `rcs-dataset`, holding the four original TSVs. It stays private because it contains raw comments.
- **Outputs per run:** `summary.csv`, `per_language.csv`, `history_<model>.csv`, `predictions_<model>.csv` (validation and test, with class probabilities) and `run_info.json`, in `/kaggle/working/outputs/<model>/`. Predictions contain comment text and are not committed.
- **Saved model per run:** the selected checkpoint is written separately to `/kaggle/working/models/<model>/` (`<model>_context` for the context run) in Hugging Face format: `model.safetensors`, `config.json`, the tokenizer files, and `inference_config.json` with the label mapping, input column, maximum length and selected epoch. It can be loaded with `AutoModelForSequenceClassification.from_pretrained(<folder>)` and `AutoTokenizer.from_pretrained(<folder>)`; inputs must be preprocessed like `model_text` (`configs/preprocessing.yaml`). Model files are large (1.13 GB for each base model, 2.26 GB for xlm-roberta-large) and are not committed.
- **Trained models:** [`notebooks/kaggle/06-collect-models.ipynb`](./notebooks/kaggle/06-collect-models.ipynb) (Kaggle: `rcs-subtaskB-06-collect-models`, CPU only) takes the outputs of runs 01–05 as inputs, copies only their `models/<name>/` folders and checks that each model loads with the three labels. Its output is the private Kaggle dataset [`rcs-subtaskb-models`](https://www.kaggle.com/datasets/siddharthhhh/rcs-subtaskb-models) (6.78 GB): one folder per run, with no predictions or comment text.

### Runs

Training time covers fine-tuning plus validation and test prediction, as recorded by the script. Total is the notebook's full execution time, including building the data and downloading the model; time waiting in Kaggle's GPU queue is excluded.

| Kaggle notebook | Input | Kaggle version | Repository commit | Training time | Total run time | Best epoch | Saved model |
|---|---|---|---|---:|---:|---:|---:|
| `rcs-subtaskB-01-xlm-roberta-base` | comment | 4 | `5140879` | 5.6 min | ~11.2 min | 4 | 1.13 GB |
| `rcs-subtaskB-02-twitter-xlm-roberta-base` | comment | 6 | `5140879` | 5.9 min | ~11.9 min | 4 | 1.13 GB |
| `rcs-subtaskB-03-mdeberta-v3-base` | comment | 7 | `5140879` | 17.1 min | ~22.8 min | 4 | 1.13 GB |
| `rcs-subtaskB-04-xlm-roberta-large` | comment | 2 | `5140879` | 13.9 min | ~19.7 min | 4 | 2.26 GB |
| `rcs-subtaskB-05-mdeberta-v3-base-context` | comment + video context | 3 | `5140879` | 38.8 min | ~44.7 min | 3 | 1.13 GB |

### Evaluation metrics

**Validation macro-F1 per epoch** (selected epoch in bold):

| Model | Input | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 |
|---|---|---:|---:|---:|---:|
| xlm-roberta-base | comment | 0.3423 | 0.5074 | 0.5377 | **0.5491** |
| twitter-xlm-roberta-base | comment | 0.4357 | 0.5427 | 0.5625 | **0.5705** |
| mdeberta-v3-base | comment | 0.4006 | 0.5572 | 0.5539 | **0.5624** |
| xlm-roberta-large | comment | 0.3767 | 0.5567 | 0.5470 | **0.5622** |
| mdeberta-v3-base | comment + video context | 0.3190 | 0.5291 | **0.5508** | 0.5402 |

**Held-out test results**, evaluated once with the selected checkpoint:

| Model | Input | Language | Rows | Macro-F1 | Accuracy | Macro precision | Macro recall |
|---|---|---|---:|---:|---:|---:|---:|
| xlm-roberta-base | comment | overall | 1,147 | 0.5438 | 0.6216 | 0.5641 | 0.5413 |
| | | EN | 423 | 0.5821 | 0.6525 | 0.5973 | 0.5805 |
| | | IT | 368 | 0.5263 | 0.5951 | 0.5459 | 0.5238 |
| | | NL | 342 | 0.5262 | 0.6257 | 0.5587 | 0.5229 |
| | | FA | 14 | 0.2279 | 0.2857 | 0.2476 | 0.2917 |
| twitter-xlm-roberta-base | comment | overall | 1,147 | 0.5771 | 0.6391 | 0.5889 | 0.5732 |
| | | EN | 423 | 0.6127 | 0.6643 | 0.6245 | 0.6056 |
| | | IT | 368 | 0.5511 | 0.6114 | 0.5596 | 0.5514 |
| | | NL | 342 | 0.5627 | 0.6433 | 0.5816 | 0.5570 |
| | | FA | 14 | 0.4683 | 0.5000 | 0.5000 | 0.5833 |
| mdeberta-v3-base | comment | overall | 1,147 | 0.5742 | 0.6399 | 0.5887 | 0.5672 |
| | | EN | 423 | 0.5702 | 0.6430 | 0.5869 | 0.5626 |
| | | IT | 368 | 0.5733 | 0.6277 | 0.5881 | 0.5687 |
| | | NL | 342 | 0.5691 | 0.6491 | 0.5848 | 0.5616 |
| | | FA | 14 | 0.6575 | 0.6429 | 0.7111 | 0.7500 |
| xlm-roberta-large | comment | overall | 1,147 | 0.5723 | 0.6495 | 0.5916 | 0.5723 |
| | | EN | 423 | 0.5812 | 0.6572 | 0.5987 | 0.5819 |
| | | IT | 368 | 0.5866 | 0.6495 | 0.6052 | 0.5860 |
| | | NL | 342 | 0.5419 | 0.6462 | 0.5643 | 0.5429 |
| | | FA | 14 | 0.5053 | 0.5000 | 0.5675 | 0.6250 |
| mdeberta-v3-base | comment + video context | overall | 1,147 | 0.5692 | 0.6321 | 0.5720 | 0.5688 |
| | | EN | 423 | 0.5668 | 0.6265 | 0.5697 | 0.5653 |
| | | IT | 368 | 0.5928 | 0.6467 | 0.5931 | 0.5985 |
| | | NL | 342 | 0.5487 | 0.6287 | 0.5605 | 0.5433 |
| | | FA | 14 | 0.4718 | 0.5000 | 0.6833 | 0.5833 |

**Per-class test metrics:**

| Model | Input | Class | Precision | Recall | F1 | Support |
|---|---|---|---:|---:|---:|---:|
| xlm-roberta-base | comment | NOT_HATE | 0.6866 | 0.8101 | 0.7433 | 595 |
| | | IMPLICIT_HATE | 0.4510 | 0.2738 | 0.3407 | 252 |
| | | EXPLICIT_HATE | 0.5548 | 0.5400 | 0.5473 | 300 |
| twitter-xlm-roberta-base | comment | NOT_HATE | 0.7072 | 0.7916 | 0.7470 | 595 |
| | | IMPLICIT_HATE | 0.4649 | 0.3413 | 0.3936 | 252 |
| | | EXPLICIT_HATE | 0.5946 | 0.5867 | 0.5906 | 300 |
| mdeberta-v3-base | comment | NOT_HATE | 0.7172 | 0.8185 | 0.7645 | 595 |
| | | IMPLICIT_HATE | 0.4141 | 0.3730 | 0.3925 | 252 |
| | | EXPLICIT_HATE | 0.6349 | 0.5100 | 0.5656 | 300 |
| xlm-roberta-large | comment | NOT_HATE | 0.7210 | 0.8252 | 0.7696 | 595 |
| | | IMPLICIT_HATE | 0.4765 | 0.2817 | 0.3541 | 252 |
| | | EXPLICIT_HATE | 0.5773 | 0.6100 | 0.5932 | 300 |
| mdeberta-v3-base | comment + video context | NOT_HATE | 0.7448 | 0.7798 | 0.7619 | 595 |
| | | IMPLICIT_HATE | 0.4218 | 0.3532 | 0.3844 | 252 |
| | | EXPLICIT_HATE | 0.5495 | 0.5733 | 0.5612 | 300 |

**Test confusion matrix** (rows: true class; columns: predicted `NOT_HATE` / `IMPLICIT_HATE` / `EXPLICIT_HATE`):

| Model | True NOT_HATE | True IMPLICIT_HATE | True EXPLICIT_HATE |
|---|---|---|---|
| TF-IDF Linear SVM | 468 / 63 / 64 | 113 / 71 / 68 | 117 / 40 / 143 |
| xlm-roberta-base | 482 / 48 / 65 | 118 / 69 / 65 | 102 / 36 / 162 |
| twitter-xlm-roberta-base | 471 / 60 / 64 | 110 / 86 / 56 | 85 / 39 / 176 |
| mdeberta-v3-base (comment) | 487 / 71 / 37 | 107 / 94 / 51 | 85 / 62 / 153 |
| xlm-roberta-large | 491 / 48 / 56 | 103 / 71 / 78 | 87 / 30 / 183 |
| mdeberta-v3-base (+ video context) | 464 / 67 / 64 | 86 / 89 / 77 | 73 / 55 / 172 |

### Questions: with and without video context

Both runs use `microsoft/mdeberta-v3-base` with identical settings; only the input differs (see [Video context](#video-context)).

| Question | Without context | With context | Answer |
|---|---:|---:|---|
| Overall test macro-F1? | **0.5742** | 0.5692 | Slightly lower with context |
| Validation macro-F1 (used for selection)? | **0.5624** | 0.5508 | Lower with context |
| Implicit hate found (of 252)? | **94** (F1 **0.3925**) | 89 (F1 0.3844) | Slightly fewer with context |
| Explicit hate found (of 300)? | 153 (F1 **0.5656**) | **172** (F1 0.5612) | More found with context, but with more false alarms, so F1 is about the same |
| Non-hate kept as non-hate (of 595)? | **487** | 464 | Fewer with context |
| Test macro-F1 by language (EN / IT / NL)? | **0.5702** / 0.5733 / **0.5691** | 0.5668 / **0.5928** / 0.5487 | Higher in Italian, lower in English and Dutch |
| Best epoch? | 4 | 3 | Similar |
| Training time? | **17.1 min** | 38.8 min | About 2.3 times longer with context (384 instead of 256 tokens) |
| Does video context help overall? | | | No measurable gain: the overall difference (0.005) is within what a single seed can show, and gains on explicit recall and Italian are offset by losses elsewhere |

What the metrics show:

- **Every transformer beats the baseline on every class**, most on `EXPLICIT_HATE` (F1 0.5473 to 0.5932 against 0.4974).
- **Pre-training on tweets helps.** `twitter-xlm-roberta-base` and `xlm-roberta-base` share architecture and settings; the tweet-pre-trained model is 3.3 points higher on test macro-F1 and finds 86 instead of 69 implicit comments.
- **The larger model does not win overall.** `xlm-roberta-large` has the highest accuracy and `NOT_HATE`/`EXPLICIT_HATE` F1, but finds only 71 of 252 implicit comments, so its macro-F1 is below `twitter-xlm-roberta-base`.
- **Implicit hate is mostly missed, not confused.** For every comment-only model, more implicit test comments are predicted `NOT_HATE` than `IMPLICIT_HATE` (for example 110 against 86 for `twitter-xlm-roberta-base`).
- **All four comment-only runs reach their best validation score at the last epoch (4)**; the context run peaks at epoch 3.

## Problems faced and how they were resolved

| # | Stage | Problem | Impact | Resolution |
|---|---|---|---|---|
| 1 | GPU environment | The Google Colab GPU did not work, for an unknown reason | Transformer fine-tuning could not run on Colab | Fine-tuning moved to Kaggle notebooks (1 × Tesla T4) |
| 2 | Training: mdeberta-v3-base | mdeberta took far longer than other base models and failed several times. The first completed run had `loss=nan` from epoch 1 and predicted a single class | Repeated GPU time with no usable model | Cause: recent `transformers` versions load weights in the checkpoint's stored dtype, so trainable weights were fp16 and AdamW diverged. Fix: `model.float()` before training, a logged parameter dtype, and an early stop on non-finite loss. Training is stable since, but fp32 makes each run about 17 minutes |
| 3 | Kaggle environment | Kaggle's Python has no `ensurepip`, so creating a virtual environment for the pinned pipeline packages failed. The notebook continued to the training cell and only failed there | One wasted GPU run | `build_kaggle_data.py` installs the pinned packages into a separate folder placed first on `PYTHONPATH`; the notebooks now stop at the first failing step |
| 4 | Kaggle queue | Saved notebook versions stayed in Kaggle's GPU queue for over two hours | Results delayed | Runs were queued one at a time instead of in parallel |
| 5 | Reproducibility | `reports/dataset_summary.md` had its heading edited by hand, but `src/visualization/eda.py` still generated the old heading | Running EDA silently undid the edit | The generator writes the edited heading, so running EDA reproduces the tracked report exactly |

## Verification

Checks carried out on 2026-12-10:

| Check | Result |
|---|---|
| Unit tests (`pytest`, 71 tests) | All pass |
| Local pipeline from `data/raw/` (inspect, clean, preprocess, EDA, split, baselines, evaluation, export) | Runs end to end; tracked reports match the generated files |
| Notebooks `01`–`04` | Execute without errors on the project `.venv` |
| Kaggle data build | On Kaggle and on a clean local clone, `build_kaggle_data.py` reproduces `multilingual_colab.csv` byte for byte (MD5 `c15e8724…`); all four TSVs match the original release checksums |
| Split | 7,727 rows; no title/description group or identical comment crosses splits |
| Kaggle metrics | For all five runs, macro-F1, accuracy, macro precision and recall, and per-class precision, recall and F1 recomputed from the confusion matrices match `summary.csv` and `per_language.csv`; the per-language test confusion matrices add up to each run's overall test matrix |
| Saved models | All five models in `rcs-subtaskb-models` load with `AutoModelForSequenceClassification` and map to `NOT_HATE` / `IMPLICIT_HATE` / `EXPLICIT_HATE` (checked by `06-collect-models`) |
| README figures | Counts, baseline metrics and transformer metrics match the generated reports and Kaggle outputs |

## Project layout

```text
configs/
  {datasets,preprocessing,split_config,model_config}.yaml
  abbreviation_dictionaries/{english,italian,dutch,farsi}.json
data/                       Local only; Git-ignored
  raw/{english,italian,dutch,farsi}/   Original TSV files
  interim/multilingual_combined.csv
  processed/multilingual_{cleaned,preprocessed,split,colab}.csv
src/
  data/{load_data,validate_data,combine_datasets,splitting,prepare_training_data}.py
  preprocessing/{label_mapping,cleaning,emoji_processing,spelling_normalisation,abbreviation_expansion,text_preprocessing}.py
  visualization/eda.py
  models/traditional_models.py
  evaluation/{metrics,error_analysis}.py
scripts/{inspect_datasets,clean_datasets,preprocess_text,run_eda,split_dataset,train_baselines,evaluate_models,export_for_colab}.py
scripts/build_kaggle_data.py   Builds the training CSV on Kaggle from the original TSVs
scripts/hf_benchmark.py        Kaggle GPU fine-tuning script
scripts/make_kaggle_notebooks.py  Writes notebooks/kaggle/ from hf_benchmark.py
notebooks/{01_dataset_inspection,02_exploratory_data_analysis,03_traditional_ml_experiments,04_error_analysis}.ipynb
notebooks/kaggle/{01-xlm-roberta-base,02-twitter-xlm-roberta-base,03-mdeberta-v3-base,04-xlm-roberta-large,05-mdeberta-v3-base_context,06-collect-models}.ipynb
models/traditional/         Fitted baseline pipelines (Git-ignored)
reports/
  dataset_summary.md, preprocessing_comparison.md, split_report.md   Tracked
  results/model_evaluation.md                                        Tracked
  figures/, error_analysis/, results/*.csv                           Generated (Git-ignored)
tests/test_*.py             15 test modules
```

## Limitations, safety and scope

- Farsi has 100 comments in total and 14 in the test set, so no Farsi-specific conclusion is reliable.
- Transformer results come from a single seed and a single split.
- Sarcasm is an analysis focus, not a model capability.
- The original dataset files are never modified and are excluded from Git, as are all files containing comment text (predictions, error exports, Kaggle outputs). The Kaggle dataset is private.
- Source labels are mapped through the explicit configuration; the original annotations stay in the raw files.
- Transformers are not trained or downloaded locally; GPU work runs on Kaggle.
