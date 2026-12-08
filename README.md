# Multilingual Hate Speech Detection

A reproducible project for binary hate-speech classification of YouTube comments in English, Italian, Dutch, and Farsi (StereoQueerEval data). The work runs in two places:

- **Locally (CPU):** data inspection, cleaning, preprocessing, EDA, leakage-aware splitting, TF-IDF baselines, held-out evaluation, and export of the prepared dataset. No transformer model is downloaded or trained locally.
- **Kaggle (GPU):** fine-tuning of four multilingual Hugging Face encoders on the exported dataset, one notebook per model.

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [Quick start](#quick-start)
3. [Data](#data)
4. [Local pipeline](#local-pipeline)
5. [Traditional CPU baselines](#traditional-cpu-baselines)
6. [Transformer benchmark on Kaggle](#transformer-benchmark-on-kaggle)
7. [Problems faced and how they were resolved](#problems-faced-and-how-they-were-resolved)
8. [Verification](#verification)
9. [Project layout](#project-layout)
10. [Limitations, safety and scope](#limitations-safety-and-scope)

## Results at a glance

All models use the same split. Selection uses validation macro-F1 only; the test set is evaluated once per model.

| Model | Where | Val macro-F1 | Test macro-F1 | Test accuracy | Test HATE precision | Test HATE recall |
|---|---|---:|---:|---:|---:|---:|
| Char 3-5-gram TF-IDF + Logistic Regression (best baseline) | Local CPU | 0.7255 | 0.7005 | 0.7010 | 0.6635 | 0.7681 |
| `FacebookAI/xlm-roberta-base` | Kaggle T4 | 0.7307 | 0.7218 | 0.7219 | 0.7026 | 0.7319 |
| `cardiffnlp/twitter-xlm-roberta-base` | Kaggle T4 | 0.7403 | 0.7462 | 0.7463 | 0.7293 | 0.7518 |
| `microsoft/mdeberta-v3-base` | Kaggle T4 | **0.7420** | 0.7138 | 0.7149 | 0.6692 | 0.8062 |
| `FacebookAI/xlm-roberta-large` | Kaggle T4 | 0.7189 | **0.7498** | 0.7507 | 0.7519 | 0.7192 |

Test macro-F1 by language (EN 423, IT 368, NL 342, FA 14 test comments):

| Model | EN | IT | NL | FA (n=14) |
|---|---:|---:|---:|---:|
| TF-IDF Logistic Regression | 0.7127 | 0.7030 | 0.6929 | 0.3778 |
| xlm-roberta-base | 0.7376 | 0.7220 | 0.7130 | 0.3538 |
| twitter-xlm-roberta-base | 0.7491 | 0.7689 | 0.7270 | 0.4759 |
| mdeberta-v3-base | 0.7060 | 0.7291 | 0.7161 | 0.4269 |
| xlm-roberta-large | 0.7431 | 0.7527 | 0.7607 | 0.5625 |

How to read these numbers:

- All four transformers beat the best CPU baseline on test macro-F1.
- By the project's selection rule (validation macro-F1), `mdeberta-v3-base` (0.7420) and `twitter-xlm-roberta-base` (0.7403) are effectively tied. On test, `xlm-roberta-large` and `twitter-xlm-roberta-base` score highest. `twitter-xlm-roberta-base` is the most consistent across validation and test, and it trains in about 5.5 minutes.
- Each transformer was trained once with one seed, and the differences are a few F1 points, so the ranking is indicative rather than conclusive.
- Farsi has only 14 test comments, so Farsi scores are not reliable estimates.

## Quick start

The local project uses Python 3.9 and the `.venv` virtual environment in the repository root:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
pytest -v
```

The local pipeline needs the original TSV files in `StereoQueerEval_training/` (paths in `configs/datasets.yaml`; the folder is Git-ignored). Run the stages in this order:

```powershell
python -m scripts.inspect_datasets   # validate sources, write data/interim/multilingual_combined.csv
python -m scripts.clean_datasets     # data/processed/multilingual_cleaned.csv
python -m scripts.preprocess_text    # data/processed/multilingual_preprocessed.csv
python -m scripts.run_eda            # reports/dataset_summary.md + reports/figures/
python -m scripts.split_dataset      # data/processed/multilingual_split.csv + reports/split_report.md
python -m scripts.train_baselines    # reports/results/baseline_validation.csv + models/traditional/
python -m scripts.evaluate_models    # reports/results/model_evaluation.md (test set, once)
python -m scripts.export_for_colab   # data/processed/multilingual_colab.csv (input for Kaggle/Colab)
```

The transformer stage runs on Kaggle; see [Transformer benchmark on Kaggle](#transformer-benchmark-on-kaggle).

Local dependencies cover data processing (`pandas`, `numpy`), conservative text handling (`ftfy`, `emoji`, `regex`), CPU baselines (`scikit-learn`), visualization (`matplotlib`, `seaborn`), configuration (`PyYAML`), tests (`pytest`), and notebooks (`jupyter`, `ipykernel`). PyTorch and Transformers are intentionally not local dependencies.

## Data

Full exploration tables and distributions: [EDA report](./reports/dataset_summary.md).

The four source TSVs share these columns: `StereoQueerEval_id`, `yt_title`, `yt_description`, `yt_comment`, `stereotype`, `hate_speech`, `target`. Comments are tied to YouTube video titles and descriptions. The source filenames mark English, Italian, and Dutch as training data and the much smaller Farsi file as development data.

| Source file | Source split | Rows | `no` | `yes_explicit` | `yes_implicit` |
|---|---|---:|---:|---:|---:|
| `StereoQueerEval_EN_training.tsv` | training | 2,989 | 1,407 | 810 | 772 |
| `StereoQueerEval_IT_training.tsv` | training | 2,400 | 1,160 | 659 | 581 |
| `StereoQueerEval_NL_training.tsv` | training | 2,238 | 1,127 | 624 | 487 |
| `StereoQueerEval_FA_development.tsv` | development | 100 | 53 | 30 | 17 |

**Label mapping.** `hate_speech` = `no` → `0` (`NOT_HATE`); `yes_explicit` and `yes_implicit` → `1` (`HATE`). `stereotype` is a separate annotation and is not used as the label. The original annotations remain unchanged.

**Key observations**

- There are 7,727 comments: English 2,989 (38.7%), Italian 2,400 (31.1%), Dutch 2,238 (29.0%), and Farsi 100 (1.3%). The language distribution is strongly uneven.
- The binary labels are close to balanced: 3,747 `NOT_HATE` (48.5%) and 3,980 `HATE` (51.5%).
- There are no missing cells and no exact duplicate rows. One Italian comment text appears twice under distinct source IDs, and both records are kept. There are 7,726 unique cleaned comments, with no cross-language repeats and no repeated-text label conflicts.
- Lengths are long-tailed: 78 rows exceed the 99th-percentile threshold of 950.2 characters.
- Review indicators flag 322 rows with repeated punctuation, 127 with repeated characters, and 634 with at least two emojis. These are review signals only; the project does not detect sarcasm.
- Comments may rely on video context, irony, emojis, slang, or indirect phrasing, which text-only classification cannot fully capture.

**Objective and metric.** The task is binary classification with one shared multilingual model. Macro-F1 is the primary metric and is used for all model selection. Accuracy and HATE-class precision/recall are supporting metrics. The test set is never used for tuning.

## Local pipeline

### Cleaning

Cleaning is conservative. It collapses whitespace and trims edges into `clean_text`, while `text` keeps each source comment exactly as read. It removes only exact duplicate full rows and drops missing or whitespace-only comments; the current data has none of either. No language-specific Unicode, punctuation, casing, or emoji normalization is applied.

### Multilingual preprocessing

`scripts.preprocess_text` adds a separate `model_text` column next to the untouched `text` and `clean_text`. Every transformation is configured in `configs/preprocessing.yaml`, and all optional transformations are **disabled by default**, so `model_text` currently equals `clean_text`.

- Emoji sequences are preserved by default; optional `demojize` produces descriptive text.
- These steps are all opt-in: `ftfy` repair, Unicode normalization, URL and mention normalization, spelling substitutions, abbreviation expansion, repeated-character and repeated-punctuation reduction, and Farsi character normalization.
- Spelling corrections are explicit per-language maps, empty until verified; there is no automatic spell checker.
- Farsi `ي` → `ی` and `ك` → `ک` are optional. ZWNJ is preserved, and no translation or Finglish conversion is done.
- Abbreviation dictionaries are small and documented:
  - English: `u`, `btw`, `idk`, `imo`, `omg`, `lol`
  - Italian: `cmq`, `xke`, `xké`, `nn`, `tvb`
  - Dutch: `mss`, `wss`, `idd`
  - Farsi: empty pending review
  - The ambiguous `ur` is not expanded.
- [`reports/preprocessing_comparison.md`](./reports/preprocessing_comparison.md) compares the options on synthetic examples, with no dataset comments copied.

The [Shekar](https://github.com/amirivojdan/shekar) `Normalizer` is not used. It can change spacing, punctuation, diacritics, and word forms, which has not been verified against this dataset's Farsi slang and ZWNJ usage.

### Exploratory data analysis

`scripts.run_eda` (or `notebooks/02_exploratory_data_analysis.ipynb`) regenerates [`reports/dataset_summary.md`](./reports/dataset_summary.md) and the language, label, and length plots in `reports/figures/`. Vocabulary tables are computed per language and per language/label. Candidate comments for manual review are saved to the Git-ignored `reports/error_analysis/`.

### Splitting

`scripts.split_dataset` creates a reproducible 70/15/15 train/validation/test split, configured in `configs/split_config.yaml`.

- **Leakage prevention:** rows are grouped by source title/description and by identical cleaned text before folds are assigned, so related comments never cross splits.
- **Balance:** candidate folds are chosen to best match the language and label proportions.

| Split | Rows | EN | IT | NL | FA |
|---|---:|---:|---:|---:|---:|
| train | 5,405 (69.95%) | 2,124 | 1,657 | 1,553 | 71 |
| validation | 1,175 (15.21%) | 442 | 375 | 343 | 15 |
| test | 1,147 (14.84%) | 423 | 368 | 342 | 14 |

Details are in [`reports/split_report.md`](./reports/split_report.md).

### Export for GPU training

`scripts.export_for_colab` writes `data/processed/multilingual_colab.csv` with `text`, `clean_text`, `model_text`, `label`, `language`, `source_dataset`, and `split`. It does not tokenize or train. This file is the input to the Kaggle benchmark: use `model_text` as input and `label` as target, and keep the provided split assignments.

## Traditional CPU baselines

`scripts.train_baselines` trains Logistic Regression, Linear SVM, and Complement Naive Bayes on word unigram/bigram and character 3-5-gram TF-IDF features (`configs/model_config.yaml`). Training uses only `train`; comparison uses `validation`. No class weighting is used, because the labels are nearly balanced.

Validation results (precision and recall refer to the `HATE` class):

| Model | TF-IDF features | Macro-F1 | Accuracy | HATE precision | HATE recall |
|---|---|---:|---:|---:|---:|
| Logistic Regression | Character 3-5-grams | 0.7255 | 0.7294 | 0.7367 | 0.7806 |
| Linear SVM | Character 3-5-grams | 0.7074 | 0.7098 | 0.7309 | 0.7367 |
| Complement Naive Bayes | Character 3-5-grams | 0.6984 | 0.6996 | 0.7340 | 0.7006 |
| Logistic Regression | Word unigrams/bigrams | 0.6927 | 0.6953 | 0.7167 | 0.7257 |
| Complement Naive Bayes | Word unigrams/bigrams | 0.6880 | 0.6885 | 0.7329 | 0.6708 |
| Linear SVM | Word unigrams/bigrams | 0.6817 | 0.6834 | 0.7138 | 0.6959 |

`scripts.evaluate_models` picks the highest validation macro-F1 (character TF-IDF Logistic Regression) and evaluates it once on the test set:

- **Overall:** test macro-F1 0.7005, accuracy 0.7010, HATE precision 0.6635, HATE recall 0.7681.
- **By language:** test macro-F1 0.7127 EN, 0.7030 IT, 0.6929 NL, 0.3778 FA (Farsi from 14 comments).

Outputs:

- **Tracked report:** [`reports/results/model_evaluation.md`](./reports/results/model_evaluation.md).
- **Git-ignored:** the metric CSVs, test predictions, and false-positive/false-negative exports, because they contain comment text. `notebooks/04_error_analysis.ipynb` supports manual review of them.

## Transformer benchmark on Kaggle

### Models

| # | Model | Why it was chosen | LR | Batch | Precision |
|---|---|---|---:|---:|---|
| 01 | `FacebookAI/xlm-roberta-base` | Planned project model; covers all four languages | 2e-5 | 16 | fp16 mixed precision |
| 02 | `cardiffnlp/twitter-xlm-roberta-base` | XLM-R further pre-trained on multilingual tweets; closest domain to YouTube comments | 2e-5 | 16 | fp16 mixed precision |
| 03 | `microsoft/mdeberta-v3-base` | Multilingual DeBERTa-v3; usually stronger than XLM-R at the same size | 3e-5 | 16 | fp32 |
| 04 | `FacebookAI/xlm-roberta-large` | Largest encoder that fits a 16 GB GPU | 1e-5 | 8 × 2 accumulation | fp16 mixed precision |

"fp16 mixed precision" means fp32 weights with fp16 autocast. mdeberta runs fully in fp32 because DeBERTa-v3 is unstable under fp16.

### Protocol

The protocol is the same as for the baselines. Training uses `train`; the best of 4 epochs is selected by validation macro-F1; that checkpoint is evaluated **once** on `test`. Other settings:

- input: `model_text`, truncated to 256 tokens
- seed: 42
- optimizer: AdamW with linear warmup (10%) and gradient clipping at 1.0
- environment: transformers 5.20.2 and torch 2.11.0 (CUDA 13.0) on a Tesla T4

### How it is organised

- **Shared script:** [`kaggle/hf_benchmark/hf_benchmark.py`](./kaggle/hf_benchmark/hf_benchmark.py) holds all the training code.
- **Notebooks:** each one in [`kaggle/hf_benchmark/notebooks/`](./kaggle/hf_benchmark/notebooks/) sets `SELECTED_MODEL` and runs the script. On Kaggle the script cell holds the same code compressed onto one line (see [Problems faced](#problems-faced-and-how-they-were-resolved)).
- **Input:** `multilingual_colab.csv`, uploaded as a **private** Kaggle dataset, because it contains raw comments.
- **Outputs per run:** `summary.csv`, `per_language.csv`, `history_<model>.csv`, `predictions_<model>.csv`, and `run_info.json`. Model weights are not saved.
- **Downloads:** each run's outputs are downloaded as `rcs-subtaskB-<NN>-<model>_results.zip` and unpacked into `reports/results/hf_benchmark/<model>/`. That folder is Git-ignored because the predictions contain comment text.

### Run time per notebook (Kaggle, 1 × Tesla T4)

Training time covers fine-tuning plus validation and test prediction, as recorded by the script. Total is the notebook's full execution time from the Kaggle log, including container start and model download. Time spent waiting in Kaggle's GPU queue is excluded.

| # | Kaggle notebook | Kaggle version id | Training time | Total run time | Best epoch | Val macro-F1 | Test macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|
| 01 | `rcs-subtaskB-01-xlm-roberta-base` | 379890433 | 5.6 min | ~6.3 min | 2 | 0.7307 | 0.7218 |
| 02 | `rcs-subtaskB-02-twitter-xlm-roberta-base` | 379978146 | 5.5 min | ~6.7 min | 3 | 0.7403 | 0.7462 |
| 03 | `rcs-subtaskB-03-mdeberta-v3-base` | 379968227 | 16.6 min | ~17.4 min | 2 | 0.7420 | 0.7138 |
| 04 | `rcs-subtaskB-04-xlm-roberta-large` | 379976011 | 14.0 min | ~14.9 min | 4 | 0.7189 | 0.7498 |

The four successful runs took about 45 minutes of GPU time in total; the failed mdeberta run and queue waits come on top of that. `xlm-roberta-large` was still improving at epoch 4 and may gain from more epochs.

### Evaluation metrics

The metrics are the same as for the baselines. Precision and recall refer to the `HATE` class. All numbers come from each run's `summary.csv`, `per_language.csv` and `history_<model>.csv`.

**Validation results** at the selected (best) epoch:

| Model | Best epoch | Macro-F1 | Accuracy | HATE precision | HATE recall |
|---|---:|---:|---:|---:|---:|
| `xlm-roberta-base` | 2 | 0.7307 | 0.7319 | 0.7618 | 0.7367 |
| `twitter-xlm-roberta-base` | 3 | 0.7403 | 0.7421 | 0.7638 | 0.7602 |
| `mdeberta-v3-base` | 2 | **0.7420** | 0.7489 | 0.7353 | 0.8401 |
| `xlm-roberta-large` | 4 | 0.7189 | 0.7191 | 0.7692 | 0.6897 |

**Validation macro-F1 per epoch.** The selected epoch is in bold.

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 |
|---|---:|---:|---:|---:|
| `xlm-roberta-base` | 0.6908 | **0.7307** | 0.7123 | 0.7208 |
| `twitter-xlm-roberta-base` | 0.6936 | 0.7292 | **0.7403** | 0.7334 |
| `mdeberta-v3-base` | 0.6489 | **0.7420** | 0.7378 | 0.7386 |
| `xlm-roberta-large` | 0.6408 | 0.7092 | 0.7163 | **0.7189** |

**Held-out test results**, evaluated once with the selected checkpoint:

| Model | Language | Rows | Macro-F1 | Accuracy | HATE precision | HATE recall |
|---|---|---:|---:|---:|---:|---:|
| `xlm-roberta-base` | overall | 1,147 | 0.7218 | 0.7219 | 0.7026 | 0.7319 |
| | EN | 423 | 0.7376 | 0.7376 | 0.7032 | 0.7700 |
| | IT | 368 | 0.7220 | 0.7228 | 0.7044 | 0.7730 |
| | NL | 342 | 0.7130 | 0.7164 | 0.7222 | 0.6460 |
| | FA | 14 | 0.3538 | 0.3571 | 0.3333 | 0.5000 |
| `twitter-xlm-roberta-base` | overall | 1,147 | 0.7462 | 0.7463 | 0.7293 | 0.7518 |
| | EN | 423 | 0.7491 | 0.7494 | 0.7260 | 0.7550 |
| | IT | 368 | 0.7689 | 0.7690 | 0.7632 | 0.7838 |
| | NL | 342 | 0.7270 | 0.7281 | 0.7125 | 0.7081 |
| | FA | 14 | 0.4759 | 0.5000 | 0.4545 | 0.8333 |
| `mdeberta-v3-base` | overall | 1,147 | 0.7138 | 0.7149 | 0.6692 | 0.8062 |
| | EN | 423 | 0.7060 | 0.7069 | 0.6545 | 0.8050 |
| | IT | 368 | 0.7291 | 0.7310 | 0.7009 | 0.8108 |
| | NL | 342 | 0.7161 | 0.7164 | 0.6667 | 0.7950 |
| | FA | 14 | 0.4269 | 0.5000 | 0.4615 | 1.0000 |
| `xlm-roberta-large` | overall | 1,147 | **0.7498** | 0.7507 | 0.7519 | 0.7192 |
| | EN | 423 | 0.7431 | 0.7447 | 0.7421 | 0.7050 |
| | IT | 368 | 0.7527 | 0.7527 | 0.7582 | 0.7459 |
| | NL | 342 | 0.7607 | 0.7632 | 0.7740 | 0.7019 |
| | FA | 14 | 0.5625 | 0.5714 | 0.5000 | 0.8333 |

**Test confusion matrices** (all 1,147 test comments; 595 `NOT_HATE`, 552 `HATE`):

| Model | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| TF-IDF Logistic Regression (baseline) | 380 | 215 | 128 | 424 |
| `xlm-roberta-base` | 424 | 171 | 148 | 404 |
| `twitter-xlm-roberta-base` | 441 | 154 | 137 | 415 |
| `mdeberta-v3-base` | 375 | 220 | 107 | 445 |
| `xlm-roberta-large` | 464 | 131 | 155 | 397 |

What the metrics show:

- **mdeberta-v3-base over-predicts `HATE`.** It has the highest recall (0.81) and the most false positives (220), which costs it precision. This explains why it led on validation but fell back on test.
- **xlm-roberta-large is the most conservative model.** It makes the fewest false positives (131) and has the highest precision (0.75), but misses more hate (155 false negatives).
- **twitter-xlm-roberta-base is the most balanced.** Its precision and recall are close (0.73 / 0.75). It makes 291 errors in 1,147, nearly as few as xlm-roberta-large (286), from a model a third of the size.
- **Every transformer cuts false positives compared with the baseline (215), except mdeberta.**

## Problems faced and how they were resolved

| # | Stage | Problem | Impact | Resolution |
|---|---|---|---|---|
| 1 | Kaggle setup | No Kaggle API token was available on the machine | The Kaggle CLI could not be used to upload data, push notebooks or download outputs | Everything was done through the Kaggle website: dataset upload, notebook forks, "Save & Run All", and output download |
| 2 | Kaggle setup | GPU accelerator was greyed out | Notebooks could not use a GPU | The Kaggle account was phone-verified, which unlocks GPUs and internet access |
| 3 | Kaggle notebook editor | Pasting the multi-line script into the browser editor broke its indentation | Pasted code failed to run | The script cell holds the same script, zlib-compressed and base64-encoded on one line, run with `exec`. The readable script is in `kaggle/hf_benchmark/hf_benchmark.py`, and a check confirmed that the encoded cell decodes to exactly that file |
| 4 | Kaggle scheduling | Kaggle allows at most 2 batch GPU sessions at once, and queued runs count toward the limit ("GPU Session cap reached") | Runs 03 and 04 could not be submitted until a slot was free | Runs were submitted in pairs, and the next one was started when a slot freed |
| 5 | Kaggle scheduling | Runs 02 and 03 sat in "Queued" for over 1.5 hours even with a slot free | The benchmark stalled | The queued sessions were cancelled and resubmitted; each started immediately. Notebook 02 therefore has cancelled versions before the successful one |
| 6 | Training: mdeberta-v3-base | The first completed run had `loss=nan` from epoch 1, and validation macro-F1 was 0.3137 (single-class predictions) | Run 03 produced no usable model | Cause: recent `transformers` versions load weights in the checkpoint's stored dtype, so the trainable weights were fp16 and AdamW diverged. Fix: `model.float()` before training, a logged parameter dtype, and an early stop on non-finite loss (first 20 steps and every epoch). The rerun trained normally (val 0.7420). Runs 02–04 used the fixed script; run 01 ran before the fix with finite losses throughout |
| 7 | Downloading outputs | Kaggle output zips arrived minutes after the click, under changing names (`results.zip`, `results 02.zip`, `NN_results.zip`), and one click produced a duplicate | It was unclear which zip belonged to which model | All four outputs were downloaded again and renamed `rcs-subtaskB-<NN>-<model>_results.zip`. Each zip was checked by listing its contents and recomputing test macro-F1 from its 1,147 predictions; all four match their summaries exactly. Older ambiguous zips were moved aside |
| 8 | Reproducibility | `reports/dataset_summary.md` had its heading edited by hand, but `src/visualization/eda.py` still generated the old heading | Re-running EDA silently undid the edit | The generator now writes the edited heading, and re-running EDA reproduces the tracked report exactly |
| 9 | Verification | The original training TSVs are not in `StereoQueerEval_training/`; the local copy is a password-protected zip | Inspection, cleaning and splitting could not be re-run from raw files during verification | Those stages were checked through their saved outputs and the tracked reports; see [Verification](#verification) |

## Verification

The full project was re-checked on 2026-12-09:

| Check | Result |
|---|---|
| Unit tests (`pytest`, 49 tests) | All pass |
| Re-ran `preprocess_text`, `run_eda`, `export_for_colab`, `train_baselines`, `evaluate_models` from the saved data | Every generated file (data CSVs, figures, fitted models, metric CSVs, tracked reports) was byte-identical to the previous run, after the heading fix in problem 8 |
| README figures vs data files | Row, language, label and split counts, baseline validation/test metrics, and per-language scores all match the generated files |
| Colab/Kaggle export | 7,727 rows; split assignments identical to `multilingual_split.csv`; `model_text` equals `clean_text` (no optional preprocessing) |
| Kaggle script | Compiles; the four notebooks embed the same script; the one-line Kaggle cell decodes to it exactly; test evaluation happens once, after reloading the best-validation checkpoint |
| Kaggle outputs | All four runs have 1,147 test predictions, finite training losses and no recorded failures. Recomputed test macro-F1 matches each `summary.csv` |
| Not re-run | `inspect_datasets`, `clean_datasets`, `split_dataset`, because the raw TSVs were unavailable (problem 9). Their outputs are consistent with the reports. The Kaggle training itself was not repeated |

## Project layout

```text
StereoQueerEval_training/   Original TSV files (local only, Git-ignored)
configs/
  {datasets,preprocessing,split_config,model_config}.yaml
  abbreviation_dictionaries/{english,italian,dutch,farsi}.json
data/                       Generated locally; Git-ignored
  interim/multilingual_combined.csv
  processed/multilingual_{cleaned,preprocessed,split,colab}.csv
src/
  data/{load_data,validate_data,combine_datasets,splitting,prepare_training_data}.py
  preprocessing/{label_mapping,cleaning,emoji_processing,spelling_normalisation,abbreviation_expansion,text_preprocessing}.py
  visualization/eda.py
  models/traditional_models.py
  evaluation/{metrics,error_analysis}.py
scripts/{inspect_datasets,clean_datasets,preprocess_text,run_eda,split_dataset,train_baselines,evaluate_models,export_for_colab}.py
notebooks/{01_dataset_inspection,02_exploratory_data_analysis,03_traditional_ml_experiments,04_error_analysis}.ipynb
kaggle/hf_benchmark/
  hf_benchmark.py           Shared Kaggle GPU fine-tuning script
  notebooks/{01_xlm-roberta-base,02_twitter-xlm-roberta-base,03_mdeberta-v3-base,04_xlm-roberta-large}.ipynb
models/traditional/         Fitted baseline pipelines (Git-ignored)
reports/
  dataset_summary.md, preprocessing_comparison.md, split_report.md   Tracked
  results/model_evaluation.md                                        Tracked
  results/hf_benchmark/<model>/                                      Kaggle outputs (Git-ignored)
  figures/, error_analysis/, results/*.csv                           Generated (Git-ignored)
tests/test_*.py             14 test modules
```

## Limitations, safety and scope

- Farsi has 100 comments in total and 14 in the test set, so no Farsi-specific conclusion is reliable.
- Transformer results come from a single seed and a single split.
- Sarcasm is an analysis focus, not a model capability.
- The original dataset files are never overwritten and are excluded from Git, as are all files containing comment text (predictions, error exports, Kaggle outputs). The Kaggle dataset is private.
- Source labels are mapped through the explicit configuration; the original annotations stay in the raw files.
- Language-specific spelling, script, punctuation and emojis are preserved.
- Transformers are not trained or downloaded locally; GPU work runs on Kaggle (or Colab).
