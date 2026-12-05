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

Cleaning is conservative: it collapses whitespace and trims edges into `clean_text`, while `text` retains each source comment exactly as read. It removes only exact duplicate full source rows and drops missing or whitespace-only comments. The current datasets contain no missing/empty comments or exact duplicate rows; the two Italian rows with the same comment text have distinct source IDs and are both retained. No language-specific Unicode, punctuation, casing, or emoji normalization is performed. Run it with `python -m scripts.clean_datasets`; it writes `data/processed/multilingual_cleaned.csv` and `reports/cleaning_report.md`.

## Multilingual preprocessing

Run `python -m scripts.preprocess_text` to create `data/processed/multilingual_preprocessed.csv` with untouched `text`, `clean_text`, and a separate `model_text`. Every transformation is independently configurable in `configs/preprocessing.yaml`; all optional transformations are disabled by default, so the current `model_text` matches `clean_text`.

- Emoji sequences are detected with `emoji` and preserved by default. Optional `demojize` produces descriptive text without replacing the original column.
- `ftfy` repair, Unicode normalization, URL/mention normalization, spelling substitutions, abbreviation expansion, repeated-character reduction, repeated-punctuation reduction, and Farsi Arabic/Persian character normalization are opt-in.
- Spelling corrections are explicit per-language maps and are empty until verified; there is no automatic spell checker.
- Farsi `ي` → `ی` and `ك` → `ک` mappings are optional. ZWNJ is preserved, and no translation or Finglish conversion is performed.
- Abbreviation dictionaries are intentionally small and documented: English `u`, `btw`, `idk`, `imo`, `omg`, `lol`; Italian `cmq`, `xke`, `xké`, `nn`, `tvb`; Dutch `mss`, `wss`, `idd`; Farsi is empty pending review. Ambiguous `ur` is not expanded. Expansion is disabled by default.
- `reports/preprocessing_comparison.md` compares preservation, emoji-to-text conversion, and optional normalization on synthetic examples in all four languages; it contains no copied dataset comments.

Shekar's [upstream documentation](https://github.com/amirivojdan/shekar) describes an opinionated `Normalizer` pipeline that can change spacing, punctuation, diacritics, and word forms. It is not included in local requirements or enabled: those transformations have not been verified against this dataset's Farsi slang and ZWNJ usage. The optional, narrowly scoped Arabic/Persian character mapping is implemented separately.

## Exploratory data analysis

Run `python -m scripts.run_eda` or use `notebooks/02_exploratory_data_analysis.ipynb`. The script writes aggregate statistics to `reports/dataset_summary.md` and separate language/label/length plots under `reports/figures/`. Vocabulary tables are computed separately by language and by language/label; no multilingual vocabulary chart is used.

On the current 7,727 rows, the EDA found 7,726 unique cleaned comments, one repeated comment row (same-language Italian records), and no cross-language repeated comments or conflicting duplicate labels. The 99th-percentile length threshold is 950.2 characters, with 78 rows above it. Candidate-review indicators flagged 322 rows with repeated punctuation, 127 with repeated characters, and 634 with at least two emojis. These are review signals only; the project does not automatically identify sarcasm. Candidate comments are saved locally under the Git-ignored `reports/error_analysis/`.

## Dataset splitting

Run `python -m scripts.split_dataset` to create a reproducible 70/15/15 train, validation, and test assignment. `configs/split_config.yaml` controls the seed and fold counts. Rows are grouped by source title/description and identical cleaned comment text before stratified folds are assigned, preventing source and exact-text leakage. Candidate folds are selected to best match the language/label proportions in each target split. The output `data/processed/multilingual_split.csv` is ignored by Git; the computed per-language and per-label counts are in `reports/split_report.md`.

The current 7,727-row split contains 5,405 training rows (69.95%), 1,175 validation rows (15.21%), and 1,147 test rows (14.84%). The test set contains 423 English, 368 Italian, 342 Dutch, and 14 Farsi rows. The Farsi test sample is too small to support a reliable Farsi-only performance estimate; report this limitation with any later evaluation.

## Traditional CPU baselines

Run `python -m scripts.train_baselines` to train Logistic Regression, Linear SVM, and Complement Naive Bayes with both word unigram/bigram and character 3-5-gram TF-IDF features. Settings are in `configs/model_config.yaml`. Training uses only the training subset; model comparison is on the validation subset, and the test subset is not used for fitting or selection. Since the binary labels are close to balanced overall, no class weighting is enabled by default. Metrics include accuracy, HATE-positive precision/recall, macro-F1, confusion matrices, per-class scores, and per-language scores. Validation tables are written to `reports/results/baseline_validation.csv`; fitted pipelines are saved under `models/traditional/`. Both locations are Git-ignored.

On the current validation split, character TF-IDF Logistic Regression is the leading candidate among these six configurations (accuracy 0.7294, HATE precision 0.7367, HATE recall 0.7806, macro-F1 0.7255). It is only a validation result and is not a final test-set estimate. Farsi validation metrics are based on 15 comments and should be treated as highly uncertain.

## Final evaluation and error analysis

Run `python -m scripts.evaluate_models` after training baselines. The script selects the highest overall validation macro-F1, loads that already-fitted model, and evaluates it once on the held-out test data. It writes overall and per-language accuracy, HATE precision/recall, macro-F1, confusion matrices, and per-class scores to `reports/results/test_metrics.csv`; a summary is written to `reports/results/model_evaluation.md`. Test predictions and separate false-positive, false-negative, correct-hate, and correct-non-hate CSVs are exported to `reports/error_analysis/`. The exports preserve original and processed text and include prediction confidence when the model exposes probabilities. These result and comment-containing files are local-only and Git-ignored.

The validation-selected character TF-IDF Logistic Regression scored 0.7010 accuracy and 0.7005 macro-F1 overall on the held-out test set (HATE precision 0.6635, recall 0.7681). Per-language test macro-F1 was 0.7127 English, 0.7030 Italian, 0.6929 Dutch, and 0.3778 Farsi. The Farsi result uses only 14 comments (8 NOT_HATE and 6 HATE) and is highly uncertain; it should not be read as reliable Farsi performance. These are measured results for this split, not a claim of generalization to other datasets. `notebooks/04_error_analysis.ipynb` supports local manual review of exported errors. Sarcasm remains an analysis focus, not a completed model capability.

## Google Colab data export

The local export contains only the prepared rows and split labels; it does not tokenize text or train/download a Transformer. Generate it after cleaning and preprocessing, and after creating the stable split:

```powershell
python -m scripts.preprocess_text
python -m scripts.split_dataset
python -m scripts.export_for_colab
```

Upload `data/processed/multilingual_colab.csv` to your Google Drive or directly to a Colab session. The CSV has `text`, `clean_text`, `model_text`, `label`, `language`, `source_dataset`, and `split` columns. In Colab, use `model_text` as input, `label` as the binary target, and preserve the provided `train`/`validation`/`test` assignments. Do not re-split the data or use test labels for tuning. The future GPU stage may tokenize and fine-tune `FacebookAI/xlm-roberta-base` in Colab; PyTorch and Transformers remain absent from the local requirements, and no Transformer weights are downloaded locally.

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

Stages 1 through 9 are complete: project setup, data loading/validation/combination, conservative cleaning, configurable multilingual preprocessing, EDA, reproducible group-aware splitting, CPU TF-IDF baselines, held-out evaluation/error analysis, and Colab data export are implemented and tested. Transformer fine-tuning remains intentionally reserved for a future Colab GPU session.

## Project layout

```text
data/
  raw/{english,italian,dutch,farsi}/
  interim/
    multilingual_combined.csv  Generated locally; ignored by Git
  processed/multilingual_cleaned.csv  Generated locally; ignored by Git
  processed/multilingual_preprocessed.csv  Generated locally; ignored by Git
  processed/multilingual_split.csv  Generated locally; ignored by Git
  processed/multilingual_colab.csv  Generated locally; ignored by Git
  README.md
notebooks/{01_dataset_inspection,02_exploratory_data_analysis,03_traditional_ml_experiments,04_error_analysis}.ipynb
src/
  data/{load_data,validate_data,combine_datasets,splitting,prepare_training_data}.py
  preprocessing/{label_mapping,cleaning,emoji_processing,spelling_normalisation,abbreviation_expansion,text_preprocessing}.py
  visualization/
  models/
    traditional/  Local fitted pipelines; ignored by Git
  evaluation/{metrics,error_analysis}.py
  utils/
scripts/{inspect_datasets,clean_datasets,preprocess_text,run_eda,split_dataset,train_baselines,evaluate_models,export_for_colab}.py
configs/{datasets,preprocessing,split_config,model_config}.yaml
configs/abbreviation_dictionaries/{english,italian,dutch,farsi}.json
reports/{figures,results,error_analysis}/  Generated results and review files are Git-ignored
reports/{initial_dataset_inspection,cleaning_report,preprocessing_comparison,dataset_summary,split_report}.md
reports/figures/{language_distribution,labels_by_language,lengths_by_language,lengths_by_label}.png  Local generated outputs
tests/{test_data_loading,test_data_validation,test_label_mapping,test_combine_datasets,test_cleaning,test_preprocessing,test_emoji_processing,test_abbreviation_expansion,test_spelling_normalisation,test_splitting,test_baselines,test_evaluation,test_export_for_colab}.py
StereoQueerEval_training/  Original supplied TSV files (local only)
```

## Safety and scope

- Original dataset files are never overwritten and are ignored by Git.
- Source `hate_speech` labels are mapped using the explicit configuration; the original annotations are preserved in raw files.
- Preserve language-specific spelling, script, punctuation, and emojis in future preprocessing.
- Do not train or download XLM-RoBERTa locally; transformer work belongs in Colab.
