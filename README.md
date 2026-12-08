# Multilingual Hate Speech Detection

A reproducible project for studying and preparing English, Italian, Dutch, and Farsi comments for hate-speech classification. The workflow begins with the supplied dataset's composition and annotations; local cleaning, EDA, and CPU baselines follow from those observations. Transformer fine-tuning with `FacebookAI/xlm-roberta-base` is reserved for Google Colab. No transformer model is downloaded or trained locally.

Full dataset exploration tables and distributions: [EDA report](./reports/dataset_summary.md).

## Start with the data

Before modeling, the four source TSVs were inspected for their schemas, language and source coverage, annotation categories, missing values, exact duplicates, repeated comments, and label distribution. The original files remain unchanged in `StereoQueerEval_training/` and are excluded from Git.

All four files share these columns:

`StereoQueerEval_id`, `yt_title`, `yt_description`, `yt_comment`, `stereotype`, `hate_speech`, `target`.

The comments are associated with YouTube video titles and descriptions. The source filenames identify English, Italian, and Dutch as training data, while the much smaller Farsi file is marked development data.

| Source file | Source split | Rows | `no` | `yes_explicit` | `yes_implicit` |
|---|---|---:|---:|---:|---:|
| `StereoQueerEval_EN_training.tsv` | training | 2,989 | 1,407 | 810 | 772 |
| `StereoQueerEval_IT_training.tsv` | training | 2,400 | 1,160 | 659 | 581 |
| `StereoQueerEval_NL_training.tsv` | training | 2,238 | 1,127 | 624 | 487 |
| `StereoQueerEval_FA_development.tsv` | development | 100 | 53 | 30 | 17 |

These are observed counts from the files, not estimates based on the project description. The source `hate_speech` labels are `no`, `yes_explicit`, and `yes_implicit`; `stereotype` is a separate annotation and is not substituted for the hate-speech label. The configured binary mapping is `no` → `0` (`NOT_HATE`) and both affirmative hate categories → `1` (`HATE`). The original annotations remain unchanged.

## What the initial analysis found

- The four sources contain 7,727 comments: English 2,989 (38.7%), Italian 2,400 (31.1%), Dutch 2,238 (29.0%), and Farsi 100 (1.3%). This is a strongly uneven language distribution.
- After the explicit mapping, the combined data contains 3,747 `NOT_HATE` comments (48.5%) and 3,980 `HATE` comments (51.5%).
- Initial validation found no missing cells or exact duplicate source rows. There is one repeated Italian comment text; its two records have distinct source IDs, so both are retained. The EDA found 7,726 unique cleaned comments and no cross-language repeated comments or repeated-text label conflicts.
- Comment lengths are long-tailed: 78 rows exceed the 99th-percentile threshold of 950.2 characters. Review indicators flagged 322 rows with repeated punctuation, 127 with repeated characters, and 634 with at least two emojis. These counts describe patterns to inspect; they do not label comments as sarcastic.
- The Farsi source has only 100 comments and is marked development in the original filename. It contributes 14 rows to the project's generated test partition, which is not enough for reliable Farsi-only evaluation. Report that uncertainty rather than treating the result as conclusive.
- Comments may rely on video context, irony, emojis, slang, or indirect phrasing. Text-only classification and the current dataset do not establish sarcasm detection as a capability.

Run `python -m scripts.inspect_datasets` to print the source schemas and validation counts and create the combined interim dataset with schema `text`, `label`, `language`, `source_dataset`. Generated data files are ignored by Git.

## Project objective and scope

The classification target is binary: `0` = `NOT_HATE`, `1` = `HATE`. The long-term objective is one shared multilingual model across the four languages. The current local stage studies and prepares the data, builds CPU-only traditional baselines, and evaluates them with a held-out partition. XLM-RoBERTa tokenization and GPU fine-tuning are reserved for a later Colab stage.

**Primary evaluation metric:** macro-F1 is used to rank validation results and select models, giving equal weight to HATE and NOT_HATE. Accuracy and class-specific precision, recall, and F1 are reported as supporting metrics; the held-out test set is reserved for final evaluation and never for tuning.

## Cleaning policy

Cleaning is conservative: it collapses whitespace and trims edges into `clean_text`, while `text` retains each source comment exactly as read. It removes only exact duplicate full source rows and drops missing or whitespace-only comments. The current datasets contain no missing/empty comments or exact duplicate rows; the two Italian rows with the same comment text have distinct source IDs and are both retained. No language-specific Unicode, punctuation, casing, or emoji normalization is performed. Run `python -m scripts.clean_datasets`; it writes `data/processed/multilingual_cleaned.csv` and prints cleaning counts.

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

The researcher-facing [EDA report is here: `reports/dataset_summary.md`](./reports/dataset_summary.md). Run `python -m scripts.run_eda` or use `notebooks/02_exploratory_data_analysis.ipynb` to regenerate it. The script writes aggregate statistics and separate language/label/length plots under `reports/figures/`. Vocabulary tables are computed separately by language and by language/label; no multilingual vocabulary chart is used.

On the current 7,727 rows, the EDA found 7,726 unique cleaned comments, one repeated comment row (same-language Italian records), and no cross-language repeated comments or conflicting duplicate labels. The 99th-percentile length threshold is 950.2 characters, with 78 rows above it. Candidate-review indicators flagged 322 rows with repeated punctuation, 127 with repeated characters, and 634 with at least two emojis. These are review signals only; the project does not automatically identify sarcasm. Candidate comments are saved locally under the Git-ignored `reports/error_analysis/`.

## Dataset splitting

Run `python -m scripts.split_dataset` to create a reproducible 70/15/15 train, validation, and test assignment. `configs/split_config.yaml` controls the seed and fold counts. Rows are grouped by source title/description and identical cleaned comment text before stratified folds are assigned, preventing source and exact-text leakage. Candidate folds are selected to best match the language/label proportions in each target split. The output `data/processed/multilingual_split.csv` is ignored by Git; the computed per-language and per-label counts are in `reports/split_report.md`.

The current 7,727-row split contains 5,405 training rows (69.95%), 1,175 validation rows (15.21%), and 1,147 test rows (14.84%). The test set contains 423 English, 368 Italian, 342 Dutch, and 14 Farsi rows. The Farsi test sample is too small to support a reliable Farsi-only performance estimate; report this limitation with any later evaluation.

## Traditional CPU baselines

Run `python -m scripts.train_baselines` to train Logistic Regression, Linear SVM, and Complement Naive Bayes with both word unigram/bigram and character 3-5-gram TF-IDF features. Settings are in `configs/model_config.yaml`. Training uses only the training subset; model comparison is on the validation subset, and the test subset is not used for fitting or selection. Since the binary labels are close to balanced overall, no class weighting is enabled by default. Metrics include accuracy, HATE-positive precision/recall, macro-F1, confusion matrices, per-class scores, and per-language scores. Validation tables are written to `reports/results/baseline_validation.csv`; fitted pipelines are saved under `models/traditional/`. Both locations are Git-ignored. The executed notebook [03_traditional_ml_experiments.ipynb](./notebooks/03_traditional_ml_experiments.ipynb) preserves the validation outputs.

Validation results for all six configurations are ranked by macro-F1 below. Macro-F1 averages both classes and is the primary model-selection metric; accuracy and HATE-class precision/recall are supplementary. Precision and recall refer to the positive `HATE` class.

| Model | TF-IDF features | Macro-F1 | Accuracy | HATE precision | HATE recall |
|---|---|---:|---:|---:|---:|
| Logistic Regression | Character 3-5-grams | 0.7255 | 0.7294 | 0.7367 | 0.7806 |
| Linear SVM | Character 3-5-grams | 0.7074 | 0.7098 | 0.7309 | 0.7367 |
| Complement Naive Bayes | Character 3-5-grams | 0.6984 | 0.6996 | 0.7340 | 0.7006 |
| Logistic Regression | Word unigrams/bigrams | 0.6927 | 0.6953 | 0.7167 | 0.7257 |
| Complement Naive Bayes | Word unigrams/bigrams | 0.6880 | 0.6885 | 0.7329 | 0.6708 |
| Linear SVM | Word unigrams/bigrams | 0.6817 | 0.6834 | 0.7138 | 0.6959 |

On the current validation split, character TF-IDF Logistic Regression is the leading candidate among these six configurations (macro-F1 0.7255, accuracy 0.7294, HATE precision 0.7367, HATE recall 0.7806). It is only a validation result and is not a final test-set estimate. Farsi validation metrics are based on 15 comments and should be treated as highly uncertain.

## Final evaluation and error analysis

Run `python -m scripts.evaluate_models` after training baselines. The script selects the highest overall validation macro-F1, loads that already-fitted model, and evaluates it once on the held-out test data. It writes overall and per-language metrics, confusion matrices, and per-class scores to `reports/results/test_metrics.csv`, and creates the researcher-facing aggregate report [reports/results/model_evaluation.md](./reports/results/model_evaluation.md) with validation comparisons and held-out test results. That Markdown report is tracked; the detailed metric CSVs, test predictions, and separate false-positive, false-negative, correct-hate, and correct-non-hate CSVs are Git-ignored. The comment-containing exports preserve original and processed text and include prediction confidence when the model exposes probabilities.

The validation-selected character TF-IDF Logistic Regression scored 0.7005 macro-F1 and 0.7010 accuracy overall on the held-out test set (HATE precision 0.6635, recall 0.7681). Per-language test macro-F1 was 0.7127 English, 0.7030 Italian, 0.6929 Dutch, and 0.3778 Farsi. The Farsi result uses only 14 comments (8 NOT_HATE and 6 HATE) and is highly uncertain; it should not be read as reliable Farsi performance. These are measured results for this split, not a claim of generalization to other datasets. `notebooks/04_error_analysis.ipynb` supports local manual review of exported errors. Sarcasm remains an analysis focus, not a completed model capability.

## Google Colab data export

The local export contains only the prepared rows and split labels; it does not tokenize text or train/download a Transformer. Generate it after cleaning and preprocessing, and after creating the stable split:

```powershell
python -m scripts.preprocess_text
python -m scripts.split_dataset
python -m scripts.export_for_colab
```

Upload `data/processed/multilingual_colab.csv` to your Google Drive or directly to a Colab session. The CSV has `text`, `clean_text`, `model_text`, `label`, `language`, `source_dataset`, and `split` columns. In Colab, use `model_text` as input, `label` as the binary target, and preserve the provided `train`/`validation`/`test` assignments. Do not re-split the data or use test labels for tuning. The future GPU stage may tokenize and fine-tune `FacebookAI/xlm-roberta-base` in Colab; PyTorch and Transformers remain absent from the local requirements, and no Transformer weights are downloaded locally.

## Hugging Face transformer benchmark (Kaggle GPU)

Four multilingual encoders are fine-tuned on Kaggle, one notebook per model, using the same exported `multilingual_colab.csv` (uploaded as a private Kaggle dataset) and the same protocol as the CPU baselines: train on `train`, select the best of 4 epochs by validation macro-F1, then evaluate that checkpoint once on `test`. Input is `model_text`, truncated to 256 tokens; seed 42.

| # | Model | Why it was chosen | LR | Batch | Precision |
|---|---|---|---:|---:|---|
| 01 | `FacebookAI/xlm-roberta-base` | Planned project model; covers all four languages | 2e-5 | 16 | fp16 |
| 02 | `cardiffnlp/twitter-xlm-roberta-base` | XLM-R further pre-trained on multilingual tweets; closest domain to YouTube comments | 2e-5 | 16 | fp16 |
| 03 | `microsoft/mdeberta-v3-base` | Multilingual DeBERTa-v3; usually stronger than XLM-R at the same size | 3e-5 | 16 | fp32 |
| 04 | `FacebookAI/xlm-roberta-large` | Largest encoder that fits a 16 GB GPU | 1e-5 | 8 × 2 accumulation | fp16 |

The shared training script is [`kaggle/hf_benchmark/hf_benchmark.py`](./kaggle/hf_benchmark/hf_benchmark.py); each notebook in [`kaggle/hf_benchmark/notebooks/`](./kaggle/hf_benchmark/notebooks/) sets `SELECTED_MODEL` and runs it. Each run writes `summary.csv`, `per_language.csv`, `history_<model>.csv`, `predictions_<model>.csv`, and `run_info.json` to its own folder; downloaded copies live under `reports/results/hf_benchmark/<model>/` (Git-ignored, as predictions contain comment text). Model weights are not saved.

### Approximate run time per notebook (Kaggle, 1 × Tesla T4)

Training time is fine-tuning plus validation/test prediction, as recorded by the script; total is the notebook's full execution time from the Kaggle log (container start, model download, training). Time spent waiting in Kaggle's GPU queue is not included.

| # | Notebook | Training time | Total notebook run time | Best epoch | Val macro-F1 | Test macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| 01 | `rcs-subtaskB-01-xlm-roberta-base` | 5.6 min | ~6.3 min | 2 | 0.7307 | 0.7218 |
| 02 | `rcs-subtaskB-02-twitter-xlm-roberta-base` | 5.5 min | ~6.7 min | 3 | 0.7403 | 0.7462 |
| 03 | `rcs-subtaskB-03-mdeberta-v3-base` | 16.6 min | ~17.4 min | 2 | 0.7420 | 0.7138 |
| 04 | `rcs-subtaskB-04-xlm-roberta-large` | 14.0 min | ~14.9 min | 4 | 0.7189 | 0.7498 |

All four transformers beat the validation-selected character TF-IDF Logistic Regression baseline (0.7005 test macro-F1). By the project's selection rule (validation macro-F1), `mdeberta-v3-base` (0.7420) and `twitter-xlm-roberta-base` (0.7403) are effectively tied. On test, `xlm-roberta-large` (0.7498) and `twitter-xlm-roberta-base` (0.7462) score highest. Every number comes from one seed, and the gaps are a few points of F1, so treat the ranking as indicative only. `xlm-roberta-large` was still improving at epoch 4 and may gain from more epochs. Farsi results rest on 14 test comments and remain highly uncertain.

Downloaded result archives are named after their notebook (`rcs-subtaskB-<NN>-<model>_results.zip`) and unpack to `outputs/<model>/`.

The first mdeberta-v3-base run diverged to NaN loss in epoch 1. Recent `transformers` versions load the checkpoint in its stored dtype, which left fp16 master weights. The script now casts the model to fp32 before training (`model.float()`) and stops early on a non-finite loss. Runs 02–04 used the fixed script. Run 01 ran before the fix and trained normally (its losses were finite throughout).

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

Stages 1 through 9 are complete: project setup, data loading/validation/combination, conservative cleaning, configurable multilingual preprocessing, EDA, reproducible group-aware splitting, CPU TF-IDF baselines, held-out evaluation/error analysis, and Colab data export are implemented and tested. Transformer fine-tuning runs on Kaggle GPUs (see the Hugging Face transformer benchmark section); nothing is trained or downloaded locally.

## Project layout

```text
data/
  interim/
    multilingual_combined.csv  Generated locally; ignored by Git
  processed/multilingual_cleaned.csv  Generated locally; ignored by Git
  processed/multilingual_preprocessed.csv  Generated locally; ignored by Git
  processed/multilingual_split.csv  Generated locally; ignored by Git
  processed/multilingual_colab.csv  Generated locally; ignored by Git
notebooks/{01_dataset_inspection,02_exploratory_data_analysis,03_traditional_ml_experiments,04_error_analysis}.ipynb
src/
  data/{load_data,validate_data,combine_datasets,splitting,prepare_training_data}.py
  preprocessing/{label_mapping,cleaning,emoji_processing,spelling_normalisation,abbreviation_expansion,text_preprocessing}.py
  visualization/
  models/
    traditional/  Local fitted pipelines; ignored by Git
  evaluation/{metrics,error_analysis}.py
scripts/{inspect_datasets,clean_datasets,preprocess_text,run_eda,split_dataset,train_baselines,evaluate_models,export_for_colab}.py
kaggle/hf_benchmark/hf_benchmark.py  Shared Kaggle GPU fine-tuning script
kaggle/hf_benchmark/notebooks/{01_xlm-roberta-base,02_twitter-xlm-roberta-base,03_mdeberta-v3-base,04_xlm-roberta-large}.ipynb
configs/{datasets,preprocessing,split_config,model_config}.yaml
configs/abbreviation_dictionaries/{english,italian,dutch,farsi}.json
reports/{figures,results,error_analysis}/  Generated files; only aggregate model evaluation Markdown is tracked
reports/{preprocessing_comparison,dataset_summary,split_report}.md
reports/results/model_evaluation.md
reports/figures/{language_distribution,labels_by_language,lengths_by_language,lengths_by_label}.png  Local generated outputs
tests/{test_data_loading,test_data_validation,test_label_mapping,test_combine_datasets,test_cleaning,test_preprocessing,test_emoji_processing,test_abbreviation_expansion,test_spelling_normalisation,test_splitting,test_baselines,test_evaluation,test_export_for_colab}.py
StereoQueerEval_training/  Original supplied TSV files (local only)
```

## Safety and scope

- Original dataset files are never overwritten and are ignored by Git.
- Source `hate_speech` labels are mapped using the explicit configuration; the original annotations are preserved in raw files.
- Preserve language-specific spelling, script, punctuation, and emojis in future preprocessing.
- Do not train or download transformer models locally; transformer work runs on Kaggle (or Colab) GPUs.
