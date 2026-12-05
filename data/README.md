# Data directory

The supplied original TSV files remain unchanged in the repository-root `StereoQueerEval_training/` directory. They are excluded from Git by `.gitignore`.

`scripts.inspect_datasets` reads the original files and writes a unified binary-label dataset to `interim/multilingual_combined.csv`. The mapping is configured in `configs/datasets.yaml`: `no` → `0`, `yes_explicit` → `1`, and `yes_implicit` → `1`. No cleaning or text normalization is performed during this combination stage. Later cleaning and preprocessing outputs belong in `processed/`.

`scripts.clean_datasets` creates `processed/multilingual_cleaned.csv`. Its `text` column preserves the source comment, `clean_text` contains whitespace-only cleanup, and `source_id` retains the source record ID. It removes exact duplicate source rows and drops missing or whitespace-only comments; repeated comments with different source IDs are retained and reported.

`scripts.preprocess_text` adds conservative, configurable `model_text` to `processed/multilingual_preprocessed.csv`. `scripts.split_dataset` assigns source- and duplicate-aware train/validation/test splits in `processed/multilingual_split.csv`. After both are generated, `scripts.export_for_colab` joins them into `processed/multilingual_colab.csv` with original, cleaned, and model text plus the binary label, language, source dataset, and split. These generated datasets are ignored by Git; raw inputs remain unchanged.
