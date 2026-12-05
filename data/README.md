# Data directory

The supplied original TSV files currently remain unchanged in the repository-root `StereoQueerEval_training/` directory. They are excluded from Git by `.gitignore`.

No datasets have been copied, cleaned, transformed, or relabeled into `raw/`, `interim/`, or `processed/`. Those directories are reserved for later pipeline stages. The annotation mapping from source `hate_speech` values to the binary task labels must be approved before generating processed data.
