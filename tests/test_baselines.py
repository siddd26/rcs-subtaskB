import pandas as pd
import pytest

from src.data.prepare_training_data import attach_model_text
from src.evaluation.metrics import classification_metrics, metrics_by_language
from src.models.traditional_models import build_experiments


def test_build_experiments_creates_word_and_character_baselines():
    config = {
        "random_seed": 42,
        "vectorizers": {
            "word": {"analyzer": "word", "ngram_range": [1, 2], "min_df": 1},
            "character": {
                "analyzer": "char",
                "ngram_range": [2, 3],
                "min_df": 1,
            },
        },
        "models": {
            "logistic_regression": {"C": 1.0, "max_iter": 100},
            "linear_svm": {"C": 1.0},
            "complement_nb": {"alpha": 0.5},
        },
    }

    experiments = build_experiments(config)

    assert set(experiments) == {
        "logistic_regression_word",
        "linear_svm_word",
        "complement_nb_word",
        "logistic_regression_character",
        "linear_svm_character",
        "complement_nb_character",
    }
    assert (
        experiments["linear_svm_word"].named_steps["tfidf"]
        is not experiments["complement_nb_word"].named_steps["tfidf"]
    )


def test_metrics_report_three_class_macro_and_per_class_scores():
    metrics = classification_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 0])

    assert metrics["accuracy"] == 0.5
    assert metrics["macro_precision"] == pytest.approx(0.5)
    assert metrics["macro_recall"] == pytest.approx(0.5)
    assert metrics["macro_f1"] == pytest.approx(0.5)
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
    for label in (0, 1, 2):
        assert metrics[f"support_class_{label}"] == 2


def test_metrics_reject_labels_outside_three_classes():
    with pytest.raises(ValueError, match="must be in"):
        classification_metrics([0, 3], [0, 1])


def test_metrics_by_language_rejects_misaligned_predictions():
    frame = pd.DataFrame({"label": [0], "language": ["en"]})

    with pytest.raises(ValueError, match="equal lengths"):
        metrics_by_language(frame, [])


def test_metrics_by_language_supports_non_unique_dataframe_indices():
    frame = pd.DataFrame(
        {"label": [0, 1, 1], "language": ["en", "en", "fa"]},
        index=[4, 4, 9],
    )

    metrics = metrics_by_language(frame, [0, 0, 1])

    assert metrics["en"]["accuracy"] == 0.5
    assert metrics["fa"]["accuracy"] == 1.0


def test_attach_model_text_preserves_assignments_and_rejects_missing_matches():
    split = pd.DataFrame(
        {
            "source_dataset": ["en_train", "fa_dev"],
            "source_id": ["en-1", "fa-1"],
            "split": ["train", "test"],
            "label": [0, 1],
            "language": ["en", "fa"],
        }
    )
    processed = pd.DataFrame(
        {
            "source_dataset": ["en_train", "fa_dev"],
            "source_id": ["en-1", "fa-1"],
            "model_text": ["hello!", "درود"],
            "label": [0, 1],
            "language": ["en", "fa"],
        }
    )

    result = attach_model_text(split, processed, "model_text")

    assert result["split"].tolist() == ["train", "test"]
    assert result["model_text"].tolist() == ["hello!", "درود"]
    with pytest.raises(ValueError, match="exactly one preprocessed record"):
        attach_model_text(split, processed.iloc[:1], "model_text")
    changed_metadata = processed.copy()
    changed_metadata.loc[0, "label"] = 1
    with pytest.raises(ValueError, match="must match the split rows"):
        attach_model_text(split, changed_metadata, "model_text")
