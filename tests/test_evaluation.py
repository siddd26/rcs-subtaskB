import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_models import (
    build_evaluation_report,
    predict_with_confidence,
    select_best_model,
)
from src.evaluation.error_analysis import (
    build_prediction_frame,
    categorize_predictions,
)
from src.evaluation.metrics import classification_metrics


def test_evaluation_report_contains_structured_metrics_and_dynamic_support():
    validation = pd.DataFrame(
        [
            {
                "model": "logistic_regression_character",
                "language": "overall",
                "accuracy": 0.7,
                "macro_precision": 0.7,
                "macro_recall": 0.8,
                "macro_f1": 0.72,
                "f1_class_0": 0.7,
                "f1_class_1": 0.74,
                "f1_class_2": 0.71,
                "support_class_0": 8,
                "support_class_1": 4,
                "support_class_2": 3,
            },
            {
                "model": "logistic_regression_character",
                "language": "fa",
                "accuracy": 0.6,
                "macro_precision": 0.6,
                "macro_recall": 0.7,
                "macro_f1": 0.58,
                "f1_class_0": 0.5,
                "f1_class_1": 0.66,
                "f1_class_2": 0.6,
                "support_class_0": 2,
                "support_class_1": 1,
                "support_class_2": 2,
            },
        ]
    )
    metrics = {
        "overall": classification_metrics([0, 0, 1, 2], [0, 1, 1, 0]),
        "fa": classification_metrics([0, 2], [0, 2]),
    }

    report = build_evaluation_report(
        "logistic_regression_character",
        0.72,
        validation,
        metrics,
    )

    assert "## Validation comparison" in report
    assert "## Per-language validation metrics" in report
    assert "## Held-out test per-class metrics" in report
    assert "## Held-out test confusion matrices" in report
    assert "| TF-IDF features | Macro-F1 | Accuracy |" in report
    assert (
        "| Language | Model | Rows | Macro-F1 | NOT_HATE F1 | IMPLICIT_HATE F1 "
        "| EXPLICIT_HATE F1 | Accuracy |" in report
    )
    assert "Farsi has 5 validation comments" in report
    assert "Farsi test subset has only 2 comments" in report
    assert "Farsi test subset has only 2 comments (1 NOT_HATE, 0 IMPLICIT_HATE, 1 EXPLICIT_HATE)" in report
    assert "| fa | EXPLICIT_HATE | 0 | 0 | 1 |" in report


def test_model_selection_uses_overall_validation_macro_f1_only():
    validation = pd.DataFrame(
        {
            "model": ["word", "word", "character", "character"],
            "language": ["overall", "fa", "overall", "fa"],
            "macro_f1": [0.71, 0.1, 0.72, 0.99],
        }
    )

    assert select_best_model(validation) == ("character", 0.72)


def test_model_selection_rejects_duplicate_overall_rows():
    validation = pd.DataFrame(
        {
            "model": ["word", "word"],
            "language": ["overall", "overall"],
            "macro_f1": [0.7, 0.8],
        }
    )

    with pytest.raises(ValueError, match="one overall row per model"):
        select_best_model(validation)


def test_prediction_confidence_uses_maximum_class_probability():
    class ProbabilisticModel:
        def predict(self, texts):
            return np.array([0, 1])

        def predict_proba(self, texts):
            return np.array([[0.8, 0.2], [0.1, 0.9]])

    predictions, confidence = predict_with_confidence(
        ProbabilisticModel(),
        ["first", "second"],
    )

    assert predictions.tolist() == [0, 1]
    assert confidence.tolist() == [0.8, 0.9]


def test_error_analysis_keeps_original_processed_text_and_all_outcomes():
    frame = pd.DataFrame(
        {
            "text": ["raw  one", "raw two", "raw three", "raw four", "raw five"],
            "model_text": ["clean one", "clean two", "clean three", "clean four", "clean five"],
            "label": [0, 1, 2, 2, 0],
            "language": ["en", "fa", "it", "nl", "en"],
            "source_dataset": ["en_train", "fa_dev", "it_train", "nl_train", "en_train"],
            "source_id": ["1", "2", "3", "4", "5"],
        }
    )

    predictions = build_prediction_frame(
        frame,
        [1, 0, 1, 2, 0],
        [0.8, 0.7, 0.9, 0.95, 0.6],
    )
    categories = categorize_predictions(predictions)

    assert predictions["original_text"].tolist() == frame["text"].tolist()
    assert predictions["processed_text"].tolist() == frame["model_text"].tolist()
    assert len(categories["false_alarms"]) == 1
    assert len(categories["missed_hate"]) == 1
    assert len(categories["hate_type_confusions"]) == 1
    assert len(categories["correct_predictions"]) == 2
    assert categories["false_alarms"]["prediction_confidence"].iloc[0] == 0.8


def test_prediction_frame_rejects_misaligned_confidence():
    frame = pd.DataFrame(
        {
            "text": ["raw"],
            "model_text": ["processed"],
            "label": [1],
            "language": ["fa"],
            "source_dataset": ["fa_dev"],
            "source_id": ["1"],
        }
    )

    with pytest.raises(ValueError, match="rows and confidences"):
        build_prediction_frame(frame, [1], [])
