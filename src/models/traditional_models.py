"""CPU-friendly TF-IDF baseline model construction."""

from typing import Any, Mapping

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def build_experiments(config: Mapping[str, Any]) -> dict[str, Pipeline]:
    """Create each configured word/character TF-IDF baseline."""
    models: dict[str, Pipeline] = {}
    random_seed = int(config["random_seed"])

    classifiers = {
        "logistic_regression": lambda options: LogisticRegression(
            random_state=random_seed, **options
        ),
        "linear_svm": lambda options: LinearSVC(
            random_state=random_seed, **options
        ),
        "complement_nb": lambda options: ComplementNB(**options),
    }

    for vectorizer_name, vectorizer_options in config["vectorizers"].items():
        options = dict(vectorizer_options)
        if "ngram_range" in options:
            options["ngram_range"] = tuple(options["ngram_range"])

        for model_name, model_options in config["models"].items():
            if model_name not in classifiers:
                raise ValueError(f"Unsupported baseline model: {model_name}")
            model_options = dict(model_options)
            models[f"{model_name}_{vectorizer_name}"] = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(dtype=np.float32, **options)),
                    ("classifier", classifiers[model_name](model_options)),
                ]
            )

    return models
