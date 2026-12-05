"""Create model-text data and a synthetic preprocessing comparison."""

import json
from pathlib import Path

import pandas as pd
import yaml

from src.preprocessing.emoji_processing import convert_emojis_to_text
from src.preprocessing.text_preprocessing import preprocess_text
from src.preprocessing.text_preprocessing import process_dataframe


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "multilingual_cleaned.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "multilingual_preprocessed.csv"
CONFIG_PATH = ROOT / "configs" / "preprocessing.yaml"
DICTIONARY_DIR = ROOT / "configs" / "abbreviation_dictionaries"
COMPARISON_PATH = ROOT / "reports" / "preprocessing_comparison.md"

SYNTHETIC_EXAMPLES = {
    "en": "u are sooooo kind 😂!!!",
    "it": "cmq sei feliceeee 😂!!!",
    "nl": "mss, dat is leuuuk 😀!!!",
    "fa": "من خوشحال شدم 😂!!!",
}
DICTIONARY_FILES = {
    "en": "english.json",
    "it": "italian.json",
    "nl": "dutch.json",
    "fa": "farsi.json",
}


def load_abbreviation_dictionaries() -> dict[str, dict[str, str]]:
    dictionaries = {}
    for language, filename in DICTIONARY_FILES.items():
        path = DICTIONARY_DIR / filename
        with path.open(encoding="utf-8") as dictionary_file:
            dictionary = json.load(dictionary_file)
        if not isinstance(dictionary, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in dictionary.items()
        ):
            raise ValueError(f"Abbreviation dictionary must map strings to strings: {path}")
        dictionaries[language] = dictionary
    return dictionaries


def build_comparison_report(config, dictionaries) -> str:
    lines = [
        "# Preprocessing comparison",
        "",
        "Examples below are synthetic and illustrative, not copied from the datasets.",
        "Transformations are opt-in; the default configuration preserves the cleaned text.",
        "",
        "| Language | Synthetic input | Emoji preserved | Emoji as text | Optional conservative transforms |",
        "|---|---|---|---|---|",
    ]
    defaults = config["defaults"]
    for language, example in SYNTHETIC_EXAMPLES.items():
        base_settings = {**defaults, **config.get("languages", {}).get(language, {})}
        expanded_settings = {
            **base_settings,
            "expand_abbreviations": True,
            "repeated_character_reduction": True,
            "repeated_punctuation_reduction": True,
        }
        demojized_settings = {**base_settings, "emoji_mode": "demojize"}
        abbreviation_text = preprocess_text(
            example,
            language,
            expanded_settings,
            abbreviations=dictionaries.get(language, {}),
        )
        preserved = preprocess_text(example, language, base_settings)
        demojized = preprocess_text(example, language, demojized_settings)
        lines.append(
            f"| {language} | {example} | {preserved} | {demojized} | {abbreviation_text} |"
        )
    lines.extend(
        [
            "",
            "Emoji sequences are detected with the `emoji` package and are preserved by default. "
            "Demojizing is an alternative model-text representation, not a replacement for the source.",
            "Repeated characters and punctuation are unchanged by default; optional reduction is "
            "limited to two repeated characters/punctuation marks.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    dictionaries = load_abbreviation_dictionaries()
    cleaned = pd.read_csv(INPUT_PATH, keep_default_na=False, encoding="utf-8")
    processed = process_dataframe(cleaned, config, dictionaries)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    COMPARISON_PATH.write_text(
        build_comparison_report(config, dictionaries),
        encoding="utf-8",
    )
    print(f"Preprocessed {len(processed)} rows -> {OUTPUT_PATH}")
    print(f"Comparison report -> {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
