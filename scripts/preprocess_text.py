"""Create model-text data and a synthetic preprocessing comparison."""

import json
from pathlib import Path

import pandas as pd
import yaml

from src.preprocessing.text_preprocessing import preprocess_text
from src.preprocessing.text_preprocessing import process_dataframe


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "multilingual_cleaned.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "multilingual_preprocessed.csv"
CONFIG_PATH = ROOT / "configs" / "preprocessing.yaml"
DICTIONARY_DIR = ROOT / "configs" / "abbreviation_dictionaries"
COMPARISON_PATH = ROOT / "reports" / "preprocessing_comparison.md"

SYNTHETIC_EXAMPLES = {
    "en": "u are sooooo kind 😂😂😂!!!! \u2026 www.example.com",
    "it": "cmq sei feliceeee 🏳\ufe0f\u200d🌈!!!",
    "nl": "mss, dat is leuuuk 🤮🤮.....",
    "fa": "\u0645\u0646 \u062e\u0648\u0634\u062d\u0627\u0644 \u0634\u062f\u0645 \u064a\u0643\u200c\u0647\u0627 😂!!!",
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
    defaults = config["defaults"]
    enabled = [key for key, value in defaults.items() if value not in (False, None, "preserve")]
    lines = [
        "# Preprocessing comparison",
        "",
        "Examples below are synthetic and illustrative, not copied from the datasets.",
        "`model_text` uses the configured steps in `configs/preprocessing.yaml`; "
        "`text` and `clean_text` keep the source comment unchanged.",
        "",
        "Enabled settings: " + ", ".join(f"`{key}`" for key in enabled) + ".",
        "",
        "| Language | Synthetic input | Configured `model_text` | Same, emoji preserved | Same, with abbreviation expansion |",
        "|---|---|---|---|---|",
    ]
    for language, example in SYNTHETIC_EXAMPLES.items():
        settings = {**defaults, **config.get("languages", {}).get(language, {})}
        configured = preprocess_text(
            example, language, settings, abbreviations=dictionaries.get(language, {})
        )
        preserved = preprocess_text(
            example, language, {**settings, "emoji_mode": "preserve"}
        )
        expanded = preprocess_text(
            example,
            language,
            {**settings, "expand_abbreviations": True},
            abbreviations=dictionaries.get(language, {}),
        )
        lines.append(
            f"| {language} | {example} | {configured} | {preserved} | {expanded} |"
        )
    lines.extend(
        [
            "",
            "Emoji sequences become English names (e.g. ` :rainbow flag: `) so the "
            "tokenizer sees words and all languages share the same emoji representation. "
            "Elongated letters and repeated emoji are cut to two, `!!!!` to `!!`, and "
            "long dot runs to `...`; digits are never shortened. Persian ZWNJ is kept. "
            "Abbreviation expansion and spelling substitution stay disabled.",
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
