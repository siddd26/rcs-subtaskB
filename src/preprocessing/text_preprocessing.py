"""Configurable multilingual model-text transformations."""

import unicodedata
from typing import Any, Mapping, Optional

import ftfy
import pandas as pd
import regex

from src.preprocessing.abbreviation_expansion import expand_abbreviations
from src.preprocessing.emoji_processing import convert_emojis_to_text
from src.preprocessing.spelling_normalisation import normalise_spelling

SUPPORTED_LANGUAGES = {"en", "it", "nl", "fa"}
_URL_PATTERN = regex.compile(r"(?i)\b(?:https?://|www\.)\S+")
_MENTION_PATTERN = regex.compile(r"(?<![\p{L}\p{N}_])@[\p{L}\p{N}_]+")
# Elongated letters and repeated emoji ("soooo", repeated emoji); digits and
# punctuation are excluded so numbers such as "2000" stay intact.
_REPEATED_CHARACTER_PATTERN = regex.compile(
    r"(?P<char>(?=[\p{L}\p{Extended_Pictographic}])\X)(?P=char){2,}"
)
_REPEATED_PUNCTUATION_PATTERN = regex.compile(r"([!?,])\1{2,}")
_LONG_ELLIPSIS_PATTERN = regex.compile(r"\.{4,}")
# Zero-width space/joiner, word joiner, BOM, variation selectors and bidi marks.
# ZWNJ (U+200C) is kept because it is meaningful in Persian orthography.
_INVISIBLE_PATTERN = regex.compile(
    "[\u200b\u200d\u2060\ufeff\ufe0e\ufe0f\u200e\u200f]"
)


def preprocess_text(
    text: str,
    language: str,
    settings: Mapping[str, Any],
    *,
    abbreviations: Optional[Mapping[str, str]] = None,
    spelling_corrections: Optional[Mapping[str, str]] = None,
) -> str:
    """Apply configured, conservative transformations to a separate model copy."""
    if not isinstance(text, str):
        raise TypeError("Preprocessing input must be a string")
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language code: {language}")

    result = ftfy.fix_text(text) if settings.get("ftfy_repair", False) else text
    unicode_form = settings.get("unicode_form")
    if unicode_form:
        if unicode_form not in {"NFC", "NFD", "NFKC", "NFKD"}:
            raise ValueError(f"Unsupported Unicode normalization form: {unicode_form}")
        result = unicodedata.normalize(unicode_form, result)

    if language == "fa" and settings.get("normalize_persian_characters", False):
        result = result.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")

    if settings.get("normalize_urls", False):
        result = _URL_PATTERN.sub("<URL>", result)
    if settings.get("normalize_mentions", False):
        result = _MENTION_PATTERN.sub("<USER>", result)

    if settings.get("expand_abbreviations", False):
        result = expand_abbreviations(result, abbreviations or {})
    result = normalise_spelling(
        result,
        spelling_corrections or {},
        enabled=settings.get("normalize_spelling", False),
    )

    if settings.get("repeated_character_reduction", False):
        limit = int(settings.get("max_repeated_characters", 2))
        if limit < 1:
            raise ValueError("max_repeated_characters must be at least 1")
        result = _REPEATED_CHARACTER_PATTERN.sub(
            lambda match: match.group("char") * limit,
            result,
        )
    if settings.get("repeated_punctuation_reduction", False):
        result = _REPEATED_PUNCTUATION_PATTERN.sub(r"\1\1", result)
        result = _LONG_ELLIPSIS_PATTERN.sub("...", result)

    emoji_mode = settings.get("emoji_mode", "preserve")
    if emoji_mode == "demojize":
        result = convert_emojis_to_text(result)
    elif emoji_mode != "preserve":
        raise ValueError(f"Unsupported emoji mode: {emoji_mode}")

    if settings.get("remove_invisible_characters", False):
        result = _INVISIBLE_PATTERN.sub("", result)

    if settings.get("whitespace_normalization", False):
        result = regex.sub(r"\s+", " ", result).strip()

    return result


def process_dataframe(
    frame: pd.DataFrame,
    config: Mapping[str, Any],
    abbreviation_dictionaries: Mapping[str, Mapping[str, str]],
) -> pd.DataFrame:
    """Return a copy with configured `model_text`; existing columns are preserved."""
    result = frame.copy()
    defaults = config["defaults"]
    language_settings = config.get("languages", {})
    spelling_dictionaries = config.get("spelling_corrections", {})
    model_text = []

    for row in result.itertuples(index=False):
        row_values = row._asdict()
        language = row_values["language"]
        settings = {**defaults, **language_settings.get(language, {})}
        model_text.append(
            preprocess_text(
                row_values["clean_text"],
                language,
                settings,
                abbreviations=abbreviation_dictionaries.get(language, {}),
                spelling_corrections=spelling_dictionaries.get(language, {}),
            )
        )

    result["model_text"] = model_text
    return result
