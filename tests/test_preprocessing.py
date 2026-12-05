from src.preprocessing.text_preprocessing import preprocess_text


def test_default_preprocessing_preserves_text_for_all_languages():
    examples = {
        "en": "Hello!!! \U0001f600",
        "it": "Perch\u00e9 \u00e8 bello!",
        "nl": "Dankjewel, h\u00e9!",
        "fa": "\u064a \u0643 \u06a9\u200c\u0647\u0627",
    }

    for language, text in examples.items():
        assert preprocess_text(text, language, {}) == text


def test_persian_variant_normalization_is_opt_in_and_keeps_zwnj():
    text = "\u064a\u0643\u200c\u0647\u0627"
    settings = {"normalize_persian_characters": True}

    assert preprocess_text(text, "fa", {}) == text
    assert preprocess_text(text, "fa", settings) == "\u06cc\u06a9\u200c\u0647\u0627"


def test_language_specific_abbreviation_examples():
    assert preprocess_text(
        "cmq",
        "it",
        {"expand_abbreviations": True},
        abbreviations={"cmq": "comunque"},
    ) == "comunque"
    assert preprocess_text(
        "mss",
        "nl",
        {"expand_abbreviations": True},
        abbreviations={"mss": "misschien"},
    ) == "misschien"


def test_configured_url_mention_and_repetition_options_apply():
    settings = {
        "normalize_urls": True,
        "normalize_mentions": True,
        "repeated_character_reduction": True,
        "max_repeated_characters": 2,
        "repeated_punctuation_reduction": True,
    }

    result = preprocess_text(
        "sooooo @user https://example.com !!!!",
        "en",
        settings,
    )

    assert result == "soo <USER> <URL> !!"


def test_ftfy_can_repair_mojibake_only_when_enabled():
    text = "caf\u00c3\u00a9"

    assert preprocess_text(text, "en", {}) == text
    assert preprocess_text(text, "en", {"ftfy_repair": True}) == "caf\u00e9"


def test_unsupported_language_and_invalid_options_are_reported():
    import pytest

    with pytest.raises(ValueError, match="Unsupported language"):
        preprocess_text("text", "xx", {})
    with pytest.raises(ValueError, match="max_repeated_characters"):
        preprocess_text(
            "soooo",
            "en",
            {"repeated_character_reduction": True, "max_repeated_characters": 0},
        )
