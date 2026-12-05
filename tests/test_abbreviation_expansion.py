from src.preprocessing.abbreviation_expansion import expand_abbreviations


def test_expansion_uses_unicode_word_boundaries_and_preserves_case_style():
    dictionary = {"btw": "by the way", "u": "you"}

    assert expand_abbreviations("BTW, u are kind.", dictionary) == (
        "BY THE WAY, you are kind."
    )
    assert expand_abbreviations("budget", dictionary) == "budget"


def test_ambiguous_abbreviations_are_not_expanded():
    dictionary = {"u": "you"}

    assert expand_abbreviations("ur", dictionary) == "ur"


def test_empty_farsi_dictionary_leaves_text_unchanged():
    text = "\u0633\u0644\u0627\u0645 \U0001f60a"

    assert expand_abbreviations(text, {}) == text
