from src.preprocessing.spelling_normalisation import normalise_spelling


def test_spelling_substitutions_are_disabled_by_default():
    text = "teh"

    assert normalise_spelling(text, {"teh": "the"}) == text


def test_only_explicitly_configured_spelling_is_applied_when_enabled():
    text = "teh idea"

    assert normalise_spelling(text, {"teh": "the"}, enabled=True) == "the idea"
