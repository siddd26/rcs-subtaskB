from src.preprocessing.emoji_processing import (
    convert_emojis_to_text,
    extract_emojis,
)


def test_emoji_detection_preserves_sequences():
    text = "Hi \U0001f469\U0001f3fd\u200d\U0001f4bb!"

    assert extract_emojis(text) == ["\U0001f469\U0001f3fd\u200d\U0001f4bb"]
    assert text.endswith("!")


def test_emoji_conversion_is_available_as_an_optional_representation():
    assert convert_emojis_to_text("I \u2764\ufe0f this") == "I  :red heart:  this"
    assert convert_emojis_to_text("\U0001f92e") == " :face vomiting: "
