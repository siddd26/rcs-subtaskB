"""Emoji inspection and optional text conversion."""

import emoji


def extract_emojis(text: str) -> list[str]:
    """Return emoji sequences without changing the input text."""
    return [match["emoji"] for match in emoji.emoji_list(text)]


def _readable_name(_chars: str, data: dict) -> str:
    # ":face_vomiting:" -> " :face vomiting: " so subword tokenizers see real words.
    return " :" + data["en"].strip(":").replace("_", " ") + ": "


def convert_emojis_to_text(text: str) -> str:
    """Replace each emoji sequence with its English CLDR name, e.g. ` :rainbow flag: `.

    English names are used for every language, so the same emoji maps to the same
    words in English, Italian, Dutch and Persian comments.
    """
    return emoji.replace_emoji(text, replace=_readable_name)
