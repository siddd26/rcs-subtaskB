"""Emoji inspection and optional text conversion."""

import emoji


def extract_emojis(text: str) -> list[str]:
    """Return emoji sequences without changing the input text."""
    return [match["emoji"] for match in emoji.emoji_list(text)]


def convert_emojis_to_text(text: str) -> str:
    """Replace emoji sequences with descriptive names from the emoji package."""
    return emoji.demojize(text)
