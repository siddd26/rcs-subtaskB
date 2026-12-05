"""Optional, explicitly configured spelling substitutions."""

from typing import Mapping

from src.preprocessing.abbreviation_expansion import replace_terms


def normalise_spelling(
    text: str,
    corrections: Mapping[str, str],
    *,
    enabled: bool = False,
) -> str:
    """Apply only supplied language-specific corrections when enabled."""
    if not enabled:
        return text
    return replace_terms(text, corrections)
