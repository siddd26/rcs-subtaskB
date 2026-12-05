"""Explicit, language-specific abbreviation expansion."""

from functools import lru_cache
from typing import Mapping

import regex


@lru_cache(maxsize=32)
def _token_pattern(terms: tuple[str, ...]) -> regex.Pattern:
    alternatives = "|".join(regex.escape(term) for term in terms)
    return regex.compile(
        rf"(?<![\p{{L}}\p{{N}}_])(?:{alternatives})(?![\p{{L}}\p{{N}}_])",
        flags=regex.IGNORECASE,
    )


def replace_terms(text: str, terms: Mapping[str, str]) -> str:
    """Replace exact Unicode word tokens, preserving the token's case style."""
    if not terms:
        return text
    ordered_terms = tuple(sorted(terms, key=len, reverse=True))
    pattern = _token_pattern(ordered_terms)
    normalized_terms = {term.casefold(): value for term, value in terms.items()}

    def replacement(match: regex.Match) -> str:
        source = match.group(0)
        value = normalized_terms[source.casefold()]
        if source.isupper():
            return value.upper()
        if source[:1].isupper():
            return value[:1].upper() + value[1:]
        return value

    return pattern.sub(replacement, text)


def expand_abbreviations(text: str, dictionary: Mapping[str, str]) -> str:
    """Expand only explicitly configured abbreviations."""
    return replace_terms(text, dictionary)
