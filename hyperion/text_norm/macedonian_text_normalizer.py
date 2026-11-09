"""Macedonian text normalization with sourced cardinal expansion."""

import re

from .macedonian_number_normalizer import (
    MacedonianWordToDigitsNumberNormalizer,
    MacedonianDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class MacedonianTextNormalizer(BasicTextNormalizer):
    """Normalize Macedonian text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Macedonian cardinal converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Macedonian"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "mkd"

    def __init__(self, **kwargs) -> None:
        """Create a Macedonian normalizer.

        Args:
            **kwargs: Options passed to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = MacedonianWordToDigitsNumberNormalizer()
        self.number_normalizer = MacedonianDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and expand supported cardinals.

        Args:
            text: Transcript text.

        Returns:
            Normalized transcript.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            self._normalize_case(text)
        )
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(normalized, originals)
        )
