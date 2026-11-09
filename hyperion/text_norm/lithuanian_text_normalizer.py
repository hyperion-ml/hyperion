"""Text normalization for Lithuanian transcripts."""

import re

from .lithuanian_number_normalizer import (
    LithuanianDigitsToWordsNumberNormalizer,
    LithuanianWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class LithuanianTextNormalizer(BasicTextNormalizer):
    """Normalize Lithuanian text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Lithuanian numeric-expression normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Lithuanian"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "lit"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = LithuanianWordToDigitsNumberNormalizer()
        self.number_normalizer = LithuanianDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported numeric expressions.

        Args:
            text: Lithuanian transcript.

        Returns:
            Normalized transcript.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            self._normalize_case(text),
            supported_pattern=self.number_normalizer._is_supported_numeric_expression,
        )
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
