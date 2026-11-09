"""Sinhala text normalization with sourced numeric-expression expansion."""

import re

from .sinhala_number_normalizer import (
    SinhalaDigitsToWordsNumberNormalizer,
    SinhalaWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class SinhalaTextNormalizer(BasicTextNormalizer):
    """Normalize Sinhala transcripts and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Parser for supported Sinhala cardinals.
        number_normalizer: Sinhala numeric-expression converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Sinhala"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "sin"

    def __init__(self, **kwargs) -> None:
        """Initialize the normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = SinhalaWordToDigitsNumberNormalizer()
        self.number_normalizer = SinhalaDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize Sinhala transcript text.

        Args:
            text: Sinhala transcript.

        Returns:
            Normalized transcript with supported numeric expressions spelled.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            self._normalize_case(text),
            supported_pattern=self.number_normalizer._is_supported_numeric_expression,
            additional_pattern=self.number_normalizer._lkr_candidate_pattern,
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
