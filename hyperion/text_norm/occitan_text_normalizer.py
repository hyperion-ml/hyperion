"""Occitan text normalization with cardinal integer expansion."""

import re

from .occitan_number_normalizer import (
    OccitanWordToDigitsNumberNormalizer,
    OccitanDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class OccitanTextNormalizer(BasicTextNormalizer):
    """Normalize Occitan transcripts and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Occitan cardinal converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Occitan"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "oci"

    def __init__(self, **kwargs) -> None:
        """Initialize the normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = OccitanWordToDigitsNumberNormalizer()
        self.number_normalizer = OccitanDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize Occitan transcript text.

        Args:
            text: Occitan transcript.

        Returns:
            Normalized text with supported cardinal integers spelled out.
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
