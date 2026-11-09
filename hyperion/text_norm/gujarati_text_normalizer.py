"""Text normalization for Gujarati transcripts."""

import re

from .gujarati_number_normalizer import (
    GujaratiDigitsToWordsNumberNormalizer,
    GujaratiWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class GujaratiTextNormalizer(BasicTextNormalizer):
    """Normalize Gujarati text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Parser for supported Gujarati cardinals.
        number_normalizer: Gujarati cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Gujarati"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "guj"

    def __init__(self, **kwargs) -> None:
        """Initialize the normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = GujaratiWordToDigitsNumberNormalizer()
        self.number_normalizer = GujaratiDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize Gujarati text and supported cardinal integers.

        Args:
            text: Transcript text.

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
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(normalized, originals)
        )
