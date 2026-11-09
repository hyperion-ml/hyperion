"""Text normalization for Marathi transcripts."""

import re

from .marathi_number_normalizer import (
    MarathiDigitsToWordsNumberNormalizer,
    MarathiWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class MarathiTextNormalizer(BasicTextNormalizer):
    """Normalize Marathi transcript text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Marathi cardinal integer converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Marathi"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "mar"

    def __init__(self, **kwargs) -> None:
        """Initialize the Marathi text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = MarathiWordToDigitsNumberNormalizer()
        self.number_normalizer = MarathiDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and expand supported cardinal integers.

        Args:
            text: Marathi transcript text.

        Returns:
            Normalized transcript text.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            self._normalize_case(text),
            supported_pattern=self.number_normalizer._is_supported_numeric_expression,
            additional_pattern=self.number_normalizer._ADDITIONAL_CURRENCY_CANDIDATE_PATTERN,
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
