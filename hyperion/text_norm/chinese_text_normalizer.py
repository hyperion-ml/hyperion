"""Text normalization for Mandarin Chinese transcripts."""

import re

from .chinese_number_normalizer import (
    ChineseDigitsToWordsNumberNormalizer,
    ChineseWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class ChineseTextNormalizer(BasicTextNormalizer):
    """Normalize Mandarin text, cardinal integers, and supported currency amounts.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Simplified Chinese cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Chinese"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "zho"

    def __init__(self, dialect: str | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = ChineseWordToDigitsNumberNormalizer()
        self.number_normalizer = ChineseDigitsToWordsNumberNormalizer(dialect=dialect)

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported cardinal integers.

        Args:
            text: Mandarin Chinese transcript.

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
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
