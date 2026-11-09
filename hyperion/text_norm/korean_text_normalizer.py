"""Text normalization for Korean transcripts."""

import re

from .korean_number_normalizer import (
    KoreanWordToDigitsNumberNormalizer,
    KoreanDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class KoreanTextNormalizer(BasicTextNormalizer):
    """Normalize Korean text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Korean Sino-Korean cardinal normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Korean"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "kor"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = KoreanWordToDigitsNumberNormalizer()
        # Keep the parser instance available for its whole-span date/time guard
        # even if callers replace the forward conversion callable.
        self._date_time_guard = self.forward_number_normalizer
        self.number_normalizer = KoreanDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported cardinal integers.

        Args:
            text: Korean transcript.

        Returns:
            Normalized transcript.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected_scientific, scientific_originals = (
            self.number_normalizer.protect_scientific_expressions(
                self._normalize_case(text)
            )
        )
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            protected_scientific
        )
        protected, date_time_expressions = (
            self._date_time_guard._protect_date_and_time_expressions(protected)
        )
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer.restore_protected_numbers(
            protected, scientific_originals
        )
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        for marker, original in date_time_expressions.items():
            text = text.replace(marker, original)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
