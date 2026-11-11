"""Text normalization for Turkish transcripts."""

import re

from .text_normalizer import BasicTextNormalizer
from .turkish_number_normalizer import (
    TurkishDigitsToWordsNumberNormalizer,
    TurkishWordToDigitsNumberNormalizer,
)


class TurkishTextNormalizer(BasicTextNormalizer):
    """Normalize Turkish text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Turkish cardinal, decimal, percent, and TRY normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Turkish"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "tur"

    def __init__(self, **kwargs) -> None:
        """Initialize the Turkish text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = TurkishWordToDigitsNumberNormalizer()
        self.number_normalizer = TurkishDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize text and spell supported Turkish numeric expressions.

        Args:
            text: Turkish transcript.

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
        if self.standardize_numbers_digits_to_words:
            protected = self.number_normalizer.convert_scaled_try_amounts(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
