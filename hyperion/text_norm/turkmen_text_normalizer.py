"""Text normalization for Turkmen transcripts."""

import re

from .text_normalizer import BasicTextNormalizer
from .turkmen_number_normalizer import (
    TurkmenDigitsToWordsNumberNormalizer,
    TurkmenWordToDigitsNumberNormalizer,
)


class TurkmenTextNormalizer(BasicTextNormalizer):
    """Normalize Turkmen text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Turkmen number-expression policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Turkmen"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "tuk"

    def __init__(self, **kwargs) -> None:
        """Initialize the Turkmen text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = TurkmenWordToDigitsNumberNormalizer()
        self.number_normalizer = TurkmenDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Turkmen transcript.

        Args:
            text: Turkmen transcript.

        Returns:
            Normalized transcript with supported numerals expanded.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            self._normalize_case(text),
            supported_pattern=self.number_normalizer._is_supported_rich_expression,
            additional_pattern=self.number_normalizer._ARITHMETIC_PATTERN,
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
