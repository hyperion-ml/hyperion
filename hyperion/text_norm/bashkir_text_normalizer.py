"""Text normalization for Bashkir transcripts."""

import re

from .bashkir_number_normalizer import (
    BashkirDigitsToWordsNumberNormalizer,
    BashkirWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class BashkirTextNormalizer(BasicTextNormalizer):
    """Normalize Bashkir text and its supported numeric expressions.

    Attributes:
        forward_number_normalizer: Bashkir word-to-digit parser.
        number_normalizer: Bashkir numeric-expression normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Bashkir"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "bak"

    def __init__(self, **kwargs) -> None:
        """Initialize the Bashkir text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = BashkirWordToDigitsNumberNormalizer()
        self.number_normalizer = BashkirDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Bashkir transcript.

        Args:
            text: Bashkir transcript.

        Returns:
            Normalized transcript with supported numeric expressions expanded.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self.forward_number_normalizer(self._normalize_case(text))
        protected, originals = self.number_normalizer.protect_unsupported_numbers(text)
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
