"""Text normalization for Luxembourgish transcripts."""

import re

from .luxembourgish_number_normalizer import (
    LuxembourgishWordToDigitsNumberNormalizer,
    LuxembourgishDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class LuxembourgishTextNormalizer(BasicTextNormalizer):
    """Normalize Luxembourgish text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Luxembourgish cardinal number policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Luxembourgish"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "ltz"

    def __init__(self, **kwargs) -> None:
        """Initialize the Luxembourgish text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = LuxembourgishWordToDigitsNumberNormalizer()
        self.number_normalizer = LuxembourgishDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Luxembourgish transcript.

        Args:
            text: Luxembourgish transcript.

        Returns:
            Normalized transcript with supported numerals expanded.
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
