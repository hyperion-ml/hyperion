"""Text normalization for Javanese transcripts."""

import re

from .javanese_number_normalizer import (
    JavaneseDigitsToWordsNumberNormalizer,
    JavaneseWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class JavaneseTextNormalizer(BasicTextNormalizer):
    """Normalize Javanese text and cardinals using a configured register.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Javanese cardinal number policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Javanese"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "jav"

    def __init__(self, register: str = "ngoko", **kwargs) -> None:
        """Initialize the Javanese text normalizer.

        Args:
            register: Canonical number register, ``ngoko`` or ``krama``.
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = JavaneseWordToDigitsNumberNormalizer(
            register=register
        )
        self.number_normalizer = JavaneseDigitsToWordsNumberNormalizer(
            register=register
        )

    def __call__(self, text: str) -> str:
        """Normalize a Javanese transcript.

        Args:
            text: Javanese transcript.

        Returns:
            Normalized transcript with supported numerals canonicalized.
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
