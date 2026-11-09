"""Punjabi text normalization for Gurmukhi or Shahmukhi output."""

import re

from .punjabi_number_normalizer import (
    PunjabiDigitsToWordsNumberNormalizer,
    PunjabiWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class PunjabiTextNormalizer(BasicTextNormalizer):
    """Normalize Punjabi transcripts and supported cardinal numerals.

    Attributes:
        forward_number_normalizer: Punjabi word-to-digit parser recognizing
            validated numeric expressions in both scripts.
        number_normalizer: Punjabi cardinal normalizer for the configured script.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Punjabi"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "pan"

    def __init__(
        self, script: str = "gurmukhi", dialect: str | None = None, **kwargs
    ) -> None:
        """Initialize the Punjabi text normalizer.

        Args:
            script: Canonical number output script, ``gurmukhi`` or ``shahmukhi``.
            dialect: Punjabi locale, used to resolve ambiguous rupee symbols.
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = PunjabiWordToDigitsNumberNormalizer(
            script=script
        )
        self.number_normalizer = PunjabiDigitsToWordsNumberNormalizer(
            script=script, dialect=dialect
        )

    def __call__(self, text: str) -> str:
        """Normalize Punjabi text and spell supported cardinal numerals.

        Args:
            text: Punjabi transcript.

        Returns:
            Normalized transcript with recognized numbers in the configured script.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self.forward_number_normalizer(self._normalize_case(text))
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self.number_normalizer._is_supported_expression,
            additional_pattern=self.number_normalizer._UNSUPPORTED_CURRENCY_PATTERN,
        )
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.number_normalizer(protected)
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(normalized, originals)
        )
