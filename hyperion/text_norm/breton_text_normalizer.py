"""Breton transcript normalization with cardinal integer expansion."""

import re

from .breton_number_normalizer import (
    BretonWordToDigitsNumberNormalizer,
    BretonDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class BretonTextNormalizer(BasicTextNormalizer):
    """Normalize Breton text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Breton cardinal converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Breton"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "bre"

    def __init__(self, **kwargs) -> None:
        """Initialize the normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = BretonWordToDigitsNumberNormalizer()
        self.number_normalizer = BretonDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize Breton transcript text.

        Args:
            text: Breton transcript.

        Returns:
            Normalized transcript with supported cardinal values spelled out.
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
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(normalized, originals)
        )
