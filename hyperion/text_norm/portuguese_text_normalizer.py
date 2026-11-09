"""Text normalization for Portuguese transcripts."""

import re

from .portuguese_number_normalizer import (
    PortugueseDigitsToWordsNumberNormalizer,
    PortugueseWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class PortugueseTextNormalizer(BasicTextNormalizer):
    """Normalize Portuguese text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Locale-aware parser for Portuguese cardinals.
        number_normalizer: Portuguese numeric-expression normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Portuguese"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "por"

    def __init__(self, dialect: str | None = None, **kwargs) -> None:
        """Initialize a Portuguese text normalizer.

        Args:
            dialect: Locale or dialect identifier. Missing values use European
                Portuguese; Brazilian Portuguese accepts ``pt-BR`` or ``por-bra``.
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = PortugueseWordToDigitsNumberNormalizer(
            dialect=dialect
        )
        self.number_normalizer = PortugueseDigitsToWordsNumberNormalizer(
            dialect=dialect
        )

    def __call__(self, text: str) -> str:
        """Normalize text and spell supported Portuguese numeric expressions.

        Args:
            text: Portuguese transcript.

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
