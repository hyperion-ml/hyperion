"""Text normalization for standard Malagasy transcripts."""

import re

from .malagasy_number_normalizer import (
    MalagasyDigitsToWordsNumberNormalizer,
    MalagasyWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class MalagasyTextNormalizer(BasicTextNormalizer):
    """Normalize standard Malagasy text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Malagasy cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Malagasy"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "mlg"

    def __init__(self, **kwargs) -> None:
        """Initialize the normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = MalagasyWordToDigitsNumberNormalizer()
        self.number_normalizer = MalagasyDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Malagasy transcript and spell supported integers.

        Args:
            text: Transcript text.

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
        normalized = self._normalize_unicode_text(protected)
        normalized = self.number_normalizer.restore_protected_numbers(
            normalized, originals
        )
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(normalized)
