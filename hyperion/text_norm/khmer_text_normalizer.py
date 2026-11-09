"""Text normalization for Khmer transcripts."""

import re

from .khmer_number_normalizer import (
    KhmerDigitsToWordsNumberNormalizer,
    KhmerWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class KhmerTextNormalizer(BasicTextNormalizer):
    """Normalize Khmer text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Khmer cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Khmer"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "khm"

    def __init__(self, **kwargs) -> None:
        """Initialize the normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = KhmerWordToDigitsNumberNormalizer()
        self.number_normalizer = KhmerDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Khmer transcript and spell supported integers.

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
        # Keep scale words attached to explicit currency amounts before the
        # forward Khmer numeral parser sees them as separate numeric spans.
        protected = self.number_normalizer._replace_scaled_currency_amounts(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(normalized, originals)
        )
