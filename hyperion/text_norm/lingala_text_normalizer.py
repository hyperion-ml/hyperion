"""Text normalization for Lingala transcripts."""

import re

from .lingala_number_normalizer import (
    LingalaWordToDigitsNumberNormalizer,
    LingalaDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class LingalaTextNormalizer(BasicTextNormalizer):
    """Normalize Lingala text and source-attested cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Lingala cardinal number policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Lingala"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "lin"

    def __init__(self, **kwargs) -> None:
        """Initialize the Lingala text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = LingalaWordToDigitsNumberNormalizer()
        self.number_normalizer = LingalaDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Lingala transcript.

        Args:
            text: Lingala transcript.

        Returns:
            Normalized transcript with listed numerals expanded.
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
