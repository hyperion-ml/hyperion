"""Text normalization for Lao transcripts."""

import re

from .lao_number_normalizer import (
    LaoDigitsToWordsNumberNormalizer,
    LaoWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class LaoTextNormalizer(BasicTextNormalizer):
    """Normalize Lao text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Lao cardinal number policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Lao"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "lao"

    def __init__(self, **kwargs) -> None:
        """Initialize a Lao text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = LaoWordToDigitsNumberNormalizer()
        self.number_normalizer = LaoDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Lao transcript.

        Args:
            text: Lao transcript.

        Returns:
            Normalized transcript with supported numeric expressions expanded.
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
