"""Text normalization for Amharic transcripts."""

import re

from .amharic_number_normalizer import (
    AmharicDigitsToWordsNumberNormalizer,
    AmharicWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class AmharicTextNormalizer(BasicTextNormalizer):
    """Normalize Amharic text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Amharic word-to-digit parser.
        number_normalizer: Amharic cardinal number policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Amharic"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "amh"

    def __init__(self, **kwargs) -> None:
        """Initialize the Amharic text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = AmharicWordToDigitsNumberNormalizer()
        self.number_normalizer = AmharicDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize an Amharic transcript.

        Args:
            text: Amharic transcript.

        Returns:
            Normalized transcript with supported numerals expanded.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self._normalize_case(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(text)
        protected = self.forward_number_normalizer(protected)
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
