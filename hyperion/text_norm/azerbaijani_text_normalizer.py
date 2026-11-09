"""Text normalization for Azerbaijani transcripts."""

import re

from .azerbaijani_number_normalizer import (
    AzerbaijaniWordToDigitsNumberNormalizer,
    AzerbaijaniDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class AzerbaijaniTextNormalizer(BasicTextNormalizer):
    """Normalize Azerbaijani text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Azerbaijani word-to-digit parser.
        number_normalizer: Azerbaijani cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Azerbaijani"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "aze"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = AzerbaijaniWordToDigitsNumberNormalizer()
        self.number_normalizer = AzerbaijaniDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported cardinal integers.

        Args:
            text: Azerbaijani transcript.

        Returns:
            Normalized transcript.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self.forward_number_normalizer(self._normalize_case(text))
        protected, originals = self.number_normalizer.protect_unsupported_numbers(text)
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
