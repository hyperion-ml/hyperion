"""Text normalization for Dutch transcripts."""

import re

from .dutch_number_normalizer import (
    DutchWordToDigitsNumberNormalizer,
    DutchDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class DutchTextNormalizer(BasicTextNormalizer):
    """Normalize Dutch transcript text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Dutch cardinal integer normalizer.
        fillers: Dutch hesitation words removed when enabled.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Dutch"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "nld"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = DutchWordToDigitsNumberNormalizer()
        self.number_normalizer = DutchDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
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
