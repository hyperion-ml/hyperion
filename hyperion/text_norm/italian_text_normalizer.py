"""Text normalization for Italian transcripts."""

import re

from .italian_number_normalizer import (
    ItalianWordToDigitsNumberNormalizer,
    ItalianDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class ItalianTextNormalizer(BasicTextNormalizer):
    """Normalize Italian transcript text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Parser for supported Italian cardinal phrases.
        number_normalizer: Italian cardinal integer normalizer.
        fillers: Canonical Italian hesitation words removed when enabled.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Italian"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "ita"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = ItalianWordToDigitsNumberNormalizer()
        self.number_normalizer = ItalianDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self._normalize_case(text)
        text = self.forward_number_normalizer(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(text)
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
