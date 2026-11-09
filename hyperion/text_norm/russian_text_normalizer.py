"""Text normalization for Russian transcripts."""

import re

from .russian_number_normalizer import (
    RussianWordToDigitsNumberNormalizer,
    RussianDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class RussianTextNormalizer(BasicTextNormalizer):
    """Normalize Russian text and supported nominative cardinal integers.

    Attributes:
        forward_number_normalizer: Russian nominative word-to-digit parser.
        number_normalizer: Russian cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Russian"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "rus"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = RussianWordToDigitsNumberNormalizer()
        self.number_normalizer = RussianDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported cardinal integers.

        Args:
            text: Russian transcript.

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
