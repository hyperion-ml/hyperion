"""Text normalization for Afrikaans transcripts."""

import re

from .afrikaans_number_normalizer import (
    AfrikaansDigitsToWordsNumberNormalizer,
    AfrikaansWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class AfrikaansTextNormalizer(BasicTextNormalizer):
    """Normalize Afrikaans text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Afrikaans word-to-digit parser.
        number_normalizer: Afrikaans cardinal, decimal, percent, and ZAR normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Afrikaans"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "afr"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = AfrikaansWordToDigitsNumberNormalizer()
        self.number_normalizer = AfrikaansDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported cardinal integers.

        Args:
            text: Afrikaans transcript.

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
