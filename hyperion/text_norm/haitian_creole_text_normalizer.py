"""Text normalization for Haitian Creole transcripts."""

import re

from .haitian_creole_number_normalizer import (
    HaitianCreoleDigitsToWordsNumberNormalizer,
    HaitianCreoleWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class HaitianCreoleTextNormalizer(BasicTextNormalizer):
    """Normalize Haitian Creole text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Haitian Creole numeric expression normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Haitian Creole"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "hat"

    def __init__(self, currency_locale: str | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = HaitianCreoleWordToDigitsNumberNormalizer()
        self.number_normalizer = HaitianCreoleDigitsToWordsNumberNormalizer(
            currency_locale=currency_locale
        )

    def __call__(self, text: str) -> str:
        """Normalize transcript text and verbalize supported numeric forms.

        Args:
            text: Haitian Creole transcript.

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
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
