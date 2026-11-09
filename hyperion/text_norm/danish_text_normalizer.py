"""Text normalization for Danish transcripts."""

import re

from .danish_number_normalizer import (
    DanishDigitsToWordsNumberNormalizer,
    DanishWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class DanishTextNormalizer(BasicTextNormalizer):
    """Normalize Danish text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Danish word-to-digit parser.
        number_normalizer: Danish cardinal, decimal, percent, and DKK normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Danish"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "dan"

    def __init__(self, currency_locale: str | None = None, **kwargs) -> None:
        """Initialize the Danish text normalizer.

        Args:
            currency_locale: Optional Danish locale that resolves ``kr`` as
                DKK.
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = DanishWordToDigitsNumberNormalizer()
        self.number_normalizer = DanishDigitsToWordsNumberNormalizer(
            currency_locale=currency_locale
        )

    def __call__(self, text: str) -> str:
        """Normalize text and spell supported Danish numeric expressions.

        Args:
            text: Danish transcript.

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
