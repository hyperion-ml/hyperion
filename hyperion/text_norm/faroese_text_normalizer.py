"""Text normalization for Faroese transcripts."""

import re

from .faroese_number_normalizer import (
    FaroeseDigitsToWordsNumberNormalizer,
    FaroeseWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class FaroeseTextNormalizer(BasicTextNormalizer):
    """Normalize Faroese text and independently sourced cardinal values.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Faroese cardinal number policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Faroese"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "fao"

    def __init__(self, currency_locale: str | None = None, **kwargs) -> None:
        """Initialize a Faroese text normalizer.

        Args:
            currency_locale: Optional Faroese locale resolving ``kr`` as DKK.
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = FaroeseWordToDigitsNumberNormalizer()
        self.number_normalizer = FaroeseDigitsToWordsNumberNormalizer(
            currency_locale=currency_locale
        )

    def __call__(self, text: str) -> str:
        """Normalize a Faroese transcript.

        Args:
            text: Faroese transcript.

        Returns:
            Normalized transcript with supported numerals expanded.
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
