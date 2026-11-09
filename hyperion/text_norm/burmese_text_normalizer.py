"""Text normalization for Burmese transcripts."""

import re

from .base_number_normalizer import BaseNumberNormalizer
from .burmese_number_normalizer import (
    BurmeseDigitsToWordsNumberNormalizer,
    BurmeseWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class BurmeseTextNormalizer(BasicTextNormalizer):
    """Normalize Burmese text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Burmese word-to-digit parser.
        number_normalizer: Burmese cardinal number policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Burmese"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "mya"

    def __init__(self, **kwargs) -> None:
        """Initialize the Burmese text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = BurmeseWordToDigitsNumberNormalizer()
        self.number_normalizer = BurmeseDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Burmese transcript.

        Args:
            text: Burmese transcript.

        Returns:
            Normalized transcript with supported numerals expanded.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self._normalize_case(text)
        # The forward parser can mistake the coefficient in a scaled MMK
        # amount (for example, ``MMK 1.5 သန်း``) for an ordinary currency
        # amount before it sees the Burmese scale word. Shield numeric spans
        # during that pass, then let the digit-to-words normalizer handle the
        # complete expression.
        text, scaled_number_tokens = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=lambda token: False,
            additional_pattern=self.number_normalizer._SCALED_CURRENCY_PATTERN,
        )
        text = self.forward_number_normalizer(text)
        text = self.number_normalizer.restore_protected_numbers(
            text, scaled_number_tokens
        )
        protected, originals = self.number_normalizer.protect_unsupported_numbers(text)
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        text = self.number_normalizer.restore_protected_numbers(text, originals)
        return self._split_text_chars(text)
