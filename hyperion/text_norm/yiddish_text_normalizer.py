"""Text normalization for Yiddish transcripts."""

import re

from .text_normalizer import BasicTextNormalizer
from .yiddish_number_normalizer import (
    YiddishDigitsToWordsNumberNormalizer,
    YiddishWordToDigitsNumberNormalizer,
)


class YiddishTextNormalizer(BasicTextNormalizer):
    """Normalize Yiddish text and sourced cardinal values.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Yiddish cardinal number policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Yiddish"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "yid"

    def __init__(self, **kwargs) -> None:
        """Initialize a Yiddish text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = YiddishWordToDigitsNumberNormalizer()
        self.number_normalizer = YiddishDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Yiddish transcript.

        Args:
            text: Yiddish transcript.

        Returns:
            Normalized transcript with supported numerals expanded.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected = self._normalize_case(text)
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        # Parse spoken number words before the digit normalizer expands numeric
        # expressions such as currencies. Protecting first can render a currency
        # amount as words and then reinterpret those words as a separate number.
        protected = self.forward_number_normalizer(protected)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            protected
        )
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
