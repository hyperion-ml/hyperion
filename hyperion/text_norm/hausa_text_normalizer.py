"""Text normalization for Hausa transcripts."""

import re

from .hausa_number_normalizer import (
    HausaWordToDigitsNumberNormalizer,
    HausaDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class HausaTextNormalizer(BasicTextNormalizer):
    """Normalize Hausa text and supported cardinal integers.

    Attributes:
        number_normalizer: Hausa cardinal number policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Hausa"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "hau"

    def __init__(self, **kwargs) -> None:
        """Initialize the Hausa text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = HausaWordToDigitsNumberNormalizer()
        self.number_normalizer = HausaDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Hausa transcript.

        Args:
            text: Hausa transcript.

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
