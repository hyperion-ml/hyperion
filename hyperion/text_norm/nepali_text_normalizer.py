"""Nepali text normalization with sourced cardinal expansion."""

import re

from .nepali_number_normalizer import (
    NepaliDigitsToWordsNumberNormalizer,
    NepaliWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class NepaliTextNormalizer(BasicTextNormalizer):
    """Normalize Nepali text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Parser for supported Nepali cardinal forms.
        number_normalizer: Nepali cardinal converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Nepali"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "nep"

    def __init__(self, **kwargs) -> None:
        """Create a Nepali normalizer.

        Args:
            **kwargs: Options passed to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = NepaliWordToDigitsNumberNormalizer()
        self.number_normalizer = NepaliDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text.

        Args:
            text: Transcript text.

        Returns:
            Normalized transcript with supported integers expanded.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            self._normalize_case(text),
            supported_pattern=self.number_normalizer._is_supported_numeric_expression,
        )
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(normalized, originals)
        )
