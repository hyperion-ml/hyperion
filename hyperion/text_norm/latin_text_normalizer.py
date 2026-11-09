"""Text normalization for Latin transcripts."""

import re

from .latin_number_normalizer import (
    LatinWordToDigitsNumberNormalizer,
    LatinDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class LatinTextNormalizer(BasicTextNormalizer):
    """Normalize Latin transcript text and supported cardinal numerals.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Latin cardinal numeral normalizer.
        ordinal: Whether bare integer numerals are read as ordinals.
        roman_numerals: Whether uppercase Roman numeral tokens are recognized.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Latin"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "lat"

    def __init__(
        self, ordinal: bool = False, roman_numerals: bool = True, **kwargs
    ) -> None:
        """Initialize the Latin text normalizer.

        Args:
            ordinal: Interpret integer tokens as ordinals when enabled.
            roman_numerals: Recognize unambiguous uppercase Roman numeral tokens.
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.ordinal = ordinal
        self.roman_numerals = roman_numerals
        self.forward_number_normalizer = LatinWordToDigitsNumberNormalizer(
            ordinal=ordinal, roman_numerals=roman_numerals
        )
        self.number_normalizer = LatinDigitsToWordsNumberNormalizer(
            ordinal=ordinal, roman_numerals=roman_numerals
        )

    def __call__(self, text: str) -> str:
        """Normalize text and spell supported Latin numerals.

        Args:
            text: Latin transcript text.

        Returns:
            Normalized text with supported numerals expanded.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        # Preserve case until the normalizer has checked uppercase Roman forms.
        protected, originals = self.number_normalizer.protect_unsupported_numbers(text)
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(self._normalize_case(protected))
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
