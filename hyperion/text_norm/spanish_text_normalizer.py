"""Spanish text normalization rules for ASR comparison."""

import re

from .spanish_number_normalizer import (
    SpanishDigitsToWordsNumberNormalizer,
    SpanishWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class SpanishTextNormalizer(BasicTextNormalizer):
    """Normalize common Spanish ASR variants while preserving Spanish orthography.

    The normalizer lowercases text, removes bracketed annotations and punctuation,
    and spells out validated cardinal numerals. Accented letters remain unchanged.

    Attributes:
        forward_number_normalizer: Spanish word-to-digit parser.
        split_chars: Whether output is split into grapheme clusters.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Spanish"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "spa"

    def __init__(
        self,
        remove_punctuation: bool = True,
        remove_symbols: bool = True,
        remove_diacritics: bool = False,
        split_chars: bool = False,
        normalize_apostrophes: bool = True,
        lowercase: bool = True,
        remove_bracketed_content: bool = True,
        remove_parenthesized_content: bool = True,
        unicode_normalization: str = "NFKC",
        remove_fillers: bool = False,
        dialect: str | None = None,
    ) -> None:
        """Initialize the Spanish normalizer.

        Args:
            remove_punctuation: Remove punctuation characters.
            remove_symbols: Remove symbol characters.
            remove_diacritics: Remove accents from letters.
            split_chars: Split the result into grapheme clusters.
            normalize_apostrophes: Replace U+2019 with an ASCII apostrophe.
            lowercase: Convert transcript text to lowercase.
            remove_bracketed_content: Remove text in square or angle brackets.
            remove_parenthesized_content: Remove text in parentheses.
            unicode_normalization: Unicode form: ``none``, ``NFC``, ``NFKD``, or
                ``NFKC``; overridden by ``remove_diacritics``.
            remove_fillers: Remove the configured filler tokens when enabled.
            dialect: Optional language-country locale used to resolve
                otherwise ambiguous local currency symbols.
        """
        super().__init__(
            remove_punctuation=remove_punctuation,
            remove_symbols=remove_symbols,
            remove_diacritics=remove_diacritics,
            split_chars=split_chars,
            normalize_apostrophes=normalize_apostrophes,
            lowercase=lowercase,
            remove_bracketed_content=remove_bracketed_content,
            remove_parenthesized_content=remove_parenthesized_content,
            unicode_normalization=unicode_normalization,
            remove_fillers=remove_fillers,
        )
        self.forward_number_normalizer = SpanishWordToDigitsNumberNormalizer()
        self.standardize_numbers = SpanishDigitsToWordsNumberNormalizer(dialect=dialect)

    def __call__(self, text: str) -> str:
        """Normalize one Spanish transcript.

        Args:
            text: Input transcript.

        Returns:
            Normalized transcript.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self._normalize_case(text)
        text = self.forward_number_normalizer(text)
        text = self.standardize_numbers.qualify_locale_currency_symbols(text)
        text = self.standardize_numbers.qualify_pab_currency_symbol(text)
        text = self.standardize_numbers.qualify_crc_currency_symbol(text)
        text = self.standardize_numbers.normalize_ordinal_abbreviations(text)
        text, protected_numbers = self.standardize_numbers.protect_unsupported_numbers(
            text
        )
        text = self.standardize_numbers(text)
        text = self._remove_bracketed_text(text)
        text = self._remove_parenthesized_text(text)

        text = self._normalize_case(self._normalize_unicode_text(text))
        text = self._normalize_whitespace(text)
        text = self.standardize_numbers.restore_protected_numbers(
            text, protected_numbers
        )
        return self._split_text_chars(text)
