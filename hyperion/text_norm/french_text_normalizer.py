"""French text normalization rules for ASR comparison."""

import re
from collections.abc import Mapping

from .french_number_normalizer import (
    FrenchDigitsToWordsNumberNormalizer,
    FrenchWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class FrenchTextNormalizer(BasicTextNormalizer):
    """Normalize common French ASR variants while preserving accents.

    The normalizer lowercases text, removes bracketed annotations and
    punctuation, and verbalizes validated cardinal numerals.

    Attributes:
        forward_number_normalizer: French word-to-digit parser.
        split_chars: Whether output is split into grapheme clusters.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "French"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "fra"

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
        preserve_punctuation: str = "",
        preserve_symbols: str = "",
        annotation_replacements: Mapping[str, str] | None = None,
        **normalizer_options,
    ) -> None:
        """Initialize the French normalizer.

        Args:
            remove_punctuation: Remove punctuation characters.
            remove_symbols: Remove symbol characters.
            remove_diacritics: Remove accents from letters.
            split_chars: Split output into grapheme clusters.
            normalize_apostrophes: Replace U+2019 with an ASCII apostrophe.
            lowercase: Convert transcript text to lowercase.
            remove_bracketed_content: Remove text in square or angle brackets.
            remove_parenthesized_content: Remove text in parentheses.
            unicode_normalization: Unicode form: ``none``, ``NFC``, ``NFKD``, or
                ``NFKC``; overridden by ``remove_diacritics``.
            remove_fillers: Remove the configured filler tokens when enabled.
            preserve_punctuation: Literal Unicode punctuation to retain during
                cleanup when punctuation removal is enabled.
            preserve_symbols: Literal Unicode symbols to retain during cleanup
                when symbol removal is enabled.
            annotation_replacements: Mapping from literal annotations to
                canonical output; empty values remove matched annotations.
        """
        super().__init__(
            remove_punctuation,
            remove_symbols,
            remove_diacritics,
            split_chars,
            normalize_apostrophes,
            lowercase,
            remove_bracketed_content,
            remove_parenthesized_content,
            unicode_normalization,
            remove_fillers=remove_fillers,
            preserve_punctuation=preserve_punctuation,
            preserve_symbols=preserve_symbols,
            annotation_replacements=annotation_replacements,
            **normalizer_options,
        )
        self.forward_number_normalizer = FrenchWordToDigitsNumberNormalizer()
        self.number_normalizer = FrenchDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize one French transcript.

        Args:
            text: Input transcript.

        Returns:
            Normalized transcript.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self._normalize_case(text)
        text = self.forward_number_normalizer(text)
        if self.standardize_numbers_digits_to_words:
            text = self.number_normalizer._replace_ordinal_expressions(text)
        text, protected_numbers = self.number_normalizer.protect_unsupported_numbers(
            text
        )
        text = self.number_normalizer(text)
        text = self._remove_bracketed_text(text)
        text = self._remove_parenthesized_text(text)
        text = self._normalize_unicode_text(text, keep="'")
        text = self._normalize_whitespace(text)
        text = self.number_normalizer.restore_protected_numbers(text, protected_numbers)
        return self._split_text_chars(text)
