"""Welsh text normalization with configurable cardinal number system."""

import re

from .text_normalizer import BasicTextNormalizer
from .welsh_number_normalizer import (
    WelshWordToDigitsNumberNormalizer,
    WelshDigitsToWordsNumberNormalizer,
)


class WelshTextNormalizer(BasicTextNormalizer):
    """Normalize Welsh text and canonicalize supported cardinal numbers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Welsh cardinal converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Welsh"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "cym"

    def __init__(self, system: str = "decimal", gender: str = "masc", **kwargs) -> None:
        """Create a Welsh normalizer.

        Args:
            system: Canonical number system, ``decimal`` by default.
            gender: Canonical number gender, masculine by default.
            **kwargs: Options passed to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = WelshWordToDigitsNumberNormalizer(
            system=system, gender=gender
        )
        self.number_normalizer = WelshDigitsToWordsNumberNormalizer(
            system=system, gender=gender
        )

    def __call__(self, text: str) -> str:
        """Normalize a Welsh transcript.

        Args:
            text: Transcript text.

        Returns:
            Normalized text with recognized cardinal numbers canonicalized.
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
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(normalized, originals)
        )
