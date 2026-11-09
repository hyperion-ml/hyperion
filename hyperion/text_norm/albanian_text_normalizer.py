"""Text normalization for Albanian transcripts."""

import re

from .albanian_number_normalizer import (
    AlbanianDigitsToWordsNumberNormalizer,
    AlbanianWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class AlbanianTextNormalizer(BasicTextNormalizer):
    """Normalize Albanian text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Albanian word-to-digit parser.
        number_normalizer: Albanian cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Albanian"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "sqi"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = AlbanianWordToDigitsNumberNormalizer()
        self.number_normalizer = AlbanianDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported cardinal integers.

        Args:
            text: Albanian transcript.

        Returns:
            Normalized transcript.
        """
        # Interpret uppercase ALL amounts and shield unsupported marked values
        # before case folding, which would erase the code's casing distinction.
        text, early_protected = self.number_normalizer.protect_unsupported_numbers(text)
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self.forward_number_normalizer(self._normalize_case(text))
        protected, originals = self.number_normalizer.protect_unsupported_numbers(text)
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        text = self.number_normalizer.restore_protected_numbers(text, originals)
        text = self.number_normalizer.restore_protected_numbers(text, early_protected)
        return self._split_text_chars(text)
