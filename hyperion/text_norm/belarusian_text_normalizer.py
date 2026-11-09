"""Text normalization for Belarusian transcripts."""

import re

from .belarusian_number_normalizer import (
    BelarusianWordToDigitsNumberNormalizer,
    BelarusianDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class BelarusianTextNormalizer(BasicTextNormalizer):
    """Normalize Belarusian text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Belarusian cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Belarusian"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "bel"

    def __init__(self, gender: str = "masculine", **kwargs) -> None:
        """Initialize the text normalizer.

        Args:
            gender: Canonical gender for standalone one/two forms.
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = BelarusianWordToDigitsNumberNormalizer(
            gender=gender
        )
        self.number_normalizer = BelarusianDigitsToWordsNumberNormalizer(gender=gender)

    def __call__(self, text: str) -> str:
        """Normalize Belarusian text and expand supported cardinal integers.

        Args:
            text: Transcript text.

        Returns:
            Normalized transcript.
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
