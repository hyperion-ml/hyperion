"""Text normalization for Sanskrit transcripts."""

import re

from .sanskrit_number_normalizer import (
    SanskritDigitsToWordsNumberNormalizer,
    SanskritWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class SanskritTextNormalizer(BasicTextNormalizer):
    """Normalize Sanskrit text and explicitly listed cardinal numerals.

    Attributes:
        forward_number_normalizer: Parser for unambiguous listed Sanskrit cardinals.
        number_normalizer: Sanskrit cardinal number policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Sanskrit"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "san"

    def __init__(self, **kwargs) -> None:
        """Initialize the Sanskrit text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = SanskritWordToDigitsNumberNormalizer()
        self.number_normalizer = SanskritDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Sanskrit transcript.

        Args:
            text: Sanskrit transcript.

        Returns:
            Normalized transcript with explicitly supported numerals expanded.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            self._normalize_case(text),
            supported_pattern=self.number_normalizer._is_supported_numeric_expression,
            additional_pattern=self.number_normalizer._INR_CANDIDATE_PATTERN,
        )
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        restored = self.number_normalizer.restore_protected_numbers(text, originals)
        return self._split_text_chars(restored)
