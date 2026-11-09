"""Text normalization for Bulgarian transcripts."""

import re

from .bulgarian_number_normalizer import (
    BulgarianWordToDigitsNumberNormalizer,
    BulgarianDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class BulgarianTextNormalizer(BasicTextNormalizer):
    """Normalize Bulgarian text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Parser for validated Bulgarian cardinal variants.
        number_normalizer: Bulgarian cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Bulgarian"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "bul"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = BulgarianWordToDigitsNumberNormalizer()
        self.number_normalizer = BulgarianDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported cardinal integers.

        Args:
            text: Bulgarian transcript.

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
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
