"""Text normalization for Filipino/Tagalog transcripts."""

import re

from .tagalog_number_normalizer import (
    TagalogWordToDigitsNumberNormalizer,
    TagalogDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class TagalogTextNormalizer(BasicTextNormalizer):
    """Normalize Tagalog text and convert its supported numeric expressions.

    Attributes:
        forward_number_normalizer: Parser for supported native cardinals.
        number_normalizer: Tagalog cardinal and numeric-expression converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Tagalog"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "tgl"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = TagalogWordToDigitsNumberNormalizer()
        self.number_normalizer = TagalogDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported Tagalog numeric forms.

        Args:
            text: Tagalog transcript.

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
        text = self._normalize_unicode_text(protected, keep="'")
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
