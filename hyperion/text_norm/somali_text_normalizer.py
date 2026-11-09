"""Text normalization for Somali transcripts."""

import re

from .somali_number_normalizer import (
    SomaliDigitsToWordsNumberNormalizer,
    SomaliWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class SomaliTextNormalizer(BasicTextNormalizer):
    """Normalize Somali text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Parser for supported Somali cardinal forms.
        number_normalizer: Somali cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Somali"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "som"

    def __init__(self, **kwargs) -> None:
        """Initialize the Somali text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = SomaliWordToDigitsNumberNormalizer()
        self.number_normalizer = SomaliDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and supported cardinal integers.

        Args:
            text: Somali transcript.

        Returns:
            Normalized transcript.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            self._normalize_case(text),
            supported_pattern=self.number_normalizer._is_supported_expression,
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
