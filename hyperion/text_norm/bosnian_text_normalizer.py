"""Text normalization for Bosnian transcripts."""

import re

from .bosnian_number_normalizer import (
    BosnianWordToDigitsNumberNormalizer,
    BosnianDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class BosnianTextNormalizer(BasicTextNormalizer):
    """Normalize Bosnian text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Parser for supported Bosnian cardinal expressions.
        number_normalizer: Bosnian cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Bosnian"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "bos"

    def __init__(self, **kwargs) -> None:
        """Initialize the Bosnian text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = BosnianWordToDigitsNumberNormalizer()
        self.number_normalizer = BosnianDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and supported cardinal integers.

        Args:
            text: Bosnian transcript.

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
