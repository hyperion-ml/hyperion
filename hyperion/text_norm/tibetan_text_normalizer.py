"""Text normalization for Tibetan transcripts."""

import re

from .text_normalizer import BasicTextNormalizer
from .tibetan_number_normalizer import (
    TibetanDigitsToWordsNumberNormalizer,
    TibetanWordToDigitsNumberNormalizer,
)


class TibetanTextNormalizer(BasicTextNormalizer):
    """Normalize Tibetan text and explicitly listed cardinal numerals.

    Attributes:
        forward_number_normalizer: Parser for explicitly supported Tibetan cardinals.
        number_normalizer: Tibetan cardinal number policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Tibetan"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "bod"

    def __init__(self, **kwargs) -> None:
        """Initialize the Tibetan text normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = TibetanWordToDigitsNumberNormalizer()
        self.number_normalizer = TibetanDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Tibetan transcript.

        Args:
            text: Tibetan transcript.

        Returns:
            Normalized transcript with explicitly supported numerals expanded.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            self._normalize_case(text),
            supported_pattern=lambda token: self.number_normalizer(token) != token,
        )
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        # Tsheg (U+0F0B) separates Tibetan syllables and is part of ordinary
        # orthography, so keep it even when general punctuation removal is on.
        text = self._normalize_unicode_text(protected, keep="་")
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
