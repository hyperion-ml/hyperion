"""Yorùbá transcript normalization with validated cardinal expansion."""

import re

from .text_normalizer import BasicTextNormalizer
from .yoruba_number_normalizer import (
    YorubaWordToDigitsNumberNormalizer,
    YorubaDigitsToWordsNumberNormalizer,
)


class YorubaTextNormalizer(BasicTextNormalizer):
    """Normalize Yorùbá transcripts and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Parser for validated cardinal phrases.
        number_normalizer: Source-backed Standard Yorùbá cardinal converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Yoruba"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "yor"

    def __init__(self, **kwargs) -> None:
        """Initialize the normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = YorubaWordToDigitsNumberNormalizer()
        self.number_normalizer = YorubaDigitsToWordsNumberNormalizer()
        self.number_normalizer.canonicalize_aliases = False

    def __call__(self, text: str) -> str:
        """Normalize transcript text and expand supported cardinal values.

        Args:
            text: Yorùbá transcript.

        Returns:
            Normalized transcript with supported cardinal values spelled.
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
