"""Icelandic text normalization with sourced cardinal expansion."""

from .icelandic_number_normalizer import (
    IcelandicDigitsToWordsNumberNormalizer,
    IcelandicWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class IcelandicTextNormalizer(BasicTextNormalizer):
    """Normalize Icelandic text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Icelandic cardinal, decimal, sign, and percent converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Icelandic"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "isl"

    def __init__(self, **kwargs) -> None:
        """Create an Icelandic normalizer.

        Args:
            **kwargs: Options passed to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = IcelandicWordToDigitsNumberNormalizer()
        self.number_normalizer = IcelandicDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text.

        Args:
            text: Transcript text.

        Returns:
            Normalized transcript with supported numeric expressions expanded.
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
