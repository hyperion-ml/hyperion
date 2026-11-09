"""Text normalization for Arabic transcripts."""

import re

from .arabic_number_normalizer import (
    ArabicDigitsToWordsNumberNormalizer,
    ArabicWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class ArabicTextNormalizer(BasicTextNormalizer):
    """Normalize Arabic text and supported MSA cardinal integers.

    Attributes:
        forward_number_normalizer: MSA word-to-digit parser.
        number_normalizer: MSA cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Arabic"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "ara"

    def __init__(self, dialect: str = "msa", **kwargs) -> None:
        """Initialize an Arabic normalizer.

        Args:
            dialect: Explicit supported number-word dialect. Only MSA is
                currently validated; other values raise ``NotImplementedError``.
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = ArabicWordToDigitsNumberNormalizer(dialect)
        self.number_normalizer = ArabicDigitsToWordsNumberNormalizer(
            dialect, canonicalize_number_words=False
        )

    def __call__(self, text: str) -> str:
        """Normalize transcript text and supported cardinal integers.

        Args:
            text: Arabic transcript.

        Returns:
            Normalized transcript.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self.forward_number_normalizer(self._normalize_case(text))
        protected, originals = self.number_normalizer.protect_unsupported_numbers(text)
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
