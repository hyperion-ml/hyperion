"""Telugu text normalization with sourced cardinal expansion."""

import re

from .telugu_number_normalizer import (
    TeluguDigitsToWordsNumberNormalizer,
    TeluguWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class TeluguTextNormalizer(BasicTextNormalizer):
    """Normalize Telugu text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Telugu cardinal converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Telugu"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "tel"

    def __init__(self, **kwargs) -> None:
        """Create a Telugu normalizer.

        Args:
            **kwargs: Options passed to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = TeluguWordToDigitsNumberNormalizer()
        self.number_normalizer = TeluguDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and expand supported cardinal integers.

        Args:
            text: Transcript text.

        Returns:
            Normalized transcript.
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
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        normalized = self.number_normalizer.restore_protected_numbers(
            normalized, originals
        )
        return self._split_text_chars(normalized)
