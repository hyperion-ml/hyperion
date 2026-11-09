"""Assamese text normalization with sourced cardinal expansion."""

import re

from .assamese_number_normalizer import (
    AssameseDigitsToWordsNumberNormalizer,
    AssameseWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class AssameseTextNormalizer(BasicTextNormalizer):
    """Normalize Assamese text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Assamese word-to-digit parser.
        number_normalizer: Assamese cardinal converter.
    """

    _unsupported_word_currency_pattern = re.compile(
        r"(?<!\w)(?:[+\-−]?\d+(?:[.,]\d+)?\s*(?:টকা|পইচা)|"
        r"(?:টকা|পইচা)\s*[+\-−]?\d+(?:[.,]\d+)?)(?!\w)"
    )

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Assamese"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "asm"

    def __init__(self, **kwargs) -> None:
        """Create an Assamese normalizer.

        Args:
            **kwargs: Options passed to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = AssameseWordToDigitsNumberNormalizer()
        self.number_normalizer = AssameseDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and expand supported cardinal integers.

        Args:
            text: Transcript text.

        Returns:
            Normalized transcript.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self.forward_number_normalizer(self._normalize_case(text))
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self.number_normalizer._is_supported_numeric_expression,
            additional_pattern=self._unsupported_word_currency_pattern,
        )
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.number_normalizer(protected)
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(normalized, originals)
        )
