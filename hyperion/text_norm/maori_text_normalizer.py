"""Text normalization for te reo Māori transcripts."""

import re

from .maori_number_normalizer import (
    MaoriDigitsToWordsNumberNormalizer,
    MaoriWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class MaoriTextNormalizer(BasicTextNormalizer):
    """Normalize Māori text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Māori numeric expression normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Māori"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "mri"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = MaoriWordToDigitsNumberNormalizer()
        self.number_normalizer = MaoriDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported cardinal integers.

        Args:
            text: Māori transcript.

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
        # Keep a Māori scale word attached to its explicit currency code before
        # the forward parser can interpret ``miriona`` as a standalone value.
        protected = self.number_normalizer._replace_scaled_currency_amounts(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
