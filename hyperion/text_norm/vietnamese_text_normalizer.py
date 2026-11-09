"""Text normalization for Vietnamese transcripts."""

import re

from .text_normalizer import BasicTextNormalizer
from .vietnamese_number_normalizer import (
    VietnameseDigitsToWordsNumberNormalizer,
    VietnameseWordToDigitsNumberNormalizer,
)


class VietnameseTextNormalizer(BasicTextNormalizer):
    """Normalize Vietnamese text, cardinal integers, and whole VND amounts.

    Attributes:
        forward_number_normalizer: Parser accepting supported regional inputs.
        number_normalizer: Regional Vietnamese canonical-output policy.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Vietnamese"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "vie"

    def __init__(self, dialect: str | None = None, **kwargs) -> None:
        """Initialize the Vietnamese text normalizer.

        Args:
            dialect: ``north``, ``south``, ``central``, or a corresponding
                regional name. Missing values select Northern forms.
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = VietnameseWordToDigitsNumberNormalizer(dialect)
        self.number_normalizer = VietnameseDigitsToWordsNumberNormalizer(dialect)

    def __call__(self, text: str) -> str:
        """Normalize text and spell supported cardinal integers.

        Args:
            text: Vietnamese transcript.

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
        # Recognize number expressions in any supported regional input form,
        # then render them in the explicitly configured canonical dialect.
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
