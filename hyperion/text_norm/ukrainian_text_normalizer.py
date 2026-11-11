"""Text normalization for Ukrainian transcripts."""

import re

from .text_normalizer import BasicTextNormalizer
from .ukrainian_number_normalizer import (
    UkrainianDigitsToWordsNumberNormalizer,
    UkrainianWordToDigitsNumberNormalizer,
)


class UkrainianTextNormalizer(BasicTextNormalizer):
    """Normalize Ukrainian text and supported nominative cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Ukrainian cardinal integer normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Ukrainian"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "ukr"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = UkrainianWordToDigitsNumberNormalizer()
        self.number_normalizer = UkrainianDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported cardinal integers.

        Args:
            text: Ukrainian transcript.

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
        # ASCII apostrophes are punctuation in the legacy WER form and are
        # omitted without separating the letters. U+02BC is a modifier letter
        # used as the Ukrainian orthographic apostrophe, so preserve it.
        protected = protected.replace("'", "")
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
