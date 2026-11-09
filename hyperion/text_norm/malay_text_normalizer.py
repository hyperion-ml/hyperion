"""Text normalization for Malay transcripts."""

from .malay_number_normalizer import (
    MalayDigitsToWordsNumberNormalizer,
    MalayWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class MalayTextNormalizer(BasicTextNormalizer):
    """Normalize Malay transcript text, cardinals, and numeric expressions.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Malay cardinal and ringgit amount normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Malay"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "msa"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = MalayWordToDigitsNumberNormalizer()
        self.number_normalizer = MalayDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self._normalize_case(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(text)
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        text = self.number_normalizer.restore_protected_numbers(text, originals)
        return self._split_text_chars(text)
