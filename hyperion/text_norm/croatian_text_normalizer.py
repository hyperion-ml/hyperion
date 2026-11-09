"""Croatian text normalizer with sourced numeric-expression expansion."""

from .croatian_number_normalizer import (
    CroatianDigitsToWordsNumberNormalizer,
    CroatianWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class CroatianTextNormalizer:
    """Normalize Croatian text and supported numeric expressions.

    Attributes:
        language: Human-readable Croatian language name.
        language_alpha3: ISO 639-3 alpha-3 code for Croatian.
        number_normalizer: Croatian digits-to-words number normalizer.
        forward_number_normalizer: Parser for supported Croatian cardinals.
        text_normalizer: Unicode and punctuation normalizer.
    """

    def __init__(self, **kwargs):
        self.forward_number_normalizer = CroatianWordToDigitsNumberNormalizer()
        self.number_normalizer = CroatianDigitsToWordsNumberNormalizer()
        self.text_normalizer = BasicTextNormalizer(**kwargs)

    @staticmethod
    def language() -> str:
        """Return the human-readable language name for Croatian."""
        return "Croatian"

    @staticmethod
    def language_alpha3() -> str:
        """Return the ISO 639-3 alpha-3 code for Croatian."""
        return "hrv"

    def __call__(self, text: str) -> str:
        """Normalize a Croatian transcript.

        Args:
            text: Transcript text.

        Returns:
            Normalized lowercase text.
        """
        if self.text_normalizer.normalize_apostrophes:
            text = self.text_normalizer._normalize_apostrophes(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            self.text_normalizer._normalize_case(text)
        )
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        text = self.number_normalizer.restore_protected_numbers(
            self.text_normalizer(protected), originals
        )
        text = self.text_normalizer._normalize_whitespace(text)
        return self.text_normalizer._split_text_chars(text)
