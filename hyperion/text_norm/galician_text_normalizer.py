"""Text normalization for Galician transcripts."""

from .galician_number_normalizer import (
    GalicianDigitsToWordsNumberNormalizer,
    GalicianWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class GalicianTextNormalizer(BasicTextNormalizer):
    """Normalize Galician text and supported numeric expressions.

    Feminine forms inside recognized number phrases are converted to masculine
    canonical forms. Standalone ``unha`` and ``dúas`` are preserved.

    Attributes:
        number_normalizer: Galician digit-to-words normalizer for cardinals,
            decimals, signs, percentages, and supported euro amounts.
        forward_number_normalizer: Galician word-to-digits parser used to
            canonicalize validated variants before reverse rendering.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Galician"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "glg"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.number_normalizer = GalicianDigitsToWordsNumberNormalizer()
        self.forward_number_normalizer = GalicianWordToDigitsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize transcript text and verbalize supported numeric forms.

        Args:
            text: Galician transcript.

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
        text = self._normalize_unicode_text(protected)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(text, originals)
        )
