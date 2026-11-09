"""Uzbek text normalizer with configurable Latin/Cyrillic number output."""

from .text_normalizer import BasicTextNormalizer
from .uzbek_number_normalizer import (
    UzbekWordToDigitsNumberNormalizer,
    UzbekDigitsToWordsNumberNormalizer,
)


class UzbekTextNormalizer(BasicTextNormalizer):
    """Normalize Uzbek text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Uzbek cardinal normalizer configured for one script.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Uzbek"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "uzb"

    def __init__(self, script: str = "latin", **kwargs) -> None:
        super().__init__(**kwargs)
        self.forward_number_normalizer = UzbekWordToDigitsNumberNormalizer(
            script=script
        )
        self.number_normalizer = UzbekDigitsToWordsNumberNormalizer(script=script)

    def __call__(self, text: str) -> str:
        """Normalize Uzbek text.

        Args:
            text: Transcript text in Latin or Cyrillic script.

        Returns:
            Text with supported numbers emitted in the configured script.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text, originals = self.number_normalizer.protect_unsupported_numbers(
            self._normalize_case(text)
        )
        text = self.forward_number_normalizer(text)
        text = self.number_normalizer(text)
        text = super().__call__(text)
        text = self.number_normalizer.restore_protected_numbers(text, originals)
        text = self._normalize_whitespace(text)
        return self._split_text_chars(text)
