"""Text normalization for Swedish transcripts."""

from .swedish_number_normalizer import (
    SwedishDigitsToWordsNumberNormalizer,
    SwedishWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class SwedishTextNormalizer(BasicTextNormalizer):
    """Normalize Swedish text and supported numeric expressions.

    Numeric one forms are canonicalized to ``ett``. Standalone ``en`` is
    preserved because it can be an indefinite article.

    Attributes:
        forward_number_normalizer: Swedish word-to-digit parser.
        number_normalizer: Swedish numeric-expression normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Swedish"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "swe"

    def __init__(self, currency_locale: str | None = None, **kwargs) -> None:
        """Initialize the Swedish normalizer.

        Args:
            currency_locale: Optional Swedish language-country locale that
                resolves ``kr`` as SEK.
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = SwedishWordToDigitsNumberNormalizer()
        self.number_normalizer = SwedishDigitsToWordsNumberNormalizer(
            currency_locale=currency_locale
        )

    def __call__(self, text: str) -> str:
        """Normalize transcript text and spell supported Swedish numbers.

        Args:
            text: Swedish transcript.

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
