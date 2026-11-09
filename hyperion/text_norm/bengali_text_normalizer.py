"""Bengali text normalization with sourced numeric-expression expansion."""

import re

from .bengali_number_normalizer import (
    BengaliDigitsToWordsNumberNormalizer,
    BengaliWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class BengaliTextNormalizer(BasicTextNormalizer):
    """Normalize Bengali text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Parser for supported Bengali cardinal forms.
        number_normalizer: Bengali cardinal converter.
        currency_locale: Optional Bengali country context; explicit symbols
            always retain their specific currency meaning.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Bangla"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "ben"

    def __init__(self, currency_locale: str | None = None, **kwargs) -> None:
        """Create a Bengali normalizer.

        Args:
            **kwargs: Options passed to :class:`BasicTextNormalizer`.
            currency_locale: Optional ``ben-BD`` or ``ben-IN`` context. The
                symbol ``৳`` always identifies BDT, and ``₹`` always identifies
                INR, regardless of locale.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = BengaliWordToDigitsNumberNormalizer(
            currency_locale=currency_locale
        )
        self.number_normalizer = BengaliDigitsToWordsNumberNormalizer(
            currency_locale=currency_locale
        )

    def __call__(self, text: str) -> str:
        """Normalize transcript text.

        Args:
            text: Transcript text.

        Returns:
            Normalized transcript with supported integers expanded.
        """
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        protected, originals = self.number_normalizer.protect_unsupported_numbers(
            self._normalize_case(text),
            supported_pattern=self.number_normalizer._is_supported_numeric_expression,
        )
        protected = self._remove_bracketed_text(protected)
        protected = self._remove_parenthesized_text(protected)
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(normalized, originals)
        )
