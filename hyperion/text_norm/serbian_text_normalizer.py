"""Serbian text normalization with configurable number script."""

import re

from .serbian_number_normalizer import (
    SerbianDigitsToWordsNumberNormalizer,
    SerbianWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class SerbianTextNormalizer(BasicTextNormalizer):
    """Normalize Serbian text and expand cardinals in a configured script.

    Attributes:
        forward_number_normalizer: Paired language-specific word-to-digit parser.
        number_normalizer: Serbian cardinal converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Serbian"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "srp"

    def __init__(
        self,
        script: str = "cyrillic",
        currency_locale: str | None = None,
        **kwargs,
    ) -> None:
        """Create a Serbian normalizer.

        Args:
            script: Numeric output script, ``cyrillic`` by default.
            currency_locale: Serbian locale used to resolve the Bosnia and
                Herzegovina ``KM`` marker as BAM.
            **kwargs: Options passed to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = SerbianWordToDigitsNumberNormalizer(
            script=script
        )
        self.number_normalizer = SerbianDigitsToWordsNumberNormalizer(
            script=script, currency_locale=currency_locale
        )

    def __call__(self, text: str) -> str:
        """Normalize a Serbian transcript.

        Args:
            text: Transcript text.

        Returns:
            Normalized transcript with supported cardinal integers expanded.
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
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(normalized, originals)
        )
