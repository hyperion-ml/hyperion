"""Text normalization for Norwegian transcripts."""

import re

from .norwegian_number_normalizer import (
    NorwegianDigitsToWordsNumberNormalizer,
    NorwegianWordToDigitsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class NorwegianTextNormalizer(BasicTextNormalizer):
    """Normalize Norwegian text and supported numeric expressions.

    Attributes:
        forward_number_normalizer: Parser accepting validated Bokmål and Nynorsk forms.
        number_normalizer: Norwegian numeric-expression normalizer.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return ["Norwegian Bokmål", "Norwegian Nynorsk"]

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return ["nob", "nno"]

    def __init__(
        self,
        dialect: str | None = None,
        currency_locale: str | None = None,
        **kwargs,
    ) -> None:
        """Initialize a Norwegian text normalizer.

        Args:
            dialect: ``bokmal``/``nob`` or ``nynorsk``/``nno``; defaults to
                Bokmål.
            currency_locale: Optional Norwegian language-country locale that
                resolves ``kr`` as NOK.
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = NorwegianWordToDigitsNumberNormalizer(dialect)
        self.number_normalizer = NorwegianDigitsToWordsNumberNormalizer(
            dialect, currency_locale=currency_locale
        )

    def __call__(self, text: str) -> str:
        """Normalize text and spell supported Norwegian numeric expressions.

        Args:
            text: Norwegian transcript.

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


class NobTextNormalizer(NorwegianTextNormalizer):
    """Normalize Norwegian Bokmål text and cardinal integers."""

    @staticmethod
    def language() -> str:
        """Return the language name supported by this normalizer."""
        return "Norwegian Bokmål"

    @staticmethod
    def language_alpha3() -> str:
        """Return the ISO 639-3 code supported by this normalizer."""
        return "nob"

    def __init__(self, currency_locale: str | None = None, **kwargs) -> None:
        """Initialize the Bokmål normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(dialect="bokmal", currency_locale=currency_locale, **kwargs)


class NnoTextNormalizer(NorwegianTextNormalizer):
    """Normalize Norwegian Nynorsk text and cardinal integers."""

    @staticmethod
    def language() -> str:
        """Return the language name supported by this normalizer."""
        return "Norwegian Nynorsk"

    @staticmethod
    def language_alpha3() -> str:
        """Return the ISO 639-3 code supported by this normalizer."""
        return "nno"

    def __init__(self, currency_locale: str | None = None, **kwargs) -> None:
        """Initialize the Nynorsk normalizer.

        Args:
            **kwargs: Options forwarded to :class:`BasicTextNormalizer`.
        """
        super().__init__(dialect="nynorsk", currency_locale=currency_locale, **kwargs)
