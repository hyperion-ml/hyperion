"""Eastern Armenian text normalization with cardinal expansion."""

import re

from .armenian_number_normalizer import (
    ArmenianWordToDigitsNumberNormalizer,
    ArmenianDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class ArmenianTextNormalizer(BasicTextNormalizer):
    """Normalize Eastern Armenian text and supported cardinal integers.

    Attributes:
        forward_number_normalizer: Parser for supported Armenian cardinals.
        number_normalizer: Eastern Armenian cardinal converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Armenian"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "hye"

    def __init__(self, **kwargs) -> None:
        """Create the Eastern Armenian normalizer.

        Args:
            **kwargs: Options passed to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = ArmenianWordToDigitsNumberNormalizer()
        self.number_normalizer = ArmenianDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize Armenian transcript text.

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
