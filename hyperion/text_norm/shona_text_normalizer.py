"""Shona text normalization with sourced cardinal expansion."""

from .shona_number_normalizer import (
    ShonaWordToDigitsNumberNormalizer,
    ShonaDigitsToWordsNumberNormalizer,
)
from .text_normalizer import BasicTextNormalizer


class ShonaTextNormalizer(BasicTextNormalizer):
    """Normalize Shona text and supported cardinal integers.

    Attributes:
        number_normalizer: Shona cardinal converter.
    """

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "Shona"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "sna"

    def __init__(self, **kwargs) -> None:
        """Create the Shona normalizer.

        Args:
            **kwargs: Options passed to :class:`BasicTextNormalizer`.
        """
        super().__init__(**kwargs)
        self.forward_number_normalizer = ShonaWordToDigitsNumberNormalizer()
        self.number_normalizer = ShonaDigitsToWordsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Normalize a Shona transcript.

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
        # Parse only validated Shona cardinal constructions, then render the
        # resulting values through the attested-first canonical vocabulary.
        # This makes accepted aliases consistent with digit input for WER,
        # while the parser's context checks preserve ambiguous ordinary words.
        protected = self.forward_number_normalizer(protected)
        protected = self.number_normalizer(protected)
        normalized = self._normalize_unicode_text(protected)
        normalized = self._normalize_whitespace(normalized)
        return self._split_text_chars(
            self.number_normalizer.restore_protected_numbers(normalized, originals)
        )
