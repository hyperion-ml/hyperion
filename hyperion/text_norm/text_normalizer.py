"""
Copyright 2025 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import re
import unicodedata

import regex

# non-ASCII letters that are not separated by "NFKD" normalization
ADDITIONAL_DIACRITICS = {
    "œ": "oe",
    "Œ": "OE",
    "ø": "o",
    "Ø": "O",
    "æ": "ae",
    "Æ": "AE",
    "ß": "ss",
    "ẞ": "SS",
    "đ": "d",
    "Đ": "D",
    "ð": "d",
    "Ð": "D",
    "þ": "th",
    "Þ": "TH",
    "ł": "l",
    "Ł": "L",
}


class BasicTextNormalizer:
    """
    A configurable text normalization class for Unicode text.

    This class supports:
    - Configurable Unicode normalization (none/NFC/NFKD/NFKC)
    - Removal of punctuation, symbols, and diacritics
    - Optional bracket/parenthesis content stripping
    - Optional whole-token filler removal
    - Optional grapheme-based character splitting

    Attributes:
        remove_punctuation (bool): Whether to remove punctuation characters.
        remove_symbols (bool): Whether to remove symbol characters.
        remove_diacritics (bool): Whether to remove diacritical marks.
        split_chars (bool): Whether to split characters into grapheme clusters.
        normalize_apostrophes (bool): Whether to map U+2019 to ASCII apostrophe.
        lowercase (bool): Whether to convert text to lowercase.
        remove_bracketed_content (bool): Whether to remove text in ``[]`` or ``<>``.
        remove_parenthesized_content (bool): Whether to remove text in ``()``.
        unicode_normalization (str): Unicode form to apply unless diacritics are
            removed, in which case NFKD is used.
        remove_map (str): Internal map of Unicode categories to remove.
        remove_fillers_enabled (bool): Whether filler removal is enabled.
        fillers (tuple[str, ...]): Shared fallback filler tokens, overridable by
            language-specific normalizers; not a universal linguistic inventory.
    """

    fillers: tuple[str, ...] = ("hmm", "uh")

    def __init__(
        self,
        remove_punctuation: bool = True,
        remove_symbols: bool = True,
        remove_diacritics: bool = False,
        split_chars: bool = False,
        normalize_apostrophes: bool = True,
        lowercase: bool = True,
        remove_bracketed_content: bool = True,
        remove_parenthesized_content: bool = True,
        unicode_normalization: str = "NFKC",
        remove_fillers: bool = False,
    ) -> None:
        """
        Initialize the BasicTextNormalizer.

        Args:
            remove_punctuation (bool): If True, remove punctuation.
            remove_symbols (bool): If True, remove symbols.
            remove_diacritics (bool): Remove nonspacing marks (Unicode ``Mn``)
                after NFKD and apply the additional Latin-letter mappings.
            split_chars (bool): If True, split text into Unicode grapheme clusters.
            normalize_apostrophes (bool): If True, replace U+2019 with ASCII apostrophe.
            lowercase (bool): If True, convert text to lowercase.
            remove_bracketed_content (bool): Remove balanced square- or
                angle-bracketed annotations.
            remove_parenthesized_content (bool): Remove balanced parenthesized
                annotations, including nested parentheses.
            unicode_normalization (str): Unicode form: ``none``, ``NFC``, ``NFKD``,
                or ``NFKC``. Ignored when ``remove_diacritics`` is True, which uses
                ``NFKD``.
            remove_fillers (bool): Remove whole tokens from ``fillers``.
                Disabled by default because filler forms depend on language.
        """
        self.remove_punctuation = remove_punctuation
        self.remove_symbols = remove_symbols
        self.remove_diacritics = remove_diacritics
        self.split_chars = split_chars
        self.normalize_apostrophes = normalize_apostrophes
        self.lowercase = lowercase
        self.remove_bracketed_content = remove_bracketed_content
        self.remove_parenthesized_content = remove_parenthesized_content
        self.remove_fillers_enabled = remove_fillers
        allowed_normalizations = {"none", "NFC", "NFKD", "NFKC"}
        if unicode_normalization not in allowed_normalizations:
            raise ValueError(
                "unicode_normalization must be one of 'none', 'NFC', 'NFKD', or 'NFKC'"
            )
        self.unicode_normalization = unicode_normalization
        self.remove_map = ""
        if self.remove_diacritics:
            self.remove_map += "M"
        if self.remove_symbols:
            self.remove_map += "S"
        if self.remove_punctuation:
            self.remove_map += "P"

    @staticmethod
    def language() -> str | list[str]:
        """Return language metadata for a concrete normalizer class."""
        raise NotImplementedError(
            "BasicTextNormalizer is language-agnostic and has no language metadata"
        )

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return ISO 639-3 metadata for a concrete normalizer class."""
        raise NotImplementedError(
            "BasicTextNormalizer is language-agnostic and has no language metadata"
        )

    @staticmethod
    def _normalize_apostrophes(text: str) -> str:
        """Replace the typographic right apostrophe with ASCII apostrophe.

        Args:
            text: Text to normalize.

        Returns:
            Text with U+2019 replaced by ASCII apostrophe.
        """
        return text.replace("\u2019", "'")

    def _normalize_case(self, text: str) -> str:
        """Apply the configured case normalization to text."""
        return text.lower() if self.lowercase else text

    def remove_fillers(self, text: str) -> str:
        """Remove configured filler tokens when enabled.

        Args:
            text: Text in which to remove whole filler tokens. Matching ignores
                case and treats each filler as literal text.

        Returns:
            Text with matched fillers replaced by spaces; surrounding words
            retain their spelling and case.
        """
        if not self.remove_fillers_enabled or not self.fillers:
            return text
        alternatives = "|".join(re.escape(word) for word in self.fillers if word)
        if not alternatives:
            return text
        return regex.sub(
            rf"(?<!\w)(?:{alternatives})(?!\w)", " ", text, flags=regex.IGNORECASE
        )

    def _remove_bracketed_text(self, text: str) -> str:
        """Remove angle- or square-bracketed content when configured."""
        if self.remove_bracketed_content:
            text = self._remove_delimited_text(text, {"[": "]", "<": ">"})
        return text

    def _remove_parenthesized_text(self, text: str) -> str:
        """Remove parenthesized content when configured."""
        if self.remove_parenthesized_content:
            text = self._remove_delimited_text(text, {"(": ")"})
        return text

    @staticmethod
    def _remove_delimited_text(text: str, delimiters: dict[str, str]) -> str:
        """Replace balanced, possibly nested annotations with spaces.

        Args:
            text: Text containing annotations.
            delimiters: Opening delimiters mapped to matching closing delimiters.

        Returns:
            Text with complete annotations replaced by spaces. Unmatched or
            mismatched delimiters are preserved for subsequent cleanup.
        """
        pieces = []
        stack = []
        closers = set(delimiters.values())
        last = start = 0
        for index, char in enumerate(text):
            if char in delimiters:
                if not stack:
                    start = index
                stack.append(delimiters[char])
            elif char in closers and stack:
                if char != stack[-1]:
                    stack.clear()
                    continue
                stack.pop()
                if not stack:
                    pieces.extend((text[last:start], " "))
                    last = index + 1
        pieces.append(text[last:])
        return "".join(pieces)

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """Trim edge spaces and tabs, then collapse whitespace runs.

        Args:
            text: Text whose whitespace should be normalized.

        Returns:
            Text with edge spaces and tabs removed and whitespace runs collapsed.
        """
        return re.sub(r"\s+", " ", text).strip()

    def _normalize_unicode(self, text: str) -> str:
        """Apply the Unicode form without removing any characters.

        Args:
            text: Text to normalize.

        Returns:
            Text in the configured form, or NFKD when removing diacritics.
        """
        normalization = "NFKD" if self.remove_diacritics else self.unicode_normalization
        return (
            text
            if normalization == "none"
            else unicodedata.normalize(normalization, text)
        )

    def _remove_unicode_characters(self, text: str, keep: str = "") -> str:
        """Apply character removal to text already normalized as Unicode.

        Args:
            text: Unicode-normalized text, including decomposed marks when
                diacritic removal is enabled.
            keep: Characters exempt from removal.

        Returns:
            Text with configured marks removed and punctuation or symbols
            replaced by spaces.
        """
        if self.remove_diacritics:
            text = "".join(
                c if c in keep else ADDITIONAL_DIACRITICS.get(c, c)
                for c in text
                if c in keep or unicodedata.category(c) != "Mn"
            )
        return "".join(
            (
                c
                if c in keep
                else (
                    " "
                    if unicodedata.category(c)[0]
                    in (
                        self.remove_map.replace("M", "")
                        if self.remove_diacritics
                        else self.remove_map
                    )
                    else c
                )
            )
            for c in text
        )

    def _normalize_unicode_text(self, text: str, keep: str = "") -> str:
        """Normalize Unicode and apply configured filler and character removal.

        Args:
            text: Input text to normalize.
            keep: Characters exempt from removal.

        Returns:
            Unicode-normalized and cleaned text.
        """
        text = self._normalize_unicode(text)
        text = self.remove_fillers(text)
        return self._remove_unicode_characters(text, keep)

    def _split_text_chars(self, text: str) -> str:
        """Split non-whitespace runs into grapheme clusters when requested.

        Args:
            text: Normalized text.

        Returns:
            Text with grapheme clusters separated by spaces when
            ``split_chars`` is enabled; otherwise the input text.
        """
        if not self.split_chars:
            return text

        text = self._normalize_whitespace(text).strip()
        return regex.sub(
            r"\S+",
            lambda match: " ".join(regex.findall(r"\X", match.group(), regex.U)),
            text,
        )

    def __call__(self, text: str) -> str:
        """
        Apply normalization pipeline to a string.

        This includes:
        - Unicode form normalization
        - Lowercasing
        - Replacing unicode apostrophes
        - Optionally removing bracketed/parenthesized content
        - Filler removal and Unicode category-based cleaning
        - Whitespace normalization
        - Optional character splitting

        Args:
            text (str): Input string.

        Returns:
            str: Normalized string.
        """
        text = self._normalize_unicode(text)
        text = self._normalize_case(text)
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self._remove_bracketed_text(text)
        text = self._remove_parenthesized_text(text)
        text = self.remove_fillers(text)
        text = self._normalize_case(self._remove_unicode_characters(text))
        text = self._normalize_whitespace(text)

        return self._split_text_chars(text)
