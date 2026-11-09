"""
Copyright 2025 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import re

import regex

from .english_number_normalizers import (
    EnglishWordToDigitsNumberNormalizer,
    EnglishDigitsToWordsNumberNormalizer,
)
from .spelling_normalizer import SpellingNormalizer
from .text_normalizer import BasicTextNormalizer


class EnglishTextNormalizer(BasicTextNormalizer):
    """
    This is a modified version of the Whisper text normalizer designed to enhance compatibility
    across various ASRs.

    Key features:

    1. Deterministic output for a fixed configuration. Apply the pipeline once;
        staged substitutions are not guaranteed to be idempotent.
    2. The original Whisper-tailored number normalization is replaced with one that is compatible with
        other ASR systems, mapping numerals into spelled-out numbers.
        See EnglishDigitsToWordsNumberNormalizer for details and limitations.
    3. Filler words are removed by default, similar to the original normalizer: ['hmm', 'uh', 'ah', 'eh'].
        This is for compatibility with ASRs trained to ignore these.
    4. Added normalization for some common words: okay -> ok, everyday -> every day etc.

    Attributes:
        remove_punctuation (bool): Inherited option to remove Unicode punctuation.
        remove_symbols (bool): Inherited option to remove Unicode symbols.
        remove_diacritics (bool): Inherited option to remove combining marks.
        unicode_normalization (str): Inherited Unicode form applied before
            English substitutions and number conversion.
        split_chars (bool): Inherited option to separate output into grapheme clusters.
        remove_map (str): Inherited Unicode categories removed by the base normalizer.
        replacers (dict): Regex substitutions for contractions, fillers, and common
            spelling variants.
        use_replacers (bool): Whether to apply the regex substitution dictionary.
        expand_contractions (bool): Whether to expand English contractions.
        expand_abbreviations (bool): Whether to expand titles and abbreviations.
        normalize_colloquialisms (bool): Whether to normalize colloquial forms.
        canonicalize_word_forms (bool): Whether to canonicalize common word forms.
        normalize_filler_spellings (bool): Whether to canonicalize filler spellings.
        standardize_numbers (EnglishWordToDigitsNumberNormalizer or None): Converts spoken
            number words into digits when enabled.
        standardize_numbers_rev (EnglishDigitsToWordsNumberNormalizer or None): Converts
            digits into spoken number words when enabled.
        standardize_spellings (SpellingNormalizer): Maps British spellings to the
            configured US spelling convention.
        remove_fillers_enabled (bool): Inherited switch for filler removal.
        fillers (tuple[str, ...]): English filler words removed after substitutions.

    """

    fillers: tuple[str, ...] = ("hmm", "uh", "ah", "eh")

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "English"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "eng"

    def __init__(
        self,
        standardize_numbers: bool = False,
        standardize_numbers_rev: bool = True,
        remove_fillers: bool = True,
        remove_punctuation: bool = True,
        remove_symbols: bool = True,
        remove_diacritics: bool = False,
        split_chars: bool = False,
        normalize_apostrophes: bool = True,
        lowercase: bool = True,
        remove_bracketed_content: bool = True,
        remove_parenthesized_content: bool = True,
        unicode_normalization: str = "NFKC",
        use_replacers: bool = True,
        expand_contractions: bool = True,
        expand_abbreviations: bool = True,
        normalize_colloquialisms: bool = True,
        canonicalize_word_forms: bool = True,
        normalize_filler_spellings: bool = True,
    ) -> None:
        """Initialize the English transcript normalization policy.

        Args:
            standardize_numbers: Convert spoken number words to digits. This is
                mutually exclusive with ``standardize_numbers_rev``.
            standardize_numbers_rev: Convert digits to spoken number words. Enabled
                by default and mutually exclusive with ``standardize_numbers``.
            remove_fillers: Remove normalized filler words such as ``uh`` and
                ``hmm``.
            remove_punctuation: Remove Unicode punctuation after number conversion,
                except punctuation belonging to numeric output.
            remove_symbols: Remove Unicode symbols after number conversion,
                except symbols belonging to numeric output.
            remove_diacritics: Remove combining marks from characters.
            split_chars: Separate the normalized output into grapheme clusters.
            normalize_apostrophes: Replace U+2019 with an ASCII apostrophe.
            lowercase: Convert transcript text to lowercase.
            remove_bracketed_content: Remove text in square or angle brackets.
            remove_parenthesized_content: Remove text in parentheses.
            unicode_normalization: Unicode form: ``none``, ``NFC``, ``NFKD``, or
                ``NFKC``; overridden by ``remove_diacritics``.
            use_replacers: Apply the regex substitution dictionary, including
                all replacement categories below. When false, it overrides
                the individual category options. Contraction spacing repair
                and the separate number, spelling, and filler policies still
                apply when disabled.
            expand_contractions: Expand forms such as ``can't`` to ``can not``.
                Defaults to true; ignored when ``use_replacers`` is false.
            expand_abbreviations: Expand titles such as ``Dr.`` and ``Mr.``.
                Defaults to true; ignored when ``use_replacers`` is false.
            normalize_colloquialisms: Normalize forms such as ``gonna`` and
                ``wanna``. Defaults to true; ignored when ``use_replacers`` is
                false.
            canonicalize_word_forms: Normalize forms such as ``okay`` and
                ``wi-fi``. Defaults to true; ignored when ``use_replacers`` is
                false.
            normalize_filler_spellings: Canonicalize spellings such as
                ``umm`` to ``hmm``. Defaults to true; ignored when
                ``use_replacers`` is false. Independent of ``remove_fillers``.

        Raises:
            ValueError: If both number conversion directions are enabled.
        """
        if standardize_numbers and standardize_numbers_rev:
            raise ValueError(
                "standardize_numbers and standardize_numbers_rev are mutually exclusive"
            )
        super().__init__(
            remove_punctuation=remove_punctuation,
            remove_symbols=remove_symbols,
            remove_diacritics=remove_diacritics,
            split_chars=split_chars,
            normalize_apostrophes=normalize_apostrophes,
            lowercase=lowercase,
            remove_bracketed_content=remove_bracketed_content,
            remove_parenthesized_content=remove_parenthesized_content,
            unicode_normalization=unicode_normalization,
            remove_fillers=remove_fillers,
        )
        self.use_replacers = use_replacers
        self.expand_contractions = expand_contractions
        self.expand_abbreviations = expand_abbreviations
        self.normalize_colloquialisms = normalize_colloquialisms
        self.canonicalize_word_forms = canonicalize_word_forms
        self.normalize_filler_spellings = normalize_filler_spellings
        self.replacers = {
            # common non verbal sounds are mapped to the similar ones
            r"\b(hm+)\b|\b(mhm)\b|\b(mm+)\b|\b(m+h)\b|\b(hm+)\b|\b(um+)\b|\b(uhm+)\b": (  # noqa e501
                "hmm"
            ),
            r"\b(a+h+)\b|\b(ha+)\b": "ah",
            r"\b(o+h+)\b|\b(h+o+)\b": "oh",
            r"\b(u+h+)\b|\b(h+u+)\b|\b(h+u+h+)\b": "uh",
            # common contractions
            r"\b(wi\sfi)\b": "wifi",
            r"\b(goin)\b": "going",
            r"\bwi-fi\b": "wifi",
            r"\bwon't\b": "will not",
            r"\bshan't\b": "shall not",
            r"\bhan't\b": "has not",
            r"\bcan't\b": "can not",
            r"\blet's\b": "let us",
            r"\bain't\b": "aint",
            r"\by'all\b": "you all",
            r"\bwanna\b": "want to",
            r"\bgotta\b": "got to",
            r"\bgonna\b": "going to",
            r"\bi'ma\b": "i am going to",
            r"\bimma\b": "i am going to",
            r"\bwoulda\b": "would have",
            r"\bcoulda\b": "could have",
            r"\bshoulda\b": "should have",
            r"\bma'am\b": "madam",
            r"\bokay\b": "ok",
            r"\bsetup\b": "set up",
            r"\beveryday\b": "every day",
            # contractions in titles/prefixes
            r"\bmr\b": "mister ",
            r"\bmrs\b": "missus ",
            r"\bst\b": "saint ",
            r"\bdr\b": "doctor ",
            r"\bprof\b": "professor ",
            r"\bcapt\b": "captain ",
            r"\bgov\b": "governor ",
            r"\bald\b": "alderman ",
            r"\bgen\b": "general ",
            r"\bsen\b": "senator ",
            r"\brep\b": "representative ",
            r"\bpres\b": "president ",
            r"\brev\b": "reverend ",
            r"\bhon\b": "honorable ",
            r"\basst\b": "assistant ",
            r"\bassoc\b": "associate ",
            r"\blt\b": "lieutenant ",
            r"\bcol\b": "colonel ",
            r"\bjr\b": "junior ",
            r"\bsr\b": "senior ",
            r"\besq\b": "esquire ",
            r"(?<=[A-Za-z])'d been\b": " had been",
            r"(?<=[A-Za-z])'s been\b": " has been",
            r"(?<=[A-Za-z])'d gone\b": " had gone",
            r"(?<=[A-Za-z])'s gone\b": " has gone",
            r"(?<=[A-Za-z])'d done\b": " had done",
            r"(?<=[A-Za-z])'s got\b": " has got",
            # general contractions
            r"(?<=[A-Za-z])n't\b": " not",
            r"(?<=[A-Za-z])'re\b": " are",
            r"\b(he|she|it|that|there|here|what|who|where|how|when)'s\b": r"\1 is",
            r"(?<=[A-Za-z])'d\b": " would",
            r"(?<=[A-Za-z])'ll\b": " will",
            r"(?<=[A-Za-z])'ve\b": " have",
            r"(?<=[A-Za-z])'m\b": " am",
            "ain't": "ain not",
        }
        self._replacer_policies = self._get_replacer_policies()
        if standardize_numbers:
            self.standardize_numbers = EnglishWordToDigitsNumberNormalizer()
        else:
            self.standardize_numbers = None

        if standardize_numbers_rev:
            self.standardize_numbers_rev = EnglishDigitsToWordsNumberNormalizer()
        else:
            self.standardize_numbers_rev = None

        self.standardize_spellings = SpellingNormalizer("bre_to_use")

    def __call__(self, text: str) -> str:
        """Normalize Unicode, English expressions, numbers, and output characters.

        Args:
            text: English transcript to normalize.

        Returns:
            Normalized transcript, preserving syntax within numeric output.
        """
        text = self._normalize_unicode(text)
        if (
            self.standardize_numbers is not None
            or self.standardize_numbers_rev is not None
        ):
            # Preserve explicit codes before they become the verbs try/rub.
            text = EnglishWordToDigitsNumberNormalizer.preserve_currency_codes_before_casefold(
                text
            )
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self._normalize_case(text)

        # remove words between brackets
        text = self._remove_bracketed_text(text)
        # remove words between parenthesis
        text = self._remove_parenthesized_text(text)
        text = self._normalize_contraction_spacing(text)

        if self.use_replacers:
            enabled_policies = {
                "expand_contractions": self.expand_contractions,
                "expand_abbreviations": self.expand_abbreviations,
                "normalize_colloquialisms": self.normalize_colloquialisms,
                "canonicalize_word_forms": self.canonicalize_word_forms,
                "normalize_filler_spellings": self.normalize_filler_spellings,
            }
            for pattern, replacement in self.replacers.items():
                policy = self._replacer_policies[pattern]
                if enabled_policies[policy]:
                    text = re.sub(pattern, replacement, text)

        text = regex.sub(
            r"\w+", lambda match: self.standardize_spellings(match.group()), text
        )
        text = self.remove_fillers(text)

        if self.standardize_numbers is not None:
            text = self.standardize_numbers(text)

        if self.standardize_numbers_rev is not None:
            text = self.standardize_numbers_rev(text)

        text = self._clean_text_preserving_numbers(text)
        text = self._normalize_whitespace(text)

        return self._split_text_chars(text)

    @staticmethod
    def _get_replacer_policies() -> dict[str, str]:
        """Map existing ordered regex rules to their independent policies."""
        categories = {
            "normalize_filler_spellings": (
                r"\b(hm+)\b|\b(mhm)\b|\b(mm+)\b|\b(m+h)\b|\b(hm+)\b|\b(um+)\b|\b(uhm+)\b",
                r"\b(a+h+)\b|\b(ha+)\b",
                r"\b(o+h+)\b|\b(h+o+)\b",
                r"\b(u+h+)\b|\b(h+u+)\b|\b(h+u+h+)\b",
            ),
            "expand_contractions": (
                r"\bwon't\b", r"\bshan't\b", r"\bhan't\b", r"\bcan't\b",
                r"\blet's\b", r"\bain't\b", r"\by'all\b", r"\bma'am\b",
                r"(?<=[A-Za-z])'d been\b", r"(?<=[A-Za-z])'s been\b",
                r"(?<=[A-Za-z])'d gone\b", r"(?<=[A-Za-z])'s gone\b",
                r"(?<=[A-Za-z])'d done\b", r"(?<=[A-Za-z])'s got\b",
                r"(?<=[A-Za-z])n't\b", r"(?<=[A-Za-z])'re\b",
                r"\b(he|she|it|that|there|here|what|who|where|how|when)'s\b",
                r"(?<=[A-Za-z])'d\b", r"(?<=[A-Za-z])'ll\b",
                r"(?<=[A-Za-z])'ve\b", r"(?<=[A-Za-z])'m\b", "ain't",
            ),
            "expand_abbreviations": tuple(
                rf"\b{word}\b"
                for word in (
                    "mr", "mrs", "st", "dr", "prof", "capt", "gov", "ald",
                    "gen", "sen", "rep", "pres", "rev", "hon", "asst", "assoc",
                    "lt", "col", "jr", "sr", "esq",
                )
            ),
            "normalize_colloquialisms": (
                r"\b(goin)\b", r"\bwanna\b", r"\bgotta\b", r"\bgonna\b",
                r"\bi'ma\b", r"\bimma\b", r"\bwoulda\b", r"\bcoulda\b",
                r"\bshoulda\b",
            ),
            "canonicalize_word_forms": (
                r"\b(wi\sfi)\b", r"\bwi-fi\b", r"\bokay\b", r"\bsetup\b",
                r"\beveryday\b",
            ),
        }
        return {
            pattern: category
            for category, patterns in categories.items()
            for pattern in patterns
        }

    @staticmethod
    def _normalize_contraction_spacing(text: str) -> str:
        """Join spaces around apostrophes in recognized English contractions.

        Apply after Unicode, apostrophe, case, and annotation normalization,
        before the contraction expansion rules. Only known stem/suffix pairs
        are joined. Quoted suffixes and whitespace across line breaks are left
        unchanged; ambiguous longer quoted phrases cannot always be identified.

        Args:
            text: English text using ASCII apostrophes.

        Returns:
            Text with forms such as ``I 'm``, ``we ' re``, and ``do n't`` joined,
            preserving case and spacing around ordinary quotations.
        """
        space = r"[ \t]"
        text = re.sub(
            rf"\b(do|does|did|is|are|was|were|have|has|had|could|should|would|"
            rf"must|need|dare|ca|wo|sha|ai){space}+n{space}*'{space}*t\b"
            rf"(?!{space}*')",
            r"\1n't",
            text,
            flags=re.IGNORECASE,
        )
        pairs = (
            ("i", "m|ma"),
            ("you|we|they", "re"),
            ("i|you|he|she|it|we|they|that|there|who|what", "ll|d"),
            ("i|you|we|they|could|should|would|might|must", "ve"),
            ("he|she|it|that|there|here|what|who|where|how|when|let", "s"),
            (
                "don|doesn|didn|isn|aren|wasn|weren|haven|hasn|hadn|can|won|"
                "shan|couldn|shouldn|wouldn|mustn|needn|daren|ain",
                "t",
            ),
            ("y", "all"),
            ("ma", "am"),
        )
        for stems, suffixes in pairs:
            text = re.sub(
                rf"\b({stems}){space}*'{space}*({suffixes})\b(?!{space}*')",
                r"\1'\2",
                text,
                flags=re.IGNORECASE,
            )
        return text

    def _clean_text_preserving_numbers(self, text: str) -> str:
        """Remove configured characters outside recognized numeric expressions.

        Args:
            text: Transcript after number conversion.

        Returns:
            Cleaned text with numeric punctuation and symbols preserved.
        """
        pieces = []
        start = 0
        for left, right in EnglishWordToDigitsNumberNormalizer.numeric_expression_spans(
            text
        ):
            pieces.append(self._remove_unicode_characters(text[start:left]))
            pieces.append(text[left:right])
            start = right
        pieces.append(self._remove_unicode_characters(text[start:]))
        return "".join(pieces)
