"""
Copyright 2025 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import json
import re
from collections.abc import Mapping
from html.parser import HTMLParser
from typing import TYPE_CHECKING

import regex

from .english_number_normalizers import (
    EnglishDigitsToWordsNumberNormalizer,
    EnglishWordToDigitsNumberNormalizer,
)
from .normalization_diagnostics import record_event
from .spelling_normalizer import SpellingNormalizer
from .text_normalizer import BasicTextNormalizer

if TYPE_CHECKING:
    from jsonargparse import ArgumentParser

_CONSERVATIVE_CONTRACTION_RULES = {
    # Do not expand arbitrary letter+suffix sequences (for example,
    # "John're"). Restrict each suffix to standard contraction stems.
    r"\bwon't\b": (r"\bwon't\b", "will not"),
    r"\bshan't\b": (r"\bshan't\b", "shall not"),
    r"\bcan't\b": (r"\bcan't\b", "can not"),
    r"\blet's\b": (r"\blet's\b", "let us"),
    r"\by'all\b": (r"\by'all\b", "you all"),
    r"(?<=[A-Za-z])'d been\b": (
        r"\b(i|you|he|she|it|we|they|that|there|who|what)'d been\b",
        r"\1 had been",
    ),
    r"(?<=[A-Za-z])'s been\b": (
        r"\b(i|you|he|she|it|we|they|that|there|who|what)'s been\b",
        r"\1 has been",
    ),
    r"(?<=[A-Za-z])'d gone\b": (
        r"\b(i|you|he|she|it|we|they|that|there|who|what)'d gone\b",
        r"\1 had gone",
    ),
    r"(?<=[A-Za-z])'d done\b": (
        r"\b(i|you|he|she|it|we|they|that|there|who|what)'d done\b",
        r"\1 had done",
    ),
    r"(?<=[A-Za-z])n't\b": (
        r"\b(do|does|did|is|are|was|were|have|has|had|could|should|would|must|need|dare|ca|wo|sha)n't\b",
        r"\1 not",
    ),
    r"(?<=[A-Za-z])'re\b": (
        r"\b(you|we|they|who|what|there|where|how)'re\b",
        r"\1 are",
    ),
    r"(?<=[A-Za-z])'ll\b": (
        r"\b(i|you|he|she|it|we|they|that|there|who|what)'ll\b",
        r"\1 will",
    ),
    r"(?<=[A-Za-z])'ve\b": (
        r"\b(i|you|we|they|could|should|would|might|must)'ve\b",
        r"\1 have",
    ),
    r"(?<=[A-Za-z])'m\b": (r"\b(i)'m\b", r"\1 am"),
}
_CONSERVATIVE_ABBREVIATION_RULES = {
    r"\bmr\b": r"\bmr\.(?=\s+[^\W\d_][^\W\d_'-]*\b)",
    r"\bmrs\b": r"\bmrs\.(?=\s+[^\W\d_][^\W\d_'-]*\b)",
}


class _MarkupDetector(HTMLParser):
    """Detect markup tokens without loading external entities or resources."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.detected = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.detected = True

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.detected = True

    def handle_endtag(self, tag: str) -> None:
        self.detected = True

    def handle_comment(self, data: str) -> None:
        self.detected = True

    def handle_decl(self, decl: str) -> None:
        self.detected = True

    def handle_pi(self, data: str) -> None:
        """Recognize XML processing instructions as markup."""
        self.detected = True


_MARKUP_POLICIES = ("plain", "preserve", "reject")
_WHITESPACE_POLICIES = ("collapse", "preserve_lines", "preserve_paragraphs")
_INVISIBLE_CHARACTER_POLICIES = ("preserve", "normalize", "remove")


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
        preserve_punctuation (str): Inherited literal punctuation allowlist.
        preserve_symbols (str): Inherited literal symbol allowlist.
        annotation_replacements (dict[str, str] | None): Inherited dataset
            annotation mapping, protected from English and numeric processing.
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
        normalize_spellings (bool): Whether to convert British spelling to US spelling.
        contraction_expansion_mode (str): ``legacy`` or ``conservative`` contraction rules.
        abbreviation_expansion_mode (str): ``legacy`` or ``conservative`` abbreviation rules.
        standardize_numbers_words_to_digits (bool): Convert number words to
            digits when enabled.
        standardize_numbers_digits_to_words (bool): Convert digits to number
            words when enabled.
        word_to_digits_number_normalizer (EnglishWordToDigitsNumberNormalizer or None):
            Configured English parser, when enabled.
        digits_to_words_number_normalizer (EnglishDigitsToWordsNumberNormalizer or None):
            Configured English renderer, when enabled.
        standardize_spellings (SpellingNormalizer): Maps British spellings to the
            configured US spelling convention.
        remove_fillers_enabled (bool): Inherited switch for filler removal.
        fillers (tuple[str, ...]): English filler words removed after substitutions.
        contraction_spacing (bool): Whether to repair spacing within contractions.
        whitespace_policy (str): Collapse, preserve line, or preserve paragraph
            boundaries.
        invisible_character_policy (str): Handling for selected invisible
            characters and controls.
        markup_policy (str): Plain input, unchanged preservation, or rejection.
        protect_urls, protect_emails, protect_versions (bool): Protect these
            structures from text and number rewriting when enabled.
        protected_literals (tuple[str, ...]): Exact tokens kept intact.
        measurement_mode (str): Preserve quantities or verbalize the supported
            English unit abbreviations.
        currency_ambiguity_policy (str): Legacy currency reading or conservative
            preservation of currency/mass ambiguities.
        canonicalize_number_words (bool): Canonicalize supported equivalent
            spoken number expressions before the configured numeric direction.
        range_mode, date_order, time_mode, fraction_mode (str or None):
            Optional explicit readings for structured numeric forms.
        year_mode (str): Contextual year pronunciation policy.
        digit_sequence_mode (str): Cardinal or digit-by-digit integer reading.
        lowercase_generated_units (bool): Apply lowercase to generated month and
            measurement words when ``lowercase`` is enabled.

    """

    fillers: tuple[str, ...] = ("hmm", "uh", "ah", "eh")
    _supports_diagnostics = True

    @staticmethod
    def language() -> str | list[str]:
        """Return the language name or names supported by this normalizer."""
        return "English"

    @staticmethod
    def language_alpha3() -> str | list[str]:
        """Return the ISO 639-3 code or codes supported by this normalizer."""
        return "eng"

    @staticmethod
    def add_wer_class_args(parser: "ArgumentParser", prefix: str | None = None) -> None:
        """Add constructor arguments with the existing WER scoring defaults.

        Apply the selected configuration independently to references and
        hypotheses. These defaults match the constructor's scoring policy.

        Args:
            parser: Parser receiving the arguments.
            prefix: Optional namespace for embedding these arguments.
        """
        EnglishTextNormalizer._add_task_class_args(parser, prefix, "wer")

    @staticmethod
    def add_asr_class_args(parser: "ArgumentParser", prefix: str | None = None) -> None:
        """Add constructor arguments for preparing ASR training targets.

        Preserve spoken forms, fillers, spelling, and apostrophes; expand
        numerals and remove other punctuation. Annotation deletion is opt-in.

        Args:
            parser: Parser receiving the arguments.
            prefix: Optional namespace for embedding these arguments.
        """
        EnglishTextNormalizer._add_task_class_args(parser, prefix, "asr")

    @staticmethod
    def add_tts_class_args(parser: "ArgumentParser", prefix: str | None = None) -> None:
        """Add constructor arguments for TTS training and inference text.

        Preserve case, punctuation, symbols, numbers, and spoken word forms.
        Configure numeral expansion to match the model's training frontend,
        and use the same settings during training and inference.

        Args:
            parser: Parser receiving the arguments.
            prefix: Optional namespace for embedding these arguments.
        """
        EnglishTextNormalizer._add_task_class_args(parser, prefix, "tts")

    @staticmethod
    def _add_task_class_args(
        parser: "ArgumentParser", prefix: str | None, task: str
    ) -> None:
        """Register the shared argument inventory with task-specific defaults.

        Args:
            parser: Parser receiving the constructor arguments.
            prefix: Optional namespace for a nested parser.
            task: Internal preset name: ``wer``, ``asr``, or ``tts``.
        """
        from jsonargparse import ActionParser, ActionYesNo, ArgumentParser

        if prefix is not None:
            outer_parser = parser
            parser = ArgumentParser(prog="")

        boolean_options = {
            "standardize_numbers_words_to_digits": (
                False,
                "Convert number words to digits",
            ),
            "standardize_numbers_digits_to_words": (
                True,
                "Convert digits to number words",
            ),
            "remove_fillers": (True, "Remove configured filler words"),
            "remove_punctuation": (True, "Remove punctuation outside numeric output"),
            "remove_symbols": (True, "Remove symbols outside numeric output"),
            "remove_diacritics": (False, "Remove diacritics using NFKD"),
            "split_chars": (False, "Split output into grapheme clusters"),
            "normalize_apostrophes": (True, "Normalize English apostrophe variants"),
            "lowercase": (True, "Convert transcript text to lowercase"),
            "remove_bracketed_content": (
                True,
                "Remove text in square or angle brackets",
            ),
            "remove_parenthesized_content": (True, "Remove text in parentheses"),
            "use_replacers": (True, "Master switch for the replacement categories"),
            "expand_contractions": (True, "Expand supported contractions"),
            "expand_abbreviations": (True, "Expand supported titles and abbreviations"),
            "normalize_colloquialisms": (True, "Normalize forms such as gonna"),
            "canonicalize_word_forms": (
                True,
                "Canonicalize forms such as okay and setup",
            ),
            "normalize_filler_spellings": (True, "Canonicalize filler spellings"),
            "normalize_spellings": (True, "Convert British spellings to US spellings"),
        }
        defaults = {}
        if task in {"asr", "tts"}:
            defaults.update(
                remove_fillers=False,
                remove_bracketed_content=False,
                remove_parenthesized_content=False,
                expand_contractions=False,
                expand_abbreviations=False,
                normalize_colloquialisms=False,
                canonicalize_word_forms=False,
                normalize_filler_spellings=False,
                normalize_spellings=False,
            )
        if task == "tts":
            defaults.update(
                lowercase=False,
                remove_punctuation=False,
                remove_symbols=False,
                standardize_numbers_digits_to_words=False,
            )
        for name, (default, help_text) in boolean_options.items():
            parser.add_argument(
                "--" + name.replace("_", "-"),
                default=defaults.get(name, default),
                action=ActionYesNo,
                help=help_text,
            )
        parser.add_argument(
            "--unicode-normalization",
            default="NFKC" if task == "wer" else "NFC",
            choices=["none", "NFC", "NFKD", "NFKC"],
            help="Unicode form; removing diacritics forces NFKD",
        )
        for category in ("contraction", "abbreviation"):
            parser.add_argument(
                f"--{category}-expansion-mode",
                default="legacy" if task == "wer" else "conservative",
                choices=["legacy", "conservative"],
                help=f"Rule set used when {category} expansion is enabled",
            )
        parser.add_argument(
            "--preserve-punctuation",
            default="'" if task == "asr" else "",
            type=str,
            help="Literal punctuation to retain when punctuation removal is enabled",
        )
        parser.add_argument(
            "--preserve-symbols",
            default="",
            type=str,
            help="Literal symbols to retain when symbol removal is enabled",
        )
        parser.add_argument(
            "--annotation-replacements",
            default=None,
            type=dict[str, str],
            help="JSON/YAML mapping of literal annotations to canonical output",
        )
        parser.add_argument(
            "--contraction-spacing",
            action=ActionYesNo,
            default=True,
            help="Repair spacing inside recognized English contractions",
        )
        parser.add_argument(
            "--whitespace-policy",
            default="collapse",
            choices=list(_WHITESPACE_POLICIES),
            help="Whitespace handling: collapse, preserve_lines, or preserve_paragraphs",
        )
        parser.add_argument(
            "--invisible-character-policy",
            default="preserve",
            choices=list(_INVISIBLE_CHARACTER_POLICIES),
            help="Handle selected zero-width, soft-hyphen, and control characters",
        )
        parser.add_argument(
            "--markup-policy",
            default="plain",
            choices=list(_MARKUP_POLICIES),
            help="Treat input as plain text, preserve detected markup, or reject it",
        )
        for option, help_text in (
            ("protect-urls", "Keep URL spans intact"),
            ("protect-emails", "Keep email spans intact"),
            ("protect-versions", "Keep dotted version identifiers intact"),
        ):
            parser.add_argument(
                "--" + option,
                action=ActionYesNo,
                default=False,
                help=help_text,
            )
        parser.add_argument(
            "--protected-literals",
            default=[],
            type=list[str],
            help="Exact tokens to protect from text and number rewriting",
        )
        parser.add_argument(
            "--measurement-mode",
            default="preserve",
            choices=["preserve", "verbalize"],
            help="Preserve supported quantities or verbalize mg, kg, m, km, °C, and °F",
        )
        parser.add_argument(
            "--currency-ambiguity-policy",
            default="legacy",
            choices=["legacy", "conservative"],
            help="Resolve potentially ambiguous spoken currency units",
        )
        parser.add_argument(
            "--canonicalize-number-words",
            action=ActionYesNo,
            default=False,
            help="Canonicalize recognized number-word variants before numeric conversion",
        )
        parser.add_argument(
            "--range-mode", default="preserve", choices=["preserve", "to"]
        )
        parser.add_argument(
            "--date-order",
            default="none",
            choices=["none", "YMD", "MDY", "DMY"],
        )
        parser.add_argument(
            "--time-mode",
            default="preserve",
            choices=["preserve", "12_hour", "24_hour"],
        )
        parser.add_argument(
            "--fraction-mode", default="preserve", choices=["preserve", "common"]
        )
        parser.add_argument(
            "--year-mode", default="preserve", choices=["preserve", "contextual"]
        )
        parser.add_argument(
            "--digit-sequence-mode",
            default="cardinal",
            choices=["cardinal", "digits"],
        )
        parser.add_argument(
            "--lowercase-generated-units",
            action=ActionYesNo,
            default=True,
            help="Match generated date and measurement words to the lowercase policy",
        )
        if prefix is not None:
            outer_parser.add_argument(
                "--" + prefix,
                action=ActionParser(parser=parser),
            )

    def __init__(
        self,
        standardize_numbers_words_to_digits: bool = False,
        standardize_numbers_digits_to_words: bool = True,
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
        normalize_spellings: bool = True,
        contraction_expansion_mode: str = "legacy",
        abbreviation_expansion_mode: str = "legacy",
        preserve_punctuation: str = "",
        preserve_symbols: str = "",
        annotation_replacements: Mapping[str, str] | None = None,
        contraction_spacing: bool = True,
        whitespace_policy: str = "collapse",
        invisible_character_policy: str = "preserve",
        markup_policy: str = "plain",
        protect_urls: bool = False,
        protect_emails: bool = False,
        protect_versions: bool = False,
        protected_literals: tuple[str, ...] | list[str] | None = None,
        measurement_mode: str = "preserve",
        currency_ambiguity_policy: str = "legacy",
        canonicalize_number_words: bool = False,
        range_mode: str = "preserve",
        date_order: str | None = None,
        time_mode: str = "preserve",
        fraction_mode: str = "preserve",
        year_mode: str = "preserve",
        digit_sequence_mode: str = "cardinal",
        lowercase_generated_units: bool = True,
    ) -> None:
        """Initialize the English transcript normalization policy.

        Args:
            standardize_numbers_words_to_digits: Convert spoken number words to digits. This is
                mutually exclusive with ``standardize_numbers_digits_to_words``.
            standardize_numbers_digits_to_words: Convert digits to spoken number words. Enabled
                by default and mutually exclusive with ``standardize_numbers_words_to_digits``.
            remove_fillers: Remove normalized filler words such as ``uh`` and
                ``hmm``.
            remove_punctuation: Remove Unicode punctuation after number conversion,
                except punctuation belonging to numeric output.
            remove_symbols: Remove Unicode symbols after number conversion,
                except symbols belonging to numeric output.
            remove_diacritics: Remove combining marks from characters.
            split_chars: Separate the normalized output into grapheme clusters.
            normalize_apostrophes: Replace U+2019 with an ASCII apostrophe and
                normalize U+02BC/U+2018 before English contraction or possessive
                suffixes. Other modifier-letter uses remain unchanged.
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
            normalize_spellings: Apply the existing British-to-American word
                mapping. Defaults to true. Independent of ``use_replacers``
                and its category options; this is spelling substitution, not
                general spelling correction.
            contraction_expansion_mode: ``legacy`` preserves the existing
                contraction rules. ``conservative`` expands clear n't, 're,
                'll, 've, and 'm forms with recognized stems, let’s, y’all,
                and selected pronoun/wh-word been/gone/done constructions. It
                preserves ambiguous 's, general 'd, possessives, ain't, han't,
                and ma'am forms. Defaults to
                ``legacy`` and applies only when contraction expansion is on.
            abbreviation_expansion_mode: ``legacy`` preserves the existing
                abbreviation rules. ``conservative`` expands only dotted
                ``Mr.`` and ``Mrs.`` before a following name token. It
                preserves ambiguous forms such as ``St.``, ``Dr.``, ``Gen.``,
                ``Rep.``, and ``Assoc.``. Defaults to ``legacy`` and applies
                only when abbreviation expansion is on.
            preserve_punctuation: Literal Unicode punctuation code points to
                retain during cleanup when ``remove_punctuation`` is enabled.
            preserve_symbols: Literal Unicode symbol code points to retain
                during cleanup when ``remove_symbols`` is enabled.
            annotation_replacements: Mapping from literal annotations to
                canonical output; empty values remove matched annotations.
            contraction_spacing: Repair spacing within recognized English
                contractions before applying the configured contraction rules.
            whitespace_policy: ``collapse`` (legacy behavior),
                ``preserve_lines`` (retain line breaks), or
                ``preserve_paragraphs`` (retain paragraph boundaries while
                normalizing horizontal spacing).
            invisible_character_policy: ``preserve`` (legacy behavior),
                ``normalize`` (zero-width space to a word boundary, soft
                hyphen removed, disallowed controls to spaces), or ``remove``
                (remove those selected characters). Joiners and combining
                marks are not blanket-deleted.
            markup_policy: ``plain`` means the caller guarantees plain text;
                ``preserve`` returns detected markup input unchanged to avoid
                altering attributes; ``reject`` raises on detected markup.
            protect_urls: Preserve URL spans as literal text when enabled.
            protect_emails: Preserve email spans as literal text when enabled.
            protect_versions: Preserve dotted version identifiers when enabled.
            protected_literals: Exact nonempty tokens to keep intact through
                English substitutions, number conversion, and character cleanup.
            measurement_mode: ``preserve`` keeps quantities intact;
                ``verbalize`` expands supported ``mg``, ``kg``, ``m``,
                ``km``, ``°C``, and ``°F`` quantities when digit-to-word
                conversion is enabled.
            currency_ambiguity_policy: ``legacy`` retains historical spoken
                currency parsing. ``conservative`` preserves unit phrases
                such as ``two pounds of flour`` when a mass context follows.
            canonicalize_number_words: Before digit-to-word conversion (or
                with both number directions disabled), parse supported
                number phrases and render one cardinal convention. Forward
                word-to-digit conversion already maps supported variants to
                the same digits. This is opt-in because isolated number words
                can also have lexical uses.
            range_mode: ``preserve`` leaves ranges intact; ``to`` reads
                dash-separated numeric expressions as ranges.
            date_order: Input date order, one of ``YMD``, ``MDY``, or
                ``DMY``. ``None`` preserves dates. Valid dates from 1000 to
                2099 are rendered with month names and ordinal days.
            time_mode: ``preserve``, ``12_hour``, or ``24_hour``. Supports
                valid hour/minute expressions; seconds and timezone syntax
                remain unchanged.
            fraction_mode: ``preserve`` or ``common``. The latter supports
                denominators 1, 2, 3, 4, 5, 8, 10, and 16.
            year_mode: ``contextual`` reads years from 1000 to 2099 after
                explicit year cues; otherwise years use cardinal reading.
            digit_sequence_mode: ``digits`` reads isolated integers digit by
                digit and retains leading zeros; ``cardinal`` uses cardinal
                expansion.
            lowercase_generated_units: Lowercase generated month and
                measurement words when ``lowercase`` is enabled. Set false to
                retain their conventional capitalization.

        Raises:
            ValueError: If a policy value is invalid or both number conversion
                directions are enabled.
            TypeError: If protected_literals is not a list or tuple of strings.
        """
        if standardize_numbers_words_to_digits and standardize_numbers_digits_to_words:
            raise ValueError(
                "standardize_numbers_words_to_digits and standardize_numbers_digits_to_words are mutually exclusive"
            )
        if contraction_expansion_mode not in ("legacy", "conservative"):
            raise ValueError(
                "contraction_expansion_mode must be 'legacy' or 'conservative'"
            )
        if abbreviation_expansion_mode not in ("legacy", "conservative"):
            raise ValueError(
                "abbreviation_expansion_mode must be 'legacy' or 'conservative'"
            )
        if whitespace_policy not in _WHITESPACE_POLICIES:
            raise ValueError(f"whitespace_policy must be one of {_WHITESPACE_POLICIES}")
        if invisible_character_policy not in _INVISIBLE_CHARACTER_POLICIES:
            raise ValueError(
                "invisible_character_policy must be one of "
                f"{_INVISIBLE_CHARACTER_POLICIES}"
            )
        if markup_policy not in _MARKUP_POLICIES:
            raise ValueError(f"markup_policy must be one of {_MARKUP_POLICIES}")
        if measurement_mode not in {"preserve", "verbalize"}:
            raise ValueError("measurement_mode must be 'preserve' or 'verbalize'")
        if currency_ambiguity_policy not in {"legacy", "conservative"}:
            raise ValueError(
                "currency_ambiguity_policy must be 'legacy' or 'conservative'"
            )
        if date_order == "none":
            date_order = None
        if range_mode not in {"preserve", "to"}:
            raise ValueError("range_mode must be 'preserve' or 'to'")
        if date_order not in {None, "YMD", "MDY", "DMY"}:
            raise ValueError("date_order must be None, 'YMD', 'MDY', or 'DMY'")
        if time_mode not in {"preserve", "12_hour", "24_hour"}:
            raise ValueError("time_mode must be 'preserve', '12_hour', or '24_hour'")
        if fraction_mode not in {"preserve", "common"}:
            raise ValueError("fraction_mode must be 'preserve' or 'common'")
        if year_mode not in {"preserve", "contextual"}:
            raise ValueError("year_mode must be 'preserve' or 'contextual'")
        if digit_sequence_mode not in {"cardinal", "digits"}:
            raise ValueError("digit_sequence_mode must be 'cardinal' or 'digits'")
        if protected_literals is not None and not isinstance(
            protected_literals, (tuple, list)
        ):
            raise TypeError("protected_literals must be a list or tuple of strings")
        if protected_literals is not None and any(
            not isinstance(token, str) or not token for token in protected_literals
        ):
            raise ValueError("protected_literals must contain nonempty strings")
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
            preserve_punctuation=preserve_punctuation,
            preserve_symbols=preserve_symbols,
            annotation_replacements=annotation_replacements,
        )
        self.use_replacers = use_replacers
        self._standardize_numbers_words_to_digits_enabled = (
            standardize_numbers_words_to_digits
        )
        self._standardize_numbers_digits_to_words_enabled = (
            standardize_numbers_digits_to_words
        )
        self.standardize_numbers_words_to_digits = standardize_numbers_words_to_digits
        self.standardize_numbers_digits_to_words = standardize_numbers_digits_to_words
        self.expand_contractions = expand_contractions
        self.expand_abbreviations = expand_abbreviations
        self.normalize_colloquialisms = normalize_colloquialisms
        self.canonicalize_word_forms = canonicalize_word_forms
        self.normalize_filler_spellings = normalize_filler_spellings
        self.normalize_spellings = normalize_spellings
        self.contraction_expansion_mode = contraction_expansion_mode
        self.abbreviation_expansion_mode = abbreviation_expansion_mode
        self.contraction_spacing = contraction_spacing
        self.whitespace_policy = whitespace_policy
        self.invisible_character_policy = invisible_character_policy
        self.markup_policy = markup_policy
        self.protect_urls = protect_urls
        self.protect_emails = protect_emails
        self.protect_versions = protect_versions
        self.protected_literals = tuple(protected_literals or ())
        self.measurement_mode = measurement_mode
        self.currency_ambiguity_policy = currency_ambiguity_policy
        self.canonicalize_number_words = canonicalize_number_words
        self.range_mode = range_mode
        self.date_order = date_order
        self.time_mode = time_mode
        self.fraction_mode = fraction_mode
        self.year_mode = year_mode
        self.digit_sequence_mode = digit_sequence_mode
        self.lowercase_generated_units = lowercase_generated_units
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
        if standardize_numbers_words_to_digits:
            self.word_to_digits_number_normalizer = EnglishWordToDigitsNumberNormalizer(
                currency_ambiguity_policy=currency_ambiguity_policy
            )
        else:
            self.word_to_digits_number_normalizer = None

        if standardize_numbers_digits_to_words:
            self.digits_to_words_number_normalizer = (
                EnglishDigitsToWordsNumberNormalizer(
                    measurement_mode=measurement_mode,
                    range_mode=range_mode,
                    date_order=date_order,
                    time_mode=time_mode,
                    fraction_mode=fraction_mode,
                    year_mode=year_mode,
                    digit_sequence_mode=digit_sequence_mode,
                    lowercase_generated_units=(lowercase and lowercase_generated_units),
                )
            )
        else:
            self.digits_to_words_number_normalizer = None

        self.standardize_spellings = SpellingNormalizer("bre_to_use")
        self._initial_replacers = dict(self.replacers)
        self._initial_spelling_mapping = dict(self.standardize_spellings.mapping)

    def get_config(self) -> dict[str, object]:
        """Return constructor arguments for recreating this English policy.

        Runtime-edited rule inventories and resources cannot be reconstructed
        from constructor options, so exporting such an instance is rejected.

        Returns:
            A JSON-compatible copy of the English constructor settings.
        """
        if type(self) is not EnglishTextNormalizer:
            raise NotImplementedError(
                f"configuration export is not implemented for {type(self).__name__}"
            )
        if (
            self.standardize_numbers_words_to_digits
            != self._standardize_numbers_words_to_digits_enabled
            or self.standardize_numbers_digits_to_words
            != self._standardize_numbers_digits_to_words_enabled
        ):
            raise ValueError(
                "cannot export config after a number-conversion option was "
                "modified at runtime"
            )
        if self.replacers != self._initial_replacers:
            raise ValueError(
                "cannot export config after the runtime replacers dictionary was modified"
            )
        if tuple(self.fillers) != ("hmm", "uh", "ah", "eh"):
            raise ValueError(
                "cannot export config after the runtime filler inventory was modified"
            )
        if self._replacer_policies != self._get_replacer_policies():
            raise ValueError(
                "cannot export config after the derived replacer policies were modified"
            )
        if type(self.standardize_spellings) is not SpellingNormalizer or (
            self.standardize_spellings.mapping != self._initial_spelling_mapping
        ):
            raise ValueError(
                "cannot export config after the spelling-normalizer resource was modified"
            )
        for option_name, normalizer_name, enabled in (
            (
                "standardize_numbers_words_to_digits",
                "word_to_digits_number_normalizer",
                self._standardize_numbers_words_to_digits_enabled,
            ),
            (
                "standardize_numbers_digits_to_words",
                "digits_to_words_number_normalizer",
                self._standardize_numbers_digits_to_words_enabled,
            ),
        ):
            instance = getattr(self, normalizer_name)
            if enabled:
                expected_type = (
                    EnglishWordToDigitsNumberNormalizer
                    if option_name == "standardize_numbers_words_to_digits"
                    else EnglishDigitsToWordsNumberNormalizer
                )
                if type(instance) is not expected_type:
                    raise ValueError(
                        f"cannot export config after the {normalizer_name} was replaced"
                    )
                if option_name == "standardize_numbers_digits_to_words":
                    expected = expected_type(
                        measurement_mode=self.measurement_mode,
                        range_mode=self.range_mode,
                        date_order=self.date_order,
                        time_mode=self.time_mode,
                        fraction_mode=self.fraction_mode,
                        year_mode=self.year_mode,
                        digit_sequence_mode=self.digit_sequence_mode,
                        lowercase_generated_units=(
                            self.lowercase and self.lowercase_generated_units
                        ),
                    )
                elif option_name == "standardize_numbers_words_to_digits":
                    expected = expected_type(
                        currency_ambiguity_policy=self.currency_ambiguity_policy
                    )
                else:
                    expected = expected_type()
                if instance.__dict__ != expected.__dict__:
                    raise ValueError(
                        f"cannot export config after the {normalizer_name} was modified"
                    )
            elif instance is not None:
                raise ValueError(
                    f"cannot export config after the {normalizer_name} was enabled at runtime"
                )
        config = self._get_base_config()
        config.update(
            {
                "standardize_numbers_words_to_digits": self._standardize_numbers_words_to_digits_enabled,
                "standardize_numbers_digits_to_words": self._standardize_numbers_digits_to_words_enabled,
                "use_replacers": self.use_replacers,
                "expand_contractions": self.expand_contractions,
                "expand_abbreviations": self.expand_abbreviations,
                "normalize_colloquialisms": self.normalize_colloquialisms,
                "canonicalize_word_forms": self.canonicalize_word_forms,
                "normalize_filler_spellings": self.normalize_filler_spellings,
                "normalize_spellings": self.normalize_spellings,
                "contraction_expansion_mode": self.contraction_expansion_mode,
                "abbreviation_expansion_mode": self.abbreviation_expansion_mode,
                "contraction_spacing": self.contraction_spacing,
                "whitespace_policy": self.whitespace_policy,
                "invisible_character_policy": self.invisible_character_policy,
                "markup_policy": self.markup_policy,
                "protect_urls": self.protect_urls,
                "protect_emails": self.protect_emails,
                "protect_versions": self.protect_versions,
                "protected_literals": list(self.protected_literals),
                "measurement_mode": self.measurement_mode,
                "currency_ambiguity_policy": self.currency_ambiguity_policy,
                "canonicalize_number_words": self.canonicalize_number_words,
                "range_mode": self.range_mode,
                "date_order": self.date_order,
                "time_mode": self.time_mode,
                "fraction_mode": self.fraction_mode,
                "year_mode": self.year_mode,
                "digit_sequence_mode": self.digit_sequence_mode,
                "lowercase_generated_units": self.lowercase_generated_units,
            }
        )
        try:
            json.dumps(config, ensure_ascii=False)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "English normalizer constructor settings must be JSON-compatible"
            ) from error
        return config

    def __call__(self, text: str) -> str:
        """Normalize Unicode, English expressions, numbers, and output characters.

        Args:
            text: English transcript to normalize.

        Returns:
            Normalized transcript, preserving syntax within numeric output.
        """
        if self.markup_policy != "plain" and self._contains_markup(text):
            if self.markup_policy == "reject":
                record_event(
                    "structured_text_rejected",
                    "english_markup",
                    "markup_rejected",
                    text,
                    None,
                    reason="Detected markup is disallowed by the configured markup policy.",
                )
                raise ValueError("markup detected while markup_policy='reject'")
            record_event(
                "structured_text_preserved",
                "english_markup",
                "markup_preserved_unchanged",
                text,
                text,
                reason="Detected markup was returned unchanged to protect attributes and nesting.",
            )
            return text
        text = self._normalize_invisible_characters(text)
        text = self._normalize_unicode(text)
        text, protected_text = self._protect_structured_text(text)
        if (
            self.word_to_digits_number_normalizer is not None
            or self.digits_to_words_number_normalizer is not None
        ):
            # Preserve explicit codes before they become the verbs try/rub.
            text = EnglishWordToDigitsNumberNormalizer.preserve_currency_codes_before_casefold(
                text
            )
        if self.normalize_apostrophes:
            text = self._normalize_english_apostrophes(text)
        text = self._normalize_case(text)

        # remove words between brackets
        text = self._remove_bracketed_text(text)
        # remove words between parenthesis
        text = self._remove_parenthesized_text(text)
        if self.contraction_spacing:
            text = self._normalize_contraction_spacing(text)

        if self.use_replacers:
            enabled_policies = {
                "expand_contractions": self.expand_contractions,
                "expand_abbreviations": self.expand_abbreviations,
                "normalize_colloquialisms": self.normalize_colloquialisms,
                "canonicalize_word_forms": self.canonicalize_word_forms,
                "normalize_filler_spellings": self.normalize_filler_spellings,
            }
            ambiguous_contractions = re.compile(
                r"\b(?:he|she|it|that|there|here|what|who|where|how|when)'(?:s|d)"
                r"(?:\s+[\w'-]+)?",
                re.IGNORECASE,
            )
            if self.expand_contractions:
                for match in ambiguous_contractions.finditer(text):
                    value = match.group().lower()
                    accepted_conservative = any(
                        re.fullmatch(
                            rf"(?:i|you|he|she|it|we|they|that|there|who|what)'{suffix} {tail}",
                            value,
                        )
                        for suffix, tails in (
                            ("s", ("been",)),
                            ("d", ("been", "gone", "done")),
                        )
                        for tail in tails
                    )
                    if (
                        self.contraction_expansion_mode == "conservative"
                        and not accepted_conservative
                    ):
                        record_event(
                            "ambiguous_expression_preserved",
                            "english_contractions",
                            "ambiguous_apostrophe_contraction",
                            match.group(),
                            None,
                            reason="The configured contraction policy preserves this context-dependent expression.",
                        )
            if (
                self.expand_abbreviations
                and self.abbreviation_expansion_mode == "conservative"
            ):
                for pattern, policy in self._replacer_policies.items():
                    if policy != "expand_abbreviations":
                        continue
                    for match in re.finditer(pattern, text):
                        conservative_pattern = _CONSERVATIVE_ABBREVIATION_RULES.get(
                            pattern
                        )
                        if conservative_pattern and re.match(
                            conservative_pattern, text[match.start() :], re.IGNORECASE
                        ):
                            continue
                        record_event(
                            "ambiguous_expression_preserved",
                            "english_abbreviations",
                            pattern,
                            match.group(),
                            None,
                            reason="The conservative abbreviation policy leaves context-dependent title expansions unchanged.",
                        )
            for pattern, replacement in self.replacers.items():
                # Preserve the prior mapping's extensibility for caller-added
                # rules that do not have one of the built-in policy tags.
                policy = self._replacer_policies.get(pattern)
                flags = 0
                if (
                    policy == "expand_contractions"
                    and self.contraction_expansion_mode == "conservative"
                ):
                    conservative_rule = _CONSERVATIVE_CONTRACTION_RULES.get(pattern)
                    if conservative_rule is None:
                        continue
                    pattern, replacement = conservative_rule
                    flags = re.IGNORECASE
                elif (
                    policy == "expand_abbreviations"
                    and self.abbreviation_expansion_mode == "conservative"
                ):
                    conservative_pattern = _CONSERVATIVE_ABBREVIATION_RULES.get(pattern)
                    if conservative_pattern is None:
                        continue
                    pattern = conservative_pattern
                    flags = re.IGNORECASE
                if policy is None or enabled_policies[policy]:

                    def apply_replacer(match):
                        replacement_text = (
                            match.expand(replacement)
                            if isinstance(replacement, str)
                            else replacement(match)
                        )
                        if policy in {
                            "expand_contractions",
                            "expand_abbreviations",
                            "normalize_colloquialisms",
                            "canonicalize_word_forms",
                            "normalize_filler_spellings",
                        } or pattern in {r"\bsetup\b", r"\beveryday\b"}:
                            record_event(
                                "potentially_ambiguous_replacement_applied",
                                "english_replacers",
                                pattern,
                                match.group(),
                                replacement_text,
                                reason=f"Applied English replacement policy {policy or 'custom'}.",
                            )
                        return replacement_text

                    text = re.sub(pattern, apply_replacer, text, flags=flags)

        if self.normalize_spellings:

            def normalize_spelling(match):
                replacement = self.standardize_spellings(match.group())
                if replacement != match.group():
                    record_event(
                        "potentially_ambiguous_replacement_applied",
                        "english_spelling",
                        "breton_to_american_spelling",
                        match.group(),
                        replacement,
                        reason="Configured spelling normalization changed this word.",
                    )
                return replacement

            text = regex.sub(r"\w+", normalize_spelling, text)
        if (
            self.canonicalize_number_words
            and self.word_to_digits_number_normalizer is None
        ):
            canonicalizer = self.word_to_digits_number_normalizer
            if canonicalizer is None:
                canonicalizer = EnglishWordToDigitsNumberNormalizer(
                    currency_ambiguity_policy=self.currency_ambiguity_policy
                )
            text = canonicalizer.canonicalize_number_words(text)
        text = self.remove_fillers(text)

        if self.word_to_digits_number_normalizer is not None:
            text = self.word_to_digits_number_normalizer(text)

        if self.digits_to_words_number_normalizer is not None:
            text = self.digits_to_words_number_normalizer(text)

        text = self._clean_text_preserving_numbers(text)
        text = self._restore_structured_text(text, protected_text)
        text = self._normalize_whitespace(text)
        text = self._split_text_chars(text)
        if not text:
            record_event(
                "empty_normalized_output",
                "english_text_normalizer",
                "empty_output",
                "",
                "",
                reason="The complete English normalization pipeline produced empty text.",
            )
        return text

    @staticmethod
    def _contains_markup(text: str) -> bool:
        """Return whether the HTML parser recognizes any markup in ``text``."""
        parser = _MarkupDetector()
        try:
            parser.feed(text)
            parser.close()
        except Exception:
            # Malformed angle-bracket text is plain input unless a parser has
            # already identified markup before the syntax error.
            pass
        return parser.detected

    def _normalize_invisible_characters(self, text: str) -> str:
        """Apply explicit policy to selected English transcript controls."""
        policy = self.invisible_character_policy
        if policy == "preserve":
            return text
        for char, normalized, rule in (
            ("\u200b", " " if policy == "normalize" else "", "zero_width_space"),
            ("\u00ad", "" if policy == "normalize" else "", "soft_hyphen"),
        ):
            if char in text:
                replacement = normalized
                text = text.replace(char, replacement)
                record_event(
                    "typography_normalized" if replacement else "removed_content",
                    "english_typography",
                    rule,
                    char,
                    replacement,
                    reason="Applied the configured selected-invisible-character policy.",
                )
        cleaned = []
        for char in text:
            code = ord(char)
            if (code < 0x20 and char not in "\t\n\r") or 0x7F <= code <= 0x9F:
                replacement = " " if policy == "normalize" else ""
                cleaned.append(replacement)
                record_event(
                    "typography_normalized" if replacement else "removed_content",
                    "english_typography",
                    "control_character",
                    char,
                    replacement,
                    reason="Applied the configured selected-control-character policy.",
                )
            else:
                cleaned.append(char)
        return "".join(cleaned)

    @staticmethod
    def _normalize_english_apostrophes(text: str) -> str:
        """Normalize apostrophes with diagnostics, retaining other modifier letters.

        Args:
            text: English text before case normalization.

        Returns:
            Text with legacy U+2019 normalization and targeted U+02BC/U+2018
            normalization before English contraction or possessive suffixes.
        """

        def replace(match: re.Match[str]) -> str:
            record_event(
                "typography_normalized",
                "english_typography",
                "english_apostrophe",
                match.group(),
                "'",
                reason="Normalized an apostrophe used by the configured English rules.",
            )
            return "'"

        return re.sub(
            r"\u2019|(?<=[A-Za-z])[\u02bc\u2018](?=(?:t|re|ll|ve|m|s|d|all|am)\b)",
            replace,
            text,
            flags=re.IGNORECASE,
        )

    def _protect_structured_text(self, text: str) -> tuple[str, dict[str, str]]:
        """Replace configured literal structures with call-local PUA markers."""
        patterns = []
        if self.protect_urls:
            patterns.append(r"(?i:(?:https?://|www\.))[^\s<>]+")
        if self.protect_emails:
            patterns.append(r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?!\w)")
        if self.protect_versions:
            patterns.append(r"(?<!\w)v?\d+(?:\.\d+){1,}(?!\w)")
        patterns.extend(
            re.escape(value)
            for value in sorted(self.protected_literals, key=len, reverse=True)
        )
        if not patterns:
            return text, {}

        protected: dict[str, str] = {}
        next_marker = 0xF0000
        combined = re.compile("|".join(f"(?:{pattern})" for pattern in patterns))

        def replace(match: re.Match[str]) -> str:
            nonlocal next_marker
            while chr(next_marker) in text or chr(next_marker) in protected:
                next_marker += 1
            marker = chr(next_marker)
            next_marker += 1
            protected[marker] = match.group()
            record_event(
                "structured_text_protected",
                "english_text_protection",
                "configured_literal_span",
                match.group(),
                match.group(),
                reason="Configured literal text was protected from English and numeric rewriting.",
            )
            return marker

        return combined.sub(replace, text), protected

    @staticmethod
    def _restore_structured_text(text: str, protected: Mapping[str, str]) -> str:
        """Restore call-local protected literal spans after character cleanup."""
        for marker, original in protected.items():
            text = text.replace(marker, original)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """Apply the configured English whitespace policy, including wrappers."""
        if self.whitespace_policy == "collapse":
            return BasicTextNormalizer._normalize_whitespace(text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if self.whitespace_policy == "preserve_lines":
            lines = [
                re.sub(r"[\t\v\f ]+", " ", line).strip() for line in text.split("\n")
            ]
            return "\n".join(lines).strip("\n")
        paragraphs = re.split(r"\n[\t ]*\n+", text)
        paragraphs = [
            re.sub(r"[\t\v\f ]+", " ", p.replace("\n", " ")).strip() for p in paragraphs
        ]
        return "\n\n".join(p for p in paragraphs if p).strip()

    def _split_text_chars(self, text: str) -> str:
        """Split graphemes without collapsing configured line boundaries."""
        if not self.split_chars:
            return text
        return regex.sub(
            r"\S+",
            lambda match: " ".join(regex.findall(r"\X", match.group(), regex.U)),
            text,
        )

    @staticmethod
    def _restore_annotation_replacements(text, protected):
        """Restore annotations and report output emptied by that restoration."""
        result = BasicTextNormalizer._restore_annotation_replacements(text, protected)
        if text.strip() and not result.strip():
            record_event(
                "empty_normalized_output",
                "english_text_normalizer",
                "empty_output_after_annotation_restoration",
                "",
                "",
                reason="Annotation restoration and final whitespace cleanup left no text.",
            )
        return result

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
                r"\bwon't\b",
                r"\bshan't\b",
                r"\bhan't\b",
                r"\bcan't\b",
                r"\blet's\b",
                r"\bain't\b",
                r"\by'all\b",
                r"\bma'am\b",
                r"(?<=[A-Za-z])'d been\b",
                r"(?<=[A-Za-z])'s been\b",
                r"(?<=[A-Za-z])'d gone\b",
                r"(?<=[A-Za-z])'s gone\b",
                r"(?<=[A-Za-z])'d done\b",
                r"(?<=[A-Za-z])'s got\b",
                r"(?<=[A-Za-z])n't\b",
                r"(?<=[A-Za-z])'re\b",
                r"\b(he|she|it|that|there|here|what|who|where|how|when)'s\b",
                r"(?<=[A-Za-z])'d\b",
                r"(?<=[A-Za-z])'ll\b",
                r"(?<=[A-Za-z])'ve\b",
                r"(?<=[A-Za-z])'m\b",
                "ain't",
            ),
            "expand_abbreviations": tuple(
                rf"\b{word}\b"
                for word in (
                    "mr",
                    "mrs",
                    "st",
                    "dr",
                    "prof",
                    "capt",
                    "gov",
                    "ald",
                    "gen",
                    "sen",
                    "rep",
                    "pres",
                    "rev",
                    "hon",
                    "asst",
                    "assoc",
                    "lt",
                    "col",
                    "jr",
                    "sr",
                    "esq",
                )
            ),
            "normalize_colloquialisms": (
                r"\b(goin)\b",
                r"\bwanna\b",
                r"\bgotta\b",
                r"\bgonna\b",
                r"\bi'ma\b",
                r"\bimma\b",
                r"\bwoulda\b",
                r"\bcoulda\b",
                r"\bshoulda\b",
            ),
            "canonicalize_word_forms": (
                r"\b(wi\sfi)\b",
                r"\bwi-fi\b",
                r"\bokay\b",
                r"\bsetup\b",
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
