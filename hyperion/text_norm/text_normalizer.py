"""
Copyright 2025 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import copy
import inspect
import json
import re
import unicodedata
from collections.abc import Mapping
from functools import wraps
from html.parser import HTMLParser
from itertools import chain

import regex

from .normalization_diagnostics import (
    NormalizationResult,
    collect_diagnostics,
    record_event,
    register_annotation,
    resolve_annotation,
    restore_annotation_sources,
)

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

_NUMBER_POLICY_DEFAULTS = {
    "currency_ambiguity_policy": "legacy",
    "measurement_mode": "preserve",
    "range_mode": "preserve",
    "date_order": None,
    "time_mode": "preserve",
    "fraction_mode": "preserve",
    "year_mode": "preserve",
    "digit_sequence_mode": "cardinal",
    # The number base historically defaulted this to False. Text defaults to
    # True, so a number class without the option must report that mismatch.
    "lowercase_generated_units": False,
}


def _validate_policy_values(**values: object) -> None:
    """Validate shared policy values used by text normalizers."""
    allowed = {
        "contraction_expansion_mode": {"legacy", "conservative"},
        "abbreviation_expansion_mode": {"legacy", "conservative"},
        "whitespace_policy": {"collapse", "preserve_lines", "preserve_paragraphs"},
        "invisible_character_policy": {"preserve", "normalize", "remove"},
        "markup_policy": {"plain", "preserve", "reject"},
        "currency_ambiguity_policy": {"legacy", "conservative"},
        "measurement_mode": {"preserve", "verbalize"},
        "range_mode": {"preserve", "to"},
        "date_order": {None, "YMD", "MDY", "DMY"},
        "time_mode": {"preserve", "12_hour", "24_hour"},
        "fraction_mode": {"preserve", "common"},
        "year_mode": {"preserve", "contextual"},
        "digit_sequence_mode": {"cardinal", "digits"},
    }
    for name, value in values.items():
        if value == "none" and name == "date_order":
            continue
        if value not in allowed[name]:
            choices = ", ".join(repr(choice) for choice in allowed[name])
            raise ValueError(f"{name} must be one of {choices}")


def _contains_markup(text: str) -> bool:
    """Detect markup syntax without stripping or interpreting its contents."""

    class Detector(HTMLParser):
        detected = False

        def handle_starttag(self, tag, attrs):
            self.detected = True

        def handle_startendtag(self, tag, attrs):
            self.detected = True

        def handle_endtag(self, tag):
            self.detected = True

        def handle_comment(self, data):
            self.detected = True

        def handle_decl(self, decl):
            self.detected = True

        def handle_pi(self, data):
            self.detected = True

    detector = Detector()
    detector.feed(text)
    detector.close()
    return detector.detected


def _number_normalizer_state(normalizer) -> tuple[tuple[str, str, str], ...]:
    """Fingerprint configured number adapters without exporting their state."""
    state = []
    for name in ("forward_number_normalizer", "number_normalizer"):
        converter = getattr(normalizer, name, None)
        if isinstance(converter, _DirectionalNumberAdapter):
            converter = converter._normalizer
        if converter is None:
            continue
        state.append(
            (
                name,
                f"{type(converter).__module__}.{type(converter).__qualname__}",
                repr(vars(converter)),
            )
        )
    return tuple(state)


class _DirectionalNumberAdapter:
    """Expose number-normalizer helpers while optionally disabling conversion."""

    def __init__(self, normalizer, enabled: bool) -> None:
        self._normalizer = normalizer
        self._enabled = enabled

    def __call__(self, text: str) -> str:
        return self._normalizer(text) if self._enabled else text

    def __getattr__(self, name: str):
        return getattr(self._normalizer, name)


def _expose_common_constructor_signature(normalizer_class: type) -> None:
    """Expose inherited common options alongside explicit language settings."""
    initializer = normalizer_class.__dict__.get("__init__")
    if initializer is None:
        initializer = normalizer_class.__init__
    signature = inspect.signature(initializer)
    params = list(signature.parameters.values())
    var_keyword = next(
        (param for param in params if param.kind is inspect.Parameter.VAR_KEYWORD),
        None,
    )
    if var_keyword is None:
        return
    params.remove(var_keyword)
    existing = {param.name for param in params}
    common = inspect.signature(BasicTextNormalizer.__init__).parameters
    for name, parameter in common.items():
        if name == "self" or name in existing:
            continue
        params.append(
            inspect.Parameter(
                name,
                kind=inspect.Parameter.KEYWORD_ONLY,
                default=parameter.default,
                annotation=parameter.annotation,
            )
        )
    initializer.__signature__ = signature.replace(parameters=params)
    normalizer_class.__signature__ = signature.replace(parameters=params[1:])


def _make_language_arg_adder(normalizer_class: type, task: str):
    """Build a static CLI helper with common and language-specific settings."""

    def add_class_args(parser, prefix: str | None = None) -> None:
        from jsonargparse import ActionParser, ActionYesNo, ArgumentParser

        if prefix is not None:
            outer_parser = parser
            parser = ArgumentParser(prog="")
        BasicTextNormalizer._add_task_class_args(parser, None, task)
        common_names = set(
            inspect.signature(BasicTextNormalizer.__init__).parameters
        ) | {"self"}
        choices_by_name = {}
        class_name = getattr(normalizer_class, "__name__", "")
        if class_name in {"UzbekTextNormalizer", "SerbianTextNormalizer"}:
            choices_by_name["script"] = ("latin", "cyrillic")
        elif class_name == "PunjabiTextNormalizer":
            choices_by_name["script"] = ("gurmukhi", "shahmukhi")
        elif class_name == "JavaneseTextNormalizer":
            choices_by_name["register"] = ("ngoko", "krama")
        elif class_name == "BelarusianTextNormalizer":
            choices_by_name["gender"] = ("masculine", "feminine", "neuter")
        elif class_name == "WelshTextNormalizer":
            choices_by_name.update(
                system=("decimal", "vigesimal"), gender=("masc", "fem")
            )
        elif class_name == "ArabicTextNormalizer":
            choices_by_name["dialect"] = ("msa",)
        elif class_name == "VietnameseTextNormalizer":
            choices_by_name["dialect"] = ("north", "south", "central")
        for name, parameter in inspect.signature(normalizer_class).parameters.items():
            if name in common_names or name in {
                "max_normalizers",
                "normalizer_options",
                "language",
                "dialect_detail",
                "remove_fillers",
            }:
                continue
            option = "--" + name.replace("_", "-")
            if parameter.default is inspect.Parameter.empty:
                parser.add_argument(option, required=True)
                continue
            default = parameter.default
            kwargs = {"default": default}
            if name in choices_by_name:
                kwargs["choices"] = list(choices_by_name[name])
            if isinstance(default, bool):
                kwargs["action"] = ActionYesNo
            elif isinstance(default, int):
                kwargs["type"] = int
            elif isinstance(default, float):
                kwargs["type"] = float
            elif isinstance(default, (list, tuple)):
                kwargs["type"] = list[str]
            elif default is None:
                kwargs["type"] = str
            parser.add_argument(option, **kwargs)
        if prefix is not None:
            outer_parser.add_argument("--" + prefix, action=ActionParser(parser=parser))

    return add_class_args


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
        preserve_punctuation (str): Literal Unicode punctuation code points to
            retain while punctuation removal is enabled.
        preserve_symbols (str): Literal Unicode symbol code points to retain
            while symbol removal is enabled.
        annotation_replacements (dict[str, str] | None): Case-sensitive literal
            annotations mapped to canonical output; empty values remove them.
        remove_map (str): Internal map of Unicode categories to remove.
        remove_fillers_enabled (bool): Whether filler removal is enabled.
        fillers (tuple[str, ...]): Shared fallback filler tokens, overridable by
            language-specific normalizers; not a universal linguistic inventory.
        use_replacers (bool): Master switch for validated language-specific
            lexical replacement categories.
        expand_contractions, expand_abbreviations, normalize_colloquialisms,
        canonicalize_word_forms, normalize_filler_spellings, normalize_spellings
            (bool): Independent lexical category switches. A category with no
            language-specific rules is a documented no-op.
        contraction_expansion_mode, abbreviation_expansion_mode (str):
            ``legacy`` or ``conservative`` policy identifiers.
        contraction_spacing (bool): Enable language-specific contraction-space
            repair when a class implements it.
        whitespace_policy (str): ``collapse``, ``preserve_lines``, or
            ``preserve_paragraphs``.
        invisible_character_policy (str): ``preserve``, ``normalize``, or
            ``remove`` selected invisible characters.
        markup_policy (str): ``plain``, unchanged ``preserve``, or ``reject``.
        protect_urls, protect_emails, protect_versions (bool): Protect matching
            text spans through the language pipeline.
        protected_literals (tuple[str, ...]): Exact configured tokens protected
            through the language pipeline.
        standardize_numbers_words_to_digits (bool): Convert number words to
            digits when enabled.
        standardize_numbers_digits_to_words (bool): Convert digits to number
            words when enabled.
        canonicalize_number_words (bool): Request the number layer's explicit
            canonicalization operation when available.
        currency_ambiguity_policy (str): Forward number-parser ambiguity policy.
        measurement_mode, range_mode, date_order, time_mode, fraction_mode,
        year_mode, digit_sequence_mode (str | None): Structured numeric reading
            policies passed to the digit-to-words implementation.
        lowercase_generated_units (bool): Control generated lexical unit casing
            when supported by the number layer.
    """

    fillers: tuple[str, ...] = ("hmm", "uh")
    _supports_diagnostics = True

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
        preserve_punctuation: str = "",
        preserve_symbols: str = "",
        annotation_replacements: Mapping[str, str] | None = None,
        *,
        use_replacers: bool = True,
        expand_contractions: bool = True,
        expand_abbreviations: bool = True,
        normalize_colloquialisms: bool = True,
        canonicalize_word_forms: bool = True,
        normalize_filler_spellings: bool = True,
        normalize_spellings: bool = True,
        contraction_expansion_mode: str = "legacy",
        abbreviation_expansion_mode: str = "legacy",
        contraction_spacing: bool = True,
        whitespace_policy: str = "collapse",
        invisible_character_policy: str = "preserve",
        markup_policy: str = "plain",
        protect_urls: bool = False,
        protect_emails: bool = False,
        protect_versions: bool = False,
        protected_literals: tuple[str, ...] | list[str] | None = None,
        standardize_numbers_words_to_digits: bool = False,
        standardize_numbers_digits_to_words: bool = True,
        canonicalize_number_words: bool = False,
        currency_ambiguity_policy: str = "legacy",
        measurement_mode: str = "preserve",
        range_mode: str = "preserve",
        date_order: str | None = None,
        time_mode: str = "preserve",
        fraction_mode: str = "preserve",
        year_mode: str = "preserve",
        digit_sequence_mode: str = "cardinal",
        lowercase_generated_units: bool = True,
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
            preserve_punctuation (str): Literal Unicode punctuation code points
                to retain when ``remove_punctuation`` is True. Validation uses
                the character as supplied, after earlier normalization has run.
            preserve_symbols (str): Literal Unicode symbol code points to
                retain when ``remove_symbols`` is True. Validation uses the
                character as supplied, after earlier normalization has run.
            annotation_replacements (Mapping[str, str] | None): Case-sensitive
                literal annotations mapped to canonical output. Empty values
                remove annotations. The mapping is copied during construction.

        Raises:
            TypeError: If preservation options or the annotation mapping have
                invalid types.
            ValueError: If an allowlist contains a character outside its
                corresponding Unicode category (``P`` or ``S``), or the mapping
                contains an empty key.
        """
        self._validate_preservation_characters(
            preserve_punctuation, "preserve_punctuation", "P"
        )
        self._validate_preservation_characters(
            preserve_symbols, "preserve_symbols", "S"
        )
        self.remove_punctuation = remove_punctuation
        self.remove_symbols = remove_symbols
        self.preserve_punctuation = preserve_punctuation
        self.preserve_symbols = preserve_symbols
        self._preserve_punctuation = frozenset(preserve_punctuation)
        self._preserve_symbols = frozenset(preserve_symbols)
        self.annotation_replacements = self._copy_annotation_replacements(
            annotation_replacements
        )
        self._annotation_keys = tuple(
            sorted(
                self.annotation_replacements or {},
                key=lambda key: (-len(key), key),
            )
        )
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

        if standardize_numbers_words_to_digits and standardize_numbers_digits_to_words:
            raise ValueError(
                "standardize_numbers_words_to_digits and "
                "standardize_numbers_digits_to_words are mutually exclusive"
            )
        _validate_policy_values(
            contraction_expansion_mode=contraction_expansion_mode,
            abbreviation_expansion_mode=abbreviation_expansion_mode,
            whitespace_policy=whitespace_policy,
            invisible_character_policy=invisible_character_policy,
            markup_policy=markup_policy,
            currency_ambiguity_policy=currency_ambiguity_policy,
            measurement_mode=measurement_mode,
            range_mode=range_mode,
            date_order=date_order,
            time_mode=time_mode,
            fraction_mode=fraction_mode,
            year_mode=year_mode,
            digit_sequence_mode=digit_sequence_mode,
        )
        if date_order == "none":
            date_order = None
        if protected_literals is not None and not isinstance(
            protected_literals, (tuple, list)
        ):
            raise TypeError("protected_literals must be a list or tuple of strings")
        if protected_literals is not None and any(
            not isinstance(value, str) or not value for value in protected_literals
        ):
            raise ValueError("protected_literals must contain nonempty strings")
        self.use_replacers = use_replacers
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
        self.standardize_numbers_words_to_digits = standardize_numbers_words_to_digits
        self.standardize_numbers_digits_to_words = standardize_numbers_digits_to_words
        self.canonicalize_number_words_enabled = canonicalize_number_words
        self.currency_ambiguity_policy = currency_ambiguity_policy
        self.measurement_mode = measurement_mode
        self.range_mode = range_mode
        self.date_order = date_order
        self.time_mode = time_mode
        self.fraction_mode = fraction_mode
        self.year_mode = year_mode
        self.digit_sequence_mode = digit_sequence_mode
        self.lowercase_generated_units = lowercase_generated_units
        self._constructor_config: dict[str, object] | None = None
        self._initial_fillers = tuple(self.fillers)
        self._initial_language_state: dict[str, object] = {}

    def _get_base_config(self) -> dict[str, object]:
        """Return copied constructor settings shared by text normalizers."""
        if tuple(self.fillers) != ("hmm", "uh") and type(self) is BasicTextNormalizer:
            raise ValueError(
                "cannot export config after the basic filler inventory was modified"
            )
        expected_remove_map = ""
        if self.remove_diacritics:
            expected_remove_map += "M"
        if self.remove_symbols:
            expected_remove_map += "S"
        if self.remove_punctuation:
            expected_remove_map += "P"
        if self.remove_map != expected_remove_map:
            raise ValueError(
                "cannot export config after the derived remove_map was modified"
            )
        if self._preserve_punctuation != frozenset(self.preserve_punctuation):
            raise ValueError(
                "cannot export config after the derived punctuation allowlist was modified"
            )
        if self._preserve_symbols != frozenset(self.preserve_symbols):
            raise ValueError(
                "cannot export config after the derived symbol allowlist was modified"
            )
        expected_annotation_keys = tuple(
            sorted(self.annotation_replacements or {}, key=lambda key: (-len(key), key))
        )
        if self._annotation_keys != expected_annotation_keys:
            raise ValueError(
                "cannot export config after annotation mapping keys changed at runtime"
            )
        config = {
            "remove_punctuation": self.remove_punctuation,
            "remove_symbols": self.remove_symbols,
            "remove_diacritics": self.remove_diacritics,
            "split_chars": self.split_chars,
            "normalize_apostrophes": self.normalize_apostrophes,
            "lowercase": self.lowercase,
            "remove_bracketed_content": self.remove_bracketed_content,
            "remove_parenthesized_content": self.remove_parenthesized_content,
            "unicode_normalization": self.unicode_normalization,
            "remove_fillers": self.remove_fillers_enabled,
            "preserve_punctuation": self.preserve_punctuation,
            "preserve_symbols": self.preserve_symbols,
            "annotation_replacements": (
                None
                if self.annotation_replacements is None
                else dict(self.annotation_replacements)
            ),
        }
        try:
            json.dumps(config, ensure_ascii=False)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "basic normalizer constructor settings must be JSON-compatible"
            ) from error
        return config

    def _get_shared_config(self) -> dict[str, object]:
        """Return the shared non-English option set for config round trips."""
        config = self._get_base_config()
        config.update(
            {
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
                "standardize_numbers_words_to_digits": (
                    self.standardize_numbers_words_to_digits
                ),
                "standardize_numbers_digits_to_words": (
                    self.standardize_numbers_digits_to_words
                ),
                "canonicalize_number_words": self.canonicalize_number_words_enabled,
                "currency_ambiguity_policy": self.currency_ambiguity_policy,
                "measurement_mode": self.measurement_mode,
                "range_mode": self.range_mode,
                "date_order": self.date_order,
                "time_mode": self.time_mode,
                "fraction_mode": self.fraction_mode,
                "year_mode": self.year_mode,
                "digit_sequence_mode": self.digit_sequence_mode,
                "lowercase_generated_units": self.lowercase_generated_units,
            }
        )
        return config

    def get_config(self) -> dict[str, object]:
        """Return JSON-compatible constructor settings for this normalizer."""
        if type(self) is BasicTextNormalizer:
            return self._get_shared_config()
        if self._constructor_config is None:
            raise NotImplementedError(
                f"configuration export is unavailable for {type(self).__name__}"
            )
        if tuple(self.fillers) != self._initial_fillers:
            raise ValueError(
                f"cannot export config after {type(self).__name__} filler rules changed"
            )
        for name, initial_value in self._initial_language_state.items():
            if getattr(self, name) != initial_value:
                raise ValueError(
                    f"cannot export config after {type(self).__name__} option "
                    f"{name!r} changed at runtime"
                )
        if _number_normalizer_state(self) != self._initial_number_normalizer_state:
            raise ValueError(
                "cannot export config after a language number normalizer or its "
                "rules were modified at runtime"
            )
        config = copy.deepcopy(self._constructor_config)
        # Base options are authoritative even when an older child constructor
        # exposes them only through **kwargs.
        shared = self._get_shared_config()
        config.update(shared)
        try:
            json.dumps(config, ensure_ascii=False)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{type(self).__name__} constructor settings must be JSON-compatible"
            ) from error
        return config

    def normalize_with_diagnostics(self, text: str) -> NormalizationResult:
        """Normalize text and return events for supported transformations.

        Args:
            text: Input text to normalize.

        Returns:
            The normalized text and events collected during this call.
        """
        if not self._supports_diagnostics:
            raise NotImplementedError(
                f"diagnostics are not implemented for {type(self).__name__}"
            )
        return collect_diagnostics(self, text)

    @staticmethod
    def add_wer_class_args(parser, prefix: str | None = None) -> None:
        """Register shared WER settings, using Hyperion's nested-parser style."""
        BasicTextNormalizer._add_task_class_args(parser, prefix, "wer")

    @staticmethod
    def add_asr_class_args(parser, prefix: str | None = None) -> None:
        """Register shared ASR-target settings."""
        BasicTextNormalizer._add_task_class_args(parser, prefix, "asr")

    @staticmethod
    def add_tts_class_args(parser, prefix: str | None = None) -> None:
        """Register shared TTS-frontend settings."""
        BasicTextNormalizer._add_task_class_args(parser, prefix, "tts")

    @staticmethod
    def _add_task_class_args(parser, prefix: str | None, task: str) -> None:
        from jsonargparse import ActionParser, ActionYesNo, ArgumentParser

        if prefix is not None:
            outer_parser = parser
            parser = ArgumentParser(prog="")
        defaults = {
            "standardize_numbers_words_to_digits": False,
            "standardize_numbers_digits_to_words": task != "tts",
            "remove_fillers": False,
            "remove_punctuation": task != "tts",
            "remove_symbols": task != "tts",
            "remove_diacritics": False,
            "split_chars": False,
            "normalize_apostrophes": True,
            "lowercase": task != "tts",
            "remove_bracketed_content": task == "wer",
            "remove_parenthesized_content": task == "wer",
            "use_replacers": True,
            "expand_contractions": task == "wer",
            "expand_abbreviations": task == "wer",
            "normalize_colloquialisms": task == "wer",
            "canonicalize_word_forms": task == "wer",
            "normalize_filler_spellings": task == "wer",
            "normalize_spellings": task == "wer",
            "contraction_spacing": True,
            "canonicalize_number_words": False,
            "lowercase_generated_units": True,
        }
        bool_options = (
            "standardize_numbers_words_to_digits",
            "standardize_numbers_digits_to_words",
            "remove_fillers",
            "remove_punctuation",
            "remove_symbols",
            "remove_diacritics",
            "split_chars",
            "normalize_apostrophes",
            "lowercase",
            "remove_bracketed_content",
            "remove_parenthesized_content",
            "use_replacers",
            "expand_contractions",
            "expand_abbreviations",
            "normalize_colloquialisms",
            "canonicalize_word_forms",
            "normalize_filler_spellings",
            "normalize_spellings",
            "contraction_spacing",
            "protect_urls",
            "protect_emails",
            "protect_versions",
            "canonicalize_number_words",
            "lowercase_generated_units",
        )
        for name in bool_options:
            parser.add_argument(
                "--" + name.replace("_", "-"),
                action=ActionYesNo,
                default=defaults.get(name, False),
            )
        choices = {
            "unicode-normalization": (
                "NFKC" if task == "wer" else "NFC",
                ["none", "NFC", "NFKD", "NFKC"],
            ),
            "contraction-expansion-mode": (
                "legacy" if task == "wer" else "conservative",
                ["legacy", "conservative"],
            ),
            "abbreviation-expansion-mode": (
                "legacy" if task == "wer" else "conservative",
                ["legacy", "conservative"],
            ),
            "whitespace-policy": (
                "collapse",
                ["collapse", "preserve_lines", "preserve_paragraphs"],
            ),
            "invisible-character-policy": (
                "preserve",
                ["preserve", "normalize", "remove"],
            ),
            "markup-policy": ("plain", ["plain", "preserve", "reject"]),
            "measurement-mode": ("preserve", ["preserve", "verbalize"]),
            "currency-ambiguity-policy": ("legacy", ["legacy", "conservative"]),
            "range-mode": ("preserve", ["preserve", "to"]),
            "date-order": ("none", ["none", "YMD", "MDY", "DMY"]),
            "time-mode": ("preserve", ["preserve", "12_hour", "24_hour"]),
            "fraction-mode": ("preserve", ["preserve", "common"]),
            "year-mode": ("preserve", ["preserve", "contextual"]),
            "digit-sequence-mode": ("cardinal", ["cardinal", "digits"]),
        }
        for name, (default, options) in choices.items():
            parser.add_argument("--" + name, default=default, choices=options)
        parser.add_argument(
            "--preserve-punctuation", default="'" if task == "asr" else ""
        )
        parser.add_argument("--preserve-symbols", default="")
        parser.add_argument(
            "--annotation-replacements", default=None, type=dict[str, str]
        )
        parser.add_argument("--protected-literals", default=[], type=list[str])
        if prefix is not None:
            outer_parser.add_argument("--" + prefix, action=ActionParser(parser=parser))

    @staticmethod
    def _copy_annotation_replacements(
        replacements: Mapping[str, str] | None,
    ) -> dict[str, str] | None:
        """Validate and copy a literal annotation-to-output mapping.

        Args:
            replacements: Mapping from complete annotation strings to output.

        Returns:
            An independent plain dictionary, or None.

        Raises:
            TypeError: If the mapping or any key/value has the wrong type.
            ValueError: If any annotation key is empty.
        """
        if replacements is None:
            return None
        if not isinstance(replacements, Mapping):
            raise TypeError("annotation_replacements must be a mapping or None")
        result = {}
        for key, value in replacements.items():
            if not isinstance(key, str):
                raise TypeError("annotation_replacements keys must be strings")
            if not key:
                raise ValueError("annotation_replacements keys must not be empty")
            if not isinstance(value, str):
                raise TypeError("annotation_replacements values must be strings")
            result[key] = value
        return result

    def _protect_annotation_replacements(self, text: str) -> tuple[str, dict[str, str]]:
        """Protect configured annotations using unique markers for this call.

        Matching uses a Unicode-normalized view while text outside recognized
        annotations retains its original spelling. Markers keep canonical
        replacements safe from later text and number normalization.

        Args:
            text: Original transcript.

        Returns:
            Text with recognized annotations protected and a local marker map.
        """
        if not self._annotation_keys:
            return text, {}

        normalized_parts = []
        source_spans = []
        source_offset = 0
        for cluster in regex.findall(r"\X", text, regex.U):
            normalized_cluster = self._normalize_unicode(cluster)
            normalized_parts.append(normalized_cluster)
            source_spans.extend(
                [(source_offset, source_offset + len(cluster))]
                * len(normalized_cluster)
            )
            source_offset += len(cluster)
        normalized_text = "".join(normalized_parts)

        matches = []
        normalized_offset = 0
        last_source_end = 0
        while normalized_offset < len(normalized_text):
            key = next(
                (
                    candidate
                    for candidate in self._annotation_keys
                    if normalized_text.startswith(candidate, normalized_offset)
                ),
                None,
            )
            if key is None:
                normalized_offset += 1
                continue

            source_start = source_spans[normalized_offset][0]
            source_end = source_spans[normalized_offset + len(key) - 1][1]
            if source_start >= last_source_end:
                matches.append(
                    (source_start, source_end, self.annotation_replacements[key])
                )
                last_source_end = source_end
            normalized_offset += len(key)

        if not matches:
            return text, {}

        annotation_replacements = self.annotation_replacements or {}
        reserved = (
            text
            + "".join(annotation_replacements.keys())
            + "".join(annotation_replacements.values())
        )
        markers = []
        marker_codepoints = chain(range(0xF0000, 0xFFFFE), range(0x100000, 0x10FFFE))
        for codepoint in marker_codepoints:
            marker = chr(codepoint)
            if marker not in reserved:
                markers.append(marker)
                if len(markers) == len(matches):
                    break
        if len(markers) != len(matches):
            raise ValueError("too many annotations to protect in one transcript")

        protected = {}
        for (start, end, replacement), marker in reversed(list(zip(matches, markers))):
            register_annotation(marker, text[start:end], replacement, (start, end))
            text = text[:start] + f" {marker} " + text[end:]
            protected[marker] = replacement
        return text, protected

    @staticmethod
    def _restore_annotation_replacements(
        text: str, protected: Mapping[str, str]
    ) -> str:
        """Restore surviving markers as canonical, space-delimited fragments."""
        for marker, replacement in protected.items():
            resolve_annotation(marker, marker in text)
            text = text.replace(marker, f" {replacement} " if replacement else " ")
        return text

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Wrap subclass pipelines to protect and restore configured annotations."""
        super().__init_subclass__(**kwargs)
        is_english = cls.__module__.endswith(".english_text_normalizer")
        if not is_english:
            cls._supports_diagnostics = True
            initializer = cls.__dict__.get("__init__")
            if initializer is not None and not getattr(
                initializer, "_config_wrapped", False
            ):
                signature = inspect.signature(initializer)

                @wraps(initializer)
                def initialize_with_config(self, *args, **init_kwargs):
                    bound = signature.bind(self, *args, **init_kwargs)
                    bound.apply_defaults()
                    initializer(self, *args, **init_kwargs)
                    settings = {}
                    for key, value in bound.arguments.items():
                        if key == "self":
                            continue
                        if (
                            key.startswith("kwargs")
                            or key.startswith("options")
                            or key == "normalizer_options"
                        ):
                            if isinstance(value, Mapping):
                                settings.update(value)
                        elif key not in {"args"}:
                            settings[key] = copy.deepcopy(value)
                    settings.update(self._get_shared_config())
                    self._constructor_config = settings
                    self._configure_number_directions()
                    common = set(_SHARED_TEXT_OPTION_NAMES)
                    self._initial_language_state = {
                        key: copy.deepcopy(getattr(self, key))
                        for key in settings
                        if key not in common and hasattr(self, key)
                    }
                    self._initial_number_normalizer_state = _number_normalizer_state(
                        self
                    )

                initialize_with_config._config_wrapped = True
                cls.__init__ = initialize_with_config
            _expose_common_constructor_signature(cls)
            for task in ("wer", "asr", "tts"):
                setattr(
                    cls,
                    f"add_{task}_class_args",
                    staticmethod(_make_language_arg_adder(cls, task)),
                )
        normalize = cls.__dict__.get("__call__")
        if normalize is None or getattr(normalize, "_annotation_wrapped", False):
            return

        @wraps(normalize)
        def normalize_with_annotations(self, text: str, *args, **call_kwargs):
            if is_english:
                prepared, protected = self._protect_annotation_replacements(text)
                result = normalize(self, prepared, *args, **call_kwargs)
                if protected:
                    result = self._restore_annotation_replacements(
                        result, self._split_protected_values(protected)
                    )
                    result = self._normalize_whitespace(result)
                return result
            markup = _contains_markup(text)
            if markup and self.markup_policy == "reject":
                record_event(
                    "input_rejected",
                    "markup_policy",
                    "detected_markup",
                    text,
                    reason="Markup is not accepted by the configured policy.",
                )
                raise ValueError("markup input is rejected by markup_policy")
            if markup and self.markup_policy == "preserve":
                record_event(
                    "input_preserved",
                    "markup_policy",
                    "detected_markup",
                    text,
                    text,
                    reason="Markup input is returned unchanged to protect its syntax.",
                )
                return text
            prepared, protected = self._protect_annotation_replacements(text)
            prepared, protected_literals = self._protect_literals(prepared)
            prepared, protected_newlines = self._protect_newlines(prepared)
            prepared = self._apply_invisible_character_policy(prepared)
            before_unicode = prepared
            prepared = self._normalize_unicode(prepared)
            if prepared != before_unicode:
                record_event(
                    "character_mapping_applied",
                    "unicode_normalization",
                    self.unicode_normalization,
                    before_unicode,
                    prepared,
                    reason="Configured Unicode normalization form.",
                )
            if self.normalize_apostrophes:
                apostrophes = list(regex.finditer("\u2019", prepared))
                for match in apostrophes:
                    record_event(
                        "character_mapping_applied",
                        "apostrophe_normalization",
                        "right_single_quotation_mark",
                        match.group(),
                        "'",
                        reason="Configured apostrophe normalization.",
                    )
                prepared = self._normalize_apostrophes(prepared)
            if (
                self.canonicalize_number_words_enabled
                and not self.standardize_numbers_words_to_digits
            ):
                numeric = getattr(self, "forward_number_normalizer", None)
                if isinstance(numeric, _DirectionalNumberAdapter):
                    numeric = numeric._normalizer
                canonicalizer = getattr(numeric, "canonicalize_number_words", None)
                implementation = getattr(
                    type(numeric), "canonicalize_number_words", None
                )
                if (
                    canonicalizer is None
                    or getattr(implementation, "__qualname__", "")
                    == "WordToDigitsNumberNormalizer.canonicalize_number_words"
                ):
                    raise NotImplementedError(
                        f"{type(self).__name__} requested canonicalize_number_words, "
                        "but its word-to-digits normalizer does not implement that API"
                    )
                prepared = canonicalizer(prepared)
            result = normalize(self, prepared, *args, **call_kwargs)
            result = self._restore_literals(
                result, self._split_protected_values(protected_literals)
            )
            result = self._restore_newlines(result, protected_newlines)
            if protected:
                result = self._restore_annotation_replacements(
                    result, self._split_protected_values(protected)
                )
            result = self._normalize_whitespace_policy(result)
            if result == "":
                record_event(
                    "empty_output",
                    "finalization",
                    "empty_normalized_text",
                    text,
                    "",
                    reason="Normalization produced an empty transcript.",
                )
            return result

        normalize_with_annotations._annotation_wrapped = True
        cls.__call__ = normalize_with_annotations

    def _configure_number_directions(self) -> None:
        """Apply the shared direction switches to existing number adapters."""
        if type(self).__module__.endswith(".english_text_normalizer"):
            return
        config = self._constructor_config or {}
        reverse_policies = {
            "measurement_mode": self.measurement_mode,
            "range_mode": self.range_mode,
            "date_order": self.date_order,
            "time_mode": self.time_mode,
            "fraction_mode": self.fraction_mode,
            "year_mode": self.year_mode,
            "digit_sequence_mode": self.digit_sequence_mode,
        }
        structured_reading_enabled = (
            self.measurement_mode != "preserve"
            or self.range_mode != "preserve"
            or self.date_order is not None
            or self.time_mode != "preserve"
            or self.fraction_mode != "preserve"
            or self.year_mode != "preserve"
        )
        if structured_reading_enabled:
            reverse_policies["lowercase_generated_units"] = (
                self.lowercase and self.lowercase_generated_units
            )
        directions = (
            (
                "forward_number_normalizer",
                self.standardize_numbers_words_to_digits,
                {"currency_ambiguity_policy": self.currency_ambiguity_policy},
            ),
            (
                "number_normalizer",
                self.standardize_numbers_digits_to_words,
                reverse_policies,
            ),
        )
        seen = set()
        for name, enabled, policies in directions:
            converter = getattr(self, name, None)
            if converter is None:
                continue
            if isinstance(converter, _DirectionalNumberAdapter):
                converter = converter._normalizer
            identity = (id(converter), name)
            if identity in seen:
                continue
            seen.add(identity)
            # A disabled converter is still exposed through the adapter for
            # its numeric-protection helpers, but its reading policies cannot
            # affect this call path and must not create an unnecessary
            # dependency on optional number-layer constructor features.
            configured = (
                self._construct_number_adapter(converter, config, policies)
                if enabled
                else converter
            )
            setattr(self, name, _DirectionalNumberAdapter(configured, enabled))

    def _construct_number_adapter(self, converter, text_config, policies):
        """Recreate a numeric adapter with only options its API explicitly accepts."""
        constructor = type(converter)
        # Number classes may expose inherited policy arguments through their
        # public class signature while wrapping a legacy language initializer.
        # Inspect that public signature instead of the implementation wrapper.
        signature = inspect.signature(constructor)
        parameters = signature.parameters
        needs_reconfiguration = False
        for name, value in policies.items():
            parameter = parameters.get(name)
            if parameter is None:
                if value != _NUMBER_POLICY_DEFAULTS[name]:
                    raise NotImplementedError(
                        f"{type(self).__name__} requested {name}={value!r}, but "
                        f"{constructor.__name__} does not expose that number API option"
                    )
                continue
            current_value = getattr(converter, name, parameter.default)
            if current_value != value:
                needs_reconfiguration = True
        if not needs_reconfiguration:
            return converter
        kwargs = {}
        number_policy_names = set(_NUMBER_POLICY_DEFAULTS) | {
            "canonicalize_number_words"
        }
        for name, parameter in parameters.items():
            if name == "self" or parameter.kind in {
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            }:
                continue
            if name in text_config and name not in number_policy_names:
                kwargs[name] = copy.deepcopy(text_config[name])
        for name, value in policies.items():
            if name in parameters:
                kwargs[name] = value
            elif value != _NUMBER_POLICY_DEFAULTS[name]:
                raise NotImplementedError(
                    f"{type(self).__name__} requested {name}={value!r}, but "
                    f"{constructor.__name__} does not expose that number API option"
                )
        required = [
            name
            for name, parameter in parameters.items()
            if name != "self"
            and parameter.default is inspect.Parameter.empty
            and parameter.kind
            not in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
        ]
        missing = [name for name in required if name not in kwargs]
        if missing:
            # Retain an already language-configured instance if its constructor
            # cannot be reconstructed from public text settings.
            if any(
                policies[name] != _NUMBER_POLICY_DEFAULTS[name] for name in policies
            ):
                raise NotImplementedError(
                    f"cannot apply requested number policies to {constructor.__name__}; "
                    f"its required settings are unavailable: {', '.join(missing)}"
                )
            return converter
        try:
            configured = constructor(**kwargs)
        except TypeError as error:
            raise RuntimeError(
                f"failed to configure {constructor.__name__} using its declared API"
            ) from error
        policy_names = set(_NUMBER_POLICY_DEFAULTS) | {
            "currency_ambiguity_policy",
            "canonicalize_number_words",
        }
        for name, value in vars(converter).items():
            if name not in policy_names:
                setattr(configured, name, copy.deepcopy(value))
        return configured

    def _apply_invisible_character_policy(self, text: str) -> str:
        substitutions = {"\u00ad": "", "\u200b": " "}
        for char, replacement in substitutions.items():
            if char not in text:
                continue
            if self.invisible_character_policy == "preserve":
                continue
            effective_replacement = (
                replacement if self.invisible_character_policy == "normalize" else ""
            )
            updated = text.replace(char, effective_replacement)
            if updated != text:
                record_event(
                    (
                        "character_mapping_applied"
                        if self.invisible_character_policy == "normalize"
                        else "removed_content"
                    ),
                    "invisible_character_policy",
                    f"U+{ord(char):04X}",
                    char,
                    effective_replacement,
                    reason="Configured invisible-character policy.",
                )
            text = updated
        return text

    def _protect_literals(self, text: str) -> tuple[str, dict[str, str]]:
        patterns = []
        if self.protected_literals:
            patterns.extend(
                re.escape(value)
                for value in sorted(self.protected_literals, key=len, reverse=True)
            )
        if self.protect_urls:
            patterns.append(r"https?://[^\s<>]+|www\.[^\s<>]+")
        if self.protect_emails:
            patterns.append(r"[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)+")
        if self.protect_versions:
            patterns.append(r"(?<!\w)v?\d+(?:\.\d+){1,}(?!\w)")
        if not patterns:
            return text, {}
        expression = regex.compile("(?:" + "|".join(patterns) + ")", regex.IGNORECASE)
        matches = list(expression.finditer(text))
        if not matches:
            return text, {}
        reserved = set(text)
        markers = []
        for codepoint in range(0xF0000, 0xFFFFE):
            marker = chr(codepoint)
            if marker not in reserved:
                markers.append(marker)
                if len(markers) == len(matches):
                    break
        if len(markers) != len(matches):
            raise ValueError("too many protected text spans in one transcript")
        protected = {}
        for match, marker in reversed(list(zip(matches, markers))):
            protected[marker] = match.group()
            text = text[: match.start()] + marker + text[match.end() :]
            record_event(
                "text_protected",
                "protected_text",
                "configured_literal_or_structure",
                match.group(),
                match.group(),
                reason="Configured text protection is enabled.",
            )
        return text, protected

    @staticmethod
    def _restore_literals(text: str, protected: Mapping[str, str]) -> str:
        for marker, literal in protected.items():
            text = text.replace(marker, literal)
        return text

    def _split_protected_values(self, protected: Mapping[str, str]) -> dict[str, str]:
        """Split restored fragments without splitting the language output twice.

        Args:
            protected: Call-local marker-to-text mapping.

        Returns:
            A copied mapping whose values honor the configured grapheme policy.
        """
        if not self.split_chars:
            return dict(protected)
        return {
            marker: self._split_text_chars(value) for marker, value in protected.items()
        }

    def _protect_newlines(self, text: str) -> tuple[str, dict[str, str]]:
        """Protect selected line boundaries from legacy whitespace collapsing."""
        if (
            self.whitespace_policy == "collapse"
            or "\n" not in text
            and "\r" not in text
        ):
            return text, {}
        reserved = set(text)
        markers = iter(
            chr(value)
            for value in range(0xF0000, 0xFFFFE)
            if chr(value) not in reserved
        )
        protected = {}
        for newline in ("\r\n", "\r", "\n"):
            if newline not in text:
                continue
            marker = next(markers, None)
            if marker is None:
                raise ValueError("too many line breaks to protect in one transcript")
            text = text.replace(newline, marker)
            protected[marker] = "\n"
        return text, protected

    @staticmethod
    def _restore_newlines(text: str, protected: Mapping[str, str]) -> str:
        for marker in protected:
            text = regex.sub(r"[ \t]*" + re.escape(marker) + r"[ \t]*", "\n", text)
        return text

    @staticmethod
    def _validate_preservation_characters(value: str, name: str, category: str) -> None:
        """Validate an allowlist of literal Unicode category characters."""
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string")
        for char in value:
            if not unicodedata.category(char).startswith(category):
                category_name = "punctuation" if category == "P" else "symbols"
                raise ValueError(
                    f"{name} contains {char!r}, which is not Unicode {category_name}"
                )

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
        for match in regex.finditer(
            rf"(?<!\w)(?:{alternatives})(?!\w)", text, flags=regex.IGNORECASE
        ):
            record_event(
                "removed_content",
                "filler_removal",
                "configured_filler",
                match.group(),
                " ",
                reason="Filler removal is enabled.",
            )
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

    def _remove_delimited_text(self, text: str, delimiters: dict[str, str]) -> str:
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
                    record_event(
                        "removed_content",
                        "annotation_removal",
                        "balanced_delimiters",
                        restore_annotation_sources(text[start : index + 1]),
                        " ",
                        reason="Delimited content removal is enabled.",
                    )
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

    def _normalize_whitespace_policy(self, text: str) -> str:
        """Apply the selected whitespace policy to normalized text."""
        if self.whitespace_policy == "collapse":
            return self._normalize_whitespace(text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if self.whitespace_policy == "preserve_lines":
            return re.sub(r"[\t\f\v ]+", " ", text).strip(" \t\n")
        text = re.sub(r"[\t\f\v ]+", " ", text)
        text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
        return text.strip(" \t\n")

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
            for match in regex.finditer(r"\p{Mn}+", text):
                record_event(
                    "removed_content",
                    "diacritic_removal",
                    "unicode_nonspacing_mark",
                    match.group(),
                    "",
                    reason="Diacritic removal is enabled.",
                )
            mapped = []
            for char in text:
                if char in keep:
                    mapped.append(char)
                elif unicodedata.category(char) == "Mn":
                    continue
                else:
                    replacement = ADDITIONAL_DIACRITICS.get(char, char)
                    if replacement != char:
                        record_event(
                            "character_mapping_applied",
                            "diacritic_removal",
                            "additional_diacritic_mapping",
                            char,
                            replacement,
                            reason="Configured additional character mapping.",
                        )
                    mapped.append(replacement)
            text = "".join(mapped)
        categories_to_remove = (
            self.remove_map.replace("M", "")
            if self.remove_diacritics
            else self.remove_map
        )
        cleaned = []
        pending_removed: list[str] = []
        pending_category = None

        def flush_removed() -> None:
            nonlocal pending_category
            if pending_removed:
                removed = "".join(pending_removed)
                record_event(
                    "removed_content",
                    "character_cleanup",
                    (
                        "unicode_punctuation"
                        if pending_category == "P"
                        else "unicode_symbol"
                    ),
                    removed,
                    " ",
                    reason="Configured Unicode character removal.",
                )
                pending_removed.clear()
                pending_category = None

        for char in text:
            if char in keep:
                flush_removed()
                cleaned.append(char)
                continue

            category = unicodedata.category(char)[0]
            if category == "P" and char in self._preserve_punctuation:
                flush_removed()
                cleaned.append(char)
            elif category == "S" and char in self._preserve_symbols:
                flush_removed()
                cleaned.append(char)
            elif category in categories_to_remove:
                if category == "M":
                    flush_removed()
                    record_event(
                        "removed_content",
                        "diacritic_removal",
                        "unicode_mark",
                        char,
                        "",
                        reason="Configured diacritic removal.",
                    )
                else:
                    if pending_category is not None and pending_category != category:
                        flush_removed()
                    pending_removed.append(char)
                    pending_category = category
                cleaned.append(" ")
            else:
                flush_removed()
                cleaned.append(char)
        flush_removed()
        return "".join(cleaned)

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

        if type(self).__module__.endswith(".english_text_normalizer"):
            text = self._normalize_whitespace(text)
            return regex.sub(
                r"\S+",
                lambda match: " ".join(regex.findall(r"\X", match.group(), regex.U)),
                text,
            )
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
        - Configured annotation matching and protected canonical output
        - Whitespace normalization
        - Optional character splitting

        Args:
            text (str): Input string.

        Returns:
            str: Normalized string.
        """
        original_text = text
        markup = _contains_markup(text)
        if markup and self.markup_policy == "reject":
            record_event(
                "input_rejected",
                "markup_policy",
                "detected_markup",
                text,
                reason="Markup is not accepted by the configured policy.",
            )
            raise ValueError("markup input is rejected by markup_policy")
        if markup and self.markup_policy == "preserve":
            record_event(
                "input_preserved",
                "markup_policy",
                "detected_markup",
                text,
                text,
                reason="Markup input is returned unchanged to protect its syntax.",
            )
            return text
        text, protected_annotations = self._protect_annotation_replacements(text)
        text, protected_literals = self._protect_literals(text)
        text, protected_newlines = self._protect_newlines(text)
        text = self._apply_invisible_character_policy(text)
        text = self._normalize_unicode(text)
        if self.normalize_apostrophes:
            text = self._normalize_apostrophes(text)
        text = self._normalize_case(text)
        text = self._remove_bracketed_text(text)
        text = self._remove_parenthesized_text(text)
        text = self.remove_fillers(text)
        text = self._normalize_case(self._remove_unicode_characters(text))
        text = self._normalize_whitespace(text)
        text = self._split_text_chars(text)
        text = self._restore_literals(
            text, self._split_protected_values(protected_literals)
        )
        text = self._restore_newlines(text, protected_newlines)
        if protected_annotations:
            text = self._restore_annotation_replacements(
                text, self._split_protected_values(protected_annotations)
            )
        text = self._normalize_whitespace_policy(text)
        if text == "":
            record_event(
                "empty_output",
                "finalization",
                "empty_normalized_text",
                original_text,
                "",
                reason="Normalization produced an empty transcript.",
            )
        return text


_SHARED_TEXT_OPTION_NAMES = frozenset(
    name
    for name in inspect.signature(BasicTextNormalizer.__init__).parameters
    if name != "self"
)
