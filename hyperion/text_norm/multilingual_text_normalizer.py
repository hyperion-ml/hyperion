"""Text normalization with a bounded cache of language normalizers."""

import json
from collections import OrderedDict
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any

from .normalization_diagnostics import NormalizationResult
from .text_normalizer import BasicTextNormalizer
from .text_normalizer_factory import TextNormalizerFactory


class MultilingualTextNormalizer:
    """Normalize transcripts with language-specific normalizers on demand.

    Common Unicode-normalization options are shared by every cached normalizer.
    The cache uses least-recently-used eviction when it reaches its size limit.

    Attributes:
        normalizers: Cached normalizers, ordered from least to most recently
            used.
        max_normalizers: Maximum number of normalizers retained in the cache.
        annotation_replacements: Copied mapping passed to every cached
            language normalizer.
    """

    def __init__(
        self,
        remove_punctuation: bool = True,
        remove_symbols: bool = True,
        remove_diacritics: bool = False,
        split_chars: bool = False,
        normalize_apostrophes: bool = True,
        max_normalizers: int = 16,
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
        remove_fillers: bool | None = None,
        normalizer_options: Mapping[str, Mapping[str, Any]] | None = None,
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
        protected_literals: list[str] | tuple[str, ...] | None = None,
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
        """Initialize the shared normalization options and cache limit.

        Args:
            remove_punctuation: Remove punctuation from normalized text.
            remove_symbols: Remove symbols from normalized text.
            preserve_punctuation: Literal Unicode punctuation code points to
                retain when punctuation removal is enabled. Matching occurs
                after the selected normalizer's Unicode and text processing.
            preserve_symbols: Literal Unicode symbol code points to retain
                when symbol removal is enabled. Matching occurs after the
                selected normalizer's Unicode and text processing.
            annotation_replacements: Copied mapping of literal annotations to
                canonical output; empty values remove annotations.
            remove_diacritics: Remove diacritical marks from normalized text.
            split_chars: Split text into grapheme clusters.
            normalize_apostrophes: Replace U+2019 with ASCII apostrophes.
            lowercase: Convert normalized text to lowercase.
            remove_bracketed_content: Remove text in square or angle brackets.
            remove_parenthesized_content: Remove text in parentheses.
            unicode_normalization: Unicode form: ``none``, ``NFC``, ``NFKD``, or
                ``NFKC``; overridden by ``remove_diacritics``.
            use_replacers: Apply the English regex substitution dictionary.
                Ignored for other languages.
            expand_contractions: Expand English contractions; ignored for
                other languages and when ``use_replacers`` is false.
            expand_abbreviations: Expand English abbreviations; ignored for
                other languages and when ``use_replacers`` is false.
            normalize_colloquialisms: Normalize English colloquial forms;
                ignored for other languages and when ``use_replacers`` is false.
            canonicalize_word_forms: Normalize common English word forms;
                ignored for other languages and when ``use_replacers`` is false.
            normalize_filler_spellings: Canonicalize English filler spellings;
                ignored for other languages and when ``use_replacers`` is false.
            normalize_spellings: Apply British-to-American spelling conversion
                for English; ignored for other languages and independent of
                ``use_replacers``.
            contraction_expansion_mode: Select ``legacy`` or ``conservative``
                English contraction rules. Conservative mode preserves
                ambiguous forms such as ``he's ready``. Defaults to ``legacy``
                and is ignored for other languages.
            abbreviation_expansion_mode: Select ``legacy`` or ``conservative``
                English abbreviation rules. Conservative mode expands dotted
                ``Mr.`` and ``Mrs.`` only before a following name token.
                Defaults to ``legacy`` and is ignored for other languages.
            remove_fillers: Override filler removal for cached normalizers.
                None keeps each language class's default.
            max_normalizers: Maximum number of language normalizers to cache.
                The least recently used entry is evicted when the limit is
                exceeded.
            normalizer_options: Optional constructor options keyed by language
                code or name, for language-specific policies such as
                ``{"srp": {"script": "latin"}, "cym": {"system": "vigesimal"}}``.
                These options apply consistently whenever that language's cached
                normalizer is created. Shared text-normalization options above
                cannot be overridden here.

        Raises:
            TypeError: If ``max_normalizers`` is not an integer.
            ValueError: If ``max_normalizers`` is not positive.
        """
        if not isinstance(max_normalizers, int) or isinstance(max_normalizers, bool):
            raise TypeError("max_normalizers must be an integer")
        if max_normalizers < 1:
            raise ValueError("max_normalizers must be greater than zero")

        self.max_normalizers = max_normalizers
        self.annotation_replacements = (
            BasicTextNormalizer._copy_annotation_replacements(annotation_replacements)
        )
        self._initial_annotation_replacements = deepcopy(self.annotation_replacements)
        self.split_chars = split_chars
        self.normalizers: OrderedDict[
            tuple[str, str | None, str | None], Callable[[str], str]
        ] = OrderedDict()
        self._normalizer_initial_configs: dict[
            tuple[str, str | None, str | None], dict[str, Any]
        ] = {}
        self._normalizer_kwargs = {
            "remove_punctuation": remove_punctuation,
            "remove_symbols": remove_symbols,
            "preserve_punctuation": preserve_punctuation,
            "preserve_symbols": preserve_symbols,
            "annotation_replacements": self.annotation_replacements,
            "remove_diacritics": remove_diacritics,
            "split_chars": split_chars,
            "normalize_apostrophes": normalize_apostrophes,
            "lowercase": lowercase,
            "remove_bracketed_content": remove_bracketed_content,
            "remove_parenthesized_content": remove_parenthesized_content,
            "unicode_normalization": unicode_normalization,
            "use_replacers": use_replacers,
            "expand_contractions": expand_contractions,
            "expand_abbreviations": expand_abbreviations,
            "normalize_colloquialisms": normalize_colloquialisms,
            "canonicalize_word_forms": canonicalize_word_forms,
            "normalize_filler_spellings": normalize_filler_spellings,
            "remove_fillers": remove_fillers,
            "normalize_spellings": normalize_spellings,
            "contraction_expansion_mode": contraction_expansion_mode,
            "abbreviation_expansion_mode": abbreviation_expansion_mode,
            "contraction_spacing": contraction_spacing,
            "whitespace_policy": whitespace_policy,
            "invisible_character_policy": invisible_character_policy,
            "markup_policy": markup_policy,
            "protect_urls": protect_urls,
            "protect_emails": protect_emails,
            "protect_versions": protect_versions,
            "protected_literals": list(protected_literals or ()),
            "standardize_numbers_words_to_digits": standardize_numbers_words_to_digits,
            "standardize_numbers_digits_to_words": standardize_numbers_digits_to_words,
            "canonicalize_number_words": canonicalize_number_words,
            "currency_ambiguity_policy": currency_ambiguity_policy,
            "measurement_mode": measurement_mode,
            "range_mode": range_mode,
            "date_order": date_order,
            "time_mode": time_mode,
            "fraction_mode": fraction_mode,
            "year_mode": year_mode,
            "digit_sequence_mode": digit_sequence_mode,
            "lowercase_generated_units": lowercase_generated_units,
        }
        # Reuse the concrete base validator so direct and multilingual
        # construction accept and reject exactly the same shared settings.
        BasicTextNormalizer(**self._normalizer_kwargs)
        self._normalizer_options: dict[str, dict[str, Any]] = {}
        if normalizer_options is not None and not isinstance(
            normalizer_options, Mapping
        ):
            raise TypeError("normalizer_options must be a language-to-options mapping")
        for language, options in (normalizer_options or {}).items():
            if not isinstance(language, str):
                raise TypeError("normalizer_options keys must be language strings")
            if not isinstance(options, Mapping):
                raise TypeError(
                    f"normalizer options for {language!r} must be a mapping"
                )
            if any(not isinstance(name, str) for name in options):
                raise TypeError(
                    f"normalizer option names for {language!r} must be strings"
                )
            language_code = TextNormalizerFactory._to_alpha3(language)
            if language_code == "nor":
                language_code = "nob"
            if language_code == "fil":
                language_code = "tgl"
            if language_code in self._normalizer_options:
                raise ValueError(
                    f"normalizer_options contains duplicate aliases for {language_code!r}"
                )
            conflicts = self._normalizer_kwargs.keys() & options.keys()
            if conflicts:
                conflict_list = ", ".join(sorted(conflicts))
                raise ValueError(
                    "normalizer_options cannot override shared options: "
                    f"{conflict_list}"
                )
            routing_options = {"language", "dialect", "dialect_detail"} & options.keys()
            if routing_options:
                option_list = ", ".join(sorted(routing_options))
                raise ValueError(
                    "normalizer_options cannot override routing options: "
                    f"{option_list}"
                )
            self._normalizer_options[language_code] = deepcopy(dict(options))

    @staticmethod
    def add_class_args(parser, prefix: str | None = None) -> None:
        """Register multilingual and shared text-normalization options.

        Args:
            parser: Parser receiving the options.
            prefix: Optional Hyperion nested-parser namespace.
        """
        from jsonargparse import ActionParser, ArgumentParser

        if prefix is not None:
            outer_parser = parser
            parser = ArgumentParser(prog="")
        TextNormalizerFactory.add_class_args(parser)
        parser.add_argument(
            "--max-normalizers",
            type=int,
            default=16,
            help="Maximum number of language normalizers retained in the LRU cache",
        )
        parser.add_argument(
            "--normalizer-options",
            type=dict[str, dict[str, Any]],
            default={},
            help="Language-keyed JSON/YAML options for language-specific policies",
        )
        if prefix is not None:
            outer_parser.add_argument("--" + prefix, action=ActionParser(parser=parser))

    def __call__(
        self,
        text: str,
        language: str,
        dialect: str | None = None,
        dialect_detail: str | None = None,
    ) -> str:
        """Normalize text using the requested language and optional locale.

        Args:
            text: Transcript to normalize.
            language: Language code, language name, or recognized locale.
            dialect: Optional ``languagecode-countrycode`` locale tag.
            dialect_detail: Optional language-specific variant, such as
                ``south`` for Vietnamese number words.

        Returns:
            The normalized transcript.
        """
        normalizer = self._get_normalizer(language, dialect, dialect_detail)
        return normalizer(text)

    def get_config(self) -> dict[str, Any]:
        """Return copied constructor arguments, excluding cache state.

        Returns:
            JSON-compatible constructor settings for recreating the wrapper.
        """
        if (
            self.normalizers
            and self.annotation_replacements != self._initial_annotation_replacements
        ):
            raise ValueError(
                "cannot export config after annotation replacements changed while "
                "language normalizers were cached"
            )
        for key, cached in self.normalizers.items():
            if cached.get_config() != self._normalizer_initial_configs.get(key):
                raise ValueError(
                    "cannot export config after a cached language normalizer was "
                    "customized independently of the multilingual constructor"
                )
        config = {
            **deepcopy(self._normalizer_kwargs),
            "normalizer_options": deepcopy(self._normalizer_options),
            "max_normalizers": self.max_normalizers,
        }
        try:
            json.dumps(config, ensure_ascii=False)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "multilingual normalizer options must be JSON-compatible to export config"
            ) from error
        return config

    def normalize_with_diagnostics(
        self,
        text: str,
        language: str,
        dialect: str | None = None,
        dialect_detail: str | None = None,
    ) -> NormalizationResult:
        """Normalize text with events from the selected language normalizer.

        Args:
            text: Input text to normalize.
            language: Language code, locale, or recognized language name.
            dialect: Optional locale tag passed to language selection.
            dialect_detail: Optional language-specific variant description.

        Returns:
            The normalized text and events collected for the selected language.

        Raises:
            NotImplementedError: If the selected normalizer has no diagnostic
                implementation.
        """
        normalizer = self._get_normalizer(language, dialect, dialect_detail)
        if not getattr(normalizer, "_supports_diagnostics", False):
            raise NotImplementedError(
                "diagnostics are not implemented for language normalizer "
                f"{type(normalizer).__name__} ({language!r})"
            )
        return normalizer.normalize_with_diagnostics(text)

    def _get_normalizer(
        self,
        language: str,
        dialect: str | None,
        dialect_detail: str | None,
    ):
        """Fetch or create the cached normalizer for one language variant.

        Args:
            language: Language code, locale, or recognized language name.
            dialect: Optional locale tag.
            dialect_detail: Optional language-specific variant description.

        Returns:
            The cached or newly created language normalizer.
        """
        key = self._cache_key(language, dialect, dialect_detail)
        normalizer = self.normalizers.get(key)
        if normalizer is None:
            normalizer = TextNormalizerFactory.create(
                language,
                dialect=dialect,
                dialect_detail=dialect_detail,
                **self._normalizer_kwargs,
                **self._normalizer_options.get(key[0], {}),
            )
            self.normalizers[key] = normalizer
            self._normalizer_initial_configs[key] = deepcopy(normalizer.get_config())
            if len(self.normalizers) > self.max_normalizers:
                evicted_key, _ = self.normalizers.popitem(last=False)
                self._normalizer_initial_configs.pop(evicted_key, None)
        else:
            self.normalizers.move_to_end(key)
        return normalizer

    @staticmethod
    def _cache_key(
        language: str,
        dialect: str | None,
        dialect_detail: str | None = None,
    ) -> tuple[str, str | None, str | None]:
        """Return a canonical cache key for the effective normalizer policy."""
        language_code = TextNormalizerFactory._to_alpha3(language)
        if language_code == "fil":
            # Filipino is accepted as an alias for the Tagalog normalizer;
            # share the same cached instance and per-language options.
            language_code = "tgl"
        dialect_value = dialect
        if dialect_value is None and "-" in language.strip():
            dialect_value = language
        detail_key = (
            dialect_detail.strip().lower().replace("_", "-") if dialect_detail else None
        )

        if language_code == "vie":
            vietnamese_detail_aliases = {
                "north": "north",
                "northern": "north",
                "vi-north": "north",
                "vi-northern": "north",
                "vie-vnm-hanoi": "north",
                "south": "south",
                "southern": "south",
                "vi-south": "south",
                "vi-southern": "south",
                "vie-vnm-southern-vietnam": "south",
                "vie-vnm-saigon": "south",
                "central": "central",
                "central-vietnam": "central",
                "vi-central": "central",
                "vi-central-vietnam": "central",
                "vie-vnm-central-vietnam": "central",
            }
            detail_key = vietnamese_detail_aliases.get(detail_key, detail_key)
            if detail_key is None:
                detail_key = "north"

        if language_code in {"nor", "nob", "nno"}:
            if dialect_value:
                language_code = TextNormalizerFactory._to_alpha3(dialect_value)
            if language_code == "nor":
                language_code = "nob"
            locale_key = (
                dialect_value.strip().lower().replace("_", "-")
                if dialect_value
                else None
            )
            return language_code, locale_key, detail_key

        if language_code == "por":
            locale_key = "pt"
            if dialect_value:
                locale_key = dialect_value.strip().lower().replace("_", "-")
                if locale_key in {"pt-br", "por-bra"}:
                    locale_key = "br"
                elif locale_key in {"pt-pt", "por-prt"}:
                    locale_key = "pt"
            return language_code, locale_key, detail_key

        if language_code == "pan":
            locale_key = None
            if dialect_value:
                locale_key = dialect_value.strip().lower().replace("_", "-")
                region = locale_key.rsplit("-", maxsplit=1)[-1]
                if region in {"in", "ind", "india"}:
                    locale_key = "IN"
                elif region in {"pk", "pak", "pakistan"}:
                    locale_key = "PK"
            return language_code, locale_key, detail_key

        if language_code in {"spa", "jpn", "zho", "swe", "dan", "fao"}:
            locale_key = (
                dialect_value.strip().lower().replace("_", "-")
                if dialect_value
                else None
            )
            return language_code, locale_key, detail_key

        return language_code, None, detail_key
