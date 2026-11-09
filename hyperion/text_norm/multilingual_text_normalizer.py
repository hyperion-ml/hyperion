"""Text normalization with a bounded cache of language normalizers."""

from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any

from .text_normalizer_factory import TextNormalizerFactory


class MultilingualTextNormalizer:
    """Normalize transcripts with language-specific normalizers on demand.

    Common Unicode-normalization options are shared by every cached normalizer.
    The cache uses least-recently-used eviction when it reaches its size limit.

    Attributes:
        normalizers: Cached normalizers, ordered from least to most recently
            used.
        max_normalizers: Maximum number of normalizers retained in the cache.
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
        remove_fillers: bool | None = None,
        normalizer_options: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """Initialize the shared normalization options and cache limit.

        Args:
            remove_punctuation: Remove punctuation from normalized text.
            remove_symbols: Remove symbols from normalized text.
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
        self.split_chars = split_chars
        self.normalizers: OrderedDict[
            tuple[str, str | None, str | None], Callable[[str], str]
        ] = OrderedDict()
        self._normalizer_kwargs = {
            "remove_punctuation": remove_punctuation,
            "remove_symbols": remove_symbols,
            "remove_diacritics": remove_diacritics,
            "split_chars": split_chars,
            "normalize_apostrophes": normalize_apostrophes,
            "lowercase": lowercase,
            "remove_bracketed_content": remove_bracketed_content,
            "remove_parenthesized_content": remove_parenthesized_content,
            "unicode_normalization": unicode_normalization,
            "use_replacers": use_replacers,
            "remove_fillers": remove_fillers,
        }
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
            self._normalizer_options[language_code] = dict(options)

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
            if len(self.normalizers) > self.max_normalizers:
                self.normalizers.popitem(last=False)
        else:
            self.normalizers.move_to_end(key)

        return normalizer(text)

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
