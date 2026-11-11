"""Factory for language-specific transcript normalizers."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import langcodes

if TYPE_CHECKING:
    from jsonargparse import ArgumentParser


class TextNormalizerFactory:
    """Create text normalizers from language codes and locale metadata.

    Attributes:
        normalizers: Mapping from ISO 639-3 language codes to normalizer classes.
    """

    normalizers: dict[str, type]

    @staticmethod
    def _to_alpha3(language: str) -> str:
        """Resolve an ISO code, locale, or language name to ISO 639-3."""
        value = language.strip().replace("_", "-")
        direct_code = value.lower()
        if len(direct_code) == 3 and direct_code in TextNormalizerFactory.normalizers:
            return direct_code
        try:
            return langcodes.Language.get(value).to_alpha3().lower()
        except (LookupError, ValueError):
            try:
                return langcodes.find(value).to_alpha3().lower()
            except (LookupError, ValueError, ModuleNotFoundError) as error:
                raise ValueError(
                    f"unrecognized language or locale: {language!r}"
                ) from error

    @classmethod
    def create(
        cls,
        language: str,
        dialect: str | None = None,
        dialect_detail: str | None = None,
        use_replacers: bool = True,
        remove_fillers: bool | None = None,
        expand_contractions: bool = True,
        expand_abbreviations: bool = True,
        normalize_colloquialisms: bool = True,
        canonicalize_word_forms: bool = True,
        normalize_filler_spellings: bool = True,
        normalize_spellings: bool = True,
        contraction_expansion_mode: str = "legacy",
        abbreviation_expansion_mode: str = "legacy",
        annotation_replacements: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Create a normalizer for a language.

        Args:
            language: ISO 639-3 code, another recognized ISO language code, a
                locale tag, or a language name.
            dialect: Optional ``languagecode-countrycode`` locale tag. It must
                identify the same language as ``language``. For Norwegian,
                ``nb-NO`` selects Bokmål and ``nn-NO`` selects Nynorsk; a
                Norwegian country locale also resolves ``kr`` as NOK, a
                Swedish country locale resolves it as SEK, and a Danish
                country locale resolves it as DKK; a Serbian Bosnia and
                Herzegovina locale resolves ``KM`` as BAM. For
                Portuguese, the locale selects regional number words; for
                Punjabi, it resolves rupee symbols; for Japanese, it resolves
                ``¥`` as JPY; and for Chinese, it resolves ``¥``/``￥`` as CNY
                for a mainland-China locale. A Faroese country locale resolves
                ``kr`` as DKK only for the Faroe Islands or Denmark. A Haitian
                country locale resolves ``G`` as HTG.
            dialect_detail: Optional language-specific variant description,
                such as ``south`` or ``vie-vnm-central-vietnam`` for Vietnamese
                number words. It overrides locale-based number-word selection
                when supported.
            use_replacers: Apply the English regex substitution dictionary.
                Ignored for other languages.
            expand_contractions: Expand English contractions; ignored for
                other languages and when ``use_replacers`` is false.
            expand_abbreviations: Expand English titles; ignored for other
                languages and when ``use_replacers`` is false.
            normalize_colloquialisms: Normalize English colloquial forms;
                ignored for other languages and when ``use_replacers`` is false.
            canonicalize_word_forms: Normalize common English word forms;
                ignored for other languages and when ``use_replacers`` is false.
            normalize_filler_spellings: Canonicalize English filler spellings;
                ignored for other languages and when ``use_replacers`` is false.
            normalize_spellings: Apply British-to-American spelling conversion;
                ignored for other languages and independent of ``use_replacers``.
            contraction_expansion_mode: English contraction rules, either
                ``legacy`` or ``conservative``; ignored for other languages.
                Conservative mode leaves ambiguous ``'s``/``'d`` forms intact.
            abbreviation_expansion_mode: English abbreviation rules, either
                ``legacy`` or ``conservative``; ignored for other languages.
                Conservative mode expands dotted ``Mr.`` and ``Mrs.`` only
                before a following name token.
            remove_fillers: Override filler removal. None keeps the selected
                class's default: enabled for English and disabled in the base.
            annotation_replacements: Literal annotation strings mapped to
                canonical fragments; empty values remove matched annotations.
            **kwargs: Options forwarded to the selected normalizer, including
                shared cleanup options such as ``preserve_punctuation`` and
                ``preserve_symbols``.

        Returns:
            An instance of the selected language-specific normalizer.

        Raises:
            ValueError: If the language is unknown, unsupported, or conflicts
                with the supplied locale.
        """
        language_code = cls._to_alpha3(language)
        dialect_value = dialect
        if dialect is None and "-" in language.strip():
            dialect_value = language

        dialect_code = None
        if dialect_value:
            dialect_key = dialect_value.strip().lower().replace("_", "-")
            if "-" not in dialect_key:
                raise ValueError(
                    "dialect must be a languagecode-countrycode locale; "
                    "use dialect_detail for language-specific variants"
                )
            dialect_code = cls._to_alpha3(dialect_value)

        norwegian_codes = {"nor", "nob", "nno"}
        if dialect_code is not None:
            conflicting_norwegian_standard = (
                language_code in {"nob", "nno"}
                and dialect_code in {"nob", "nno"}
                and language_code != dialect_code
            )
            same_language = dialect_code == language_code or (
                dialect_code in norwegian_codes and language_code in norwegian_codes
            )
            if not same_language or conflicting_norwegian_standard:
                raise ValueError(
                    f"dialect {dialect!r} does not match language {language!r}"
                )
            if language_code == "nor" and dialect_code in {"nob", "nno"}:
                language_code = dialect_code

        try:
            normalizer_class = cls.normalizers[language_code]
        except KeyError as error:
            raise ValueError(
                f"no text normalizer is registered for language {language!r} "
                f"(ISO 639-3: {language_code})"
            ) from error

        # Locale metadata selects the class and can also configure regional
        # number-word or currency policies.
        constructor = inspect.signature(normalizer_class.__init__)
        accepts_detail = "dialect" in constructor.parameters
        if dialect_detail is not None:
            if language_code in {"nob", "nno", "nor"}:
                raise ValueError(
                    "Norwegian written standard is selected by language or locale, "
                    "not dialect_detail"
                )
            if not accepts_detail:
                raise ValueError(
                    f"normalizer for {language!r} does not support dialect_detail"
                )
            kwargs["dialect"] = dialect_detail
        elif dialect_value and language_code in {
            "por",
            "spa",
            "pan",
            "jpn",
            "zho",
        }:
            kwargs["dialect"] = dialect_value
        elif dialect_value and language_code in {
            "nor",
            "nob",
            "nno",
            "swe",
            "dan",
            "fao",
            "hat",
            "ben",
            "srp",
        }:
            kwargs["currency_locale"] = dialect_value

        kwargs.update(
            use_replacers=use_replacers,
            expand_contractions=expand_contractions,
            expand_abbreviations=expand_abbreviations,
            normalize_colloquialisms=normalize_colloquialisms,
            canonicalize_word_forms=canonicalize_word_forms,
            normalize_filler_spellings=normalize_filler_spellings,
            normalize_spellings=normalize_spellings,
            contraction_expansion_mode=contraction_expansion_mode,
            abbreviation_expansion_mode=abbreviation_expansion_mode,
        )
        if remove_fillers is not None:
            kwargs["remove_fillers"] = remove_fillers
        kwargs["annotation_replacements"] = annotation_replacements
        return normalizer_class(**kwargs)

    @staticmethod
    def add_class_args(parser: ArgumentParser, prefix: str | None = None) -> None:
        """Add factory and shared text-normalizer arguments to a CLI parser.

        Args:
            parser: Parser receiving the arguments.
            prefix: Optional namespace for embedding these arguments.
        """
        from jsonargparse import ActionParser, ActionYesNo, ArgumentParser

        if prefix is not None:
            outer_parser = parser
            parser = ArgumentParser(prog="")

        parser.add_argument(
            "--language",
            required=True,
            help="Language code (prefer ISO 639-3, such as eng or por)",
        )
        parser.add_argument(
            "--dialect",
            default=None,
            help=(
                "Optional languagecode-countrycode locale, such as pt-BR, nn-NO, "
                "pa-IN, or pa-PK"
            ),
        )
        parser.add_argument(
            "--dialect-detail",
            default=None,
            help="Optional language-specific variant, such as south for Vietnamese",
        )
        parser.add_argument(
            "--remove-punctuation",
            default=True,
            action=ActionYesNo,
            help="Remove punctuation",
        )
        parser.add_argument(
            "--remove-symbols",
            default=True,
            action=ActionYesNo,
            help="Remove symbols",
        )
        parser.add_argument(
            "--preserve-punctuation",
            default="",
            help=(
                "Literal individual Unicode punctuation code points to retain "
                "when removing punctuation; applies after Unicode normalization "
                "and does not "
                "undo earlier replacements, annotation removal, or number conversion"
            ),
        )
        parser.add_argument(
            "--preserve-symbols",
            default="",
            help=(
                "Literal individual Unicode symbol code points to retain when "
                "removing symbols; "
                "applies after Unicode normalization and does not undo earlier "
                "replacements, annotation removal, or number conversion"
            ),
        )
        parser.add_argument(
            "--annotation-replacements",
            type=dict[str, str],
            default=None,
            help=(
                "JSON/YAML mapping of literal, case-sensitive annotation strings "
                "to canonical output; an empty value removes a match. Explicit "
                "mappings take precedence over generic bracket/parenthesis removal."
            ),
        )
        parser.add_argument(
            "--remove-diacritics",
            default=False,
            action=ActionYesNo,
            help="Remove diacritical marks",
        )
        parser.add_argument(
            "--unicode-normalization",
            default="NFKC",
            choices=["none", "NFC", "NFKD", "NFKC"],
            help=(
                "Unicode normalization form; remove-diacritics forces NFKD "
                "(default: NFKC)"
            ),
        )
        parser.add_argument(
            "--split-chars",
            default=False,
            action=ActionYesNo,
            help="Split text into grapheme clusters",
        )
        parser.add_argument(
            "--normalize-apostrophes",
            default=True,
            action=ActionYesNo,
            help="Normalize U+2019 right apostrophes to ASCII apostrophes",
        )
        parser.add_argument(
            "--lowercase",
            default=True,
            action=ActionYesNo,
            help="Convert transcript text to lowercase",
        )
        parser.add_argument(
            "--use-replacers",
            default=True,
            action=ActionYesNo,
            help="Master switch for English replacements (default: true)",
        )
        parser.add_argument(
            "--expand-contractions",
            default=True,
            action=ActionYesNo,
            help=(
                "Expand forms such as can't (default: true; overridden by "
                "--no_use-replacers)"
            ),
        )
        parser.add_argument(
            "--expand-abbreviations",
            default=True,
            action=ActionYesNo,
            help="Expand titles such as Dr. (default: true; English only)",
        )
        parser.add_argument(
            "--normalize-colloquialisms",
            default=True,
            action=ActionYesNo,
            help="Normalize forms such as gonna (default: true; English only)",
        )
        parser.add_argument(
            "--canonicalize-word-forms",
            default=True,
            action=ActionYesNo,
            help="Canonicalize forms such as okay (default: true; English only)",
        )
        parser.add_argument(
            "--normalize-filler-spellings",
            default=True,
            action=ActionYesNo,
            help=(
                "Map filler spellings such as umm to hmm (default: true; "
                "independent of filler removal)"
            ),
        )
        parser.add_argument(
            "--normalize-spellings",
            default=True,
            action=ActionYesNo,
            help=(
                "Convert British spellings to US spellings (default: true; "
                "independent of English replacements)"
            ),
        )
        parser.add_argument(
            "--contraction-expansion-mode",
            default="legacy",
            choices=["legacy", "conservative"],
            help=(
                "English contraction rule set; conservative preserves ambiguous "
                "forms (default: legacy; used when expansion is enabled)"
            ),
        )
        parser.add_argument(
            "--abbreviation-expansion-mode",
            default="legacy",
            choices=["legacy", "conservative"],
            help=(
                "English abbreviation rule set; conservative expands dotted Mr./Mrs. "
                "before a name (default: legacy; used when expansion is enabled)"
            ),
        )
        parser.add_argument(
            "--remove-fillers",
            default=None,
            action=ActionYesNo,
            help="Remove configured filler tokens (default: language-specific policy)",
        )
        parser.add_argument(
            "--remove-bracketed-content",
            default=True,
            action=ActionYesNo,
            help="Remove text in square or angle brackets",
        )
        parser.add_argument(
            "--remove-parenthesized-content",
            default=True,
            action=ActionYesNo,
            help="Remove text in parentheses",
        )
        for option, default, help_text in (
            (
                "standardize-numbers-words-to-digits",
                False,
                "Convert recognized number words to digits",
            ),
            (
                "standardize-numbers-digits-to-words",
                True,
                "Convert digits to spoken number words",
            ),
            (
                "canonicalize-number-words",
                False,
                "Canonicalize recognized spoken numbers",
            ),
            (
                "contraction-spacing",
                True,
                "Repair supported language-specific contraction spacing",
            ),
            ("protect-urls", False, "Protect URL spans"),
            ("protect-emails", False, "Protect email spans"),
            ("protect-versions", False, "Protect dotted version identifiers"),
            (
                "lowercase-generated-units",
                True,
                "Lowercase generated number units when appropriate",
            ),
        ):
            parser.add_argument(
                "--" + option,
                default=default,
                action=ActionYesNo,
                help=help_text,
            )
        parser.add_argument("--protected-literals", default=[], type=list[str])
        parser.add_argument(
            "--whitespace-policy",
            default="collapse",
            choices=["collapse", "preserve_lines", "preserve_paragraphs"],
        )
        parser.add_argument(
            "--invisible-character-policy",
            default="preserve",
            choices=["preserve", "normalize", "remove"],
        )
        parser.add_argument(
            "--markup-policy", default="plain", choices=["plain", "preserve", "reject"]
        )
        parser.add_argument(
            "--measurement-mode", default="preserve", choices=["preserve", "verbalize"]
        )
        parser.add_argument(
            "--currency-ambiguity-policy",
            default="legacy",
            choices=["legacy", "conservative"],
        )
        parser.add_argument(
            "--range-mode", default="preserve", choices=["preserve", "to"]
        )
        parser.add_argument(
            "--date-order", default="none", choices=["none", "YMD", "MDY", "DMY"]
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
            "--digit-sequence-mode", default="cardinal", choices=["cardinal", "digits"]
        )

        if prefix is not None:
            outer_parser.add_argument(
                "--" + prefix,
                action=ActionParser(parser=parser),
            )

    add_argparse_args = add_class_args


def _build_normalizer_map() -> dict[str, type]:
    """Build the alpha-3 registry from exported normalizer classes."""
    package = sys.modules[__package__]
    normalizers: dict[str, type] = {}
    for normalizer_class in vars(package).values():
        if not inspect.isclass(normalizer_class):
            continue
        if not normalizer_class.__name__.endswith("TextNormalizer"):
            continue
        if normalizer_class.__name__ == "BasicTextNormalizer":
            continue

        codes = normalizer_class.language_alpha3()
        for code in codes if isinstance(codes, list) else [codes]:
            normalizers.setdefault(code, normalizer_class)

    # Keep the concrete classes for the separate Norwegian written standards,
    # and use Bokmål when Whisper's broad `no` code has no locale qualifier.
    normalizers["nob"] = package.NobTextNormalizer
    normalizers["nno"] = package.NnoTextNormalizer
    normalizers["nor"] = package.NobTextNormalizer
    # `fil` is the ISO macrolanguage code often used for Tagalog/Filipino;
    # keep the class's own `tgl` code while accepting the common alias.
    normalizers["fil"] = package.TagalogTextNormalizer
    return normalizers


TextNormalizerFactory.normalizers = _build_normalizer_map()
