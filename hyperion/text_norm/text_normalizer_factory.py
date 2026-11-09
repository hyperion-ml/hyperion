"""Factory for language-specific transcript normalizers."""

from __future__ import annotations

import inspect
import sys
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
            remove_fillers: Override filler removal. None keeps the selected
                class's default: enabled for English and disabled in the base.
            **kwargs: Options forwarded to the selected normalizer.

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

        if language_code == "eng":
            kwargs["use_replacers"] = use_replacers
        if remove_fillers is not None:
            kwargs["remove_fillers"] = remove_fillers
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
            help="Apply English regex substitutions, including contraction expansion",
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
