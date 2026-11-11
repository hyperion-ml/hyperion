"""Swedish cardinal integers with canonical ``ett`` forms.

References:
https://frageladan.isof.se/faqs/21216
https://frageladan.isof.se/faqs/27138
https://products.innovativelanguage.com/books/findaway_PDFs/Swedish/swedish_2_1_audiobook.pdf
https://soedi.se/filer/pdf/Swedish__A_Comprehensive_Grammar.pdf
https://en.wikipedia.org/wiki/Swedish_grammar#Numerals
https://www.uu.se/institution/fysik-och-astronomi/samverkan/fraga-en-forskare/arkiv/2018-05-18-hur-stort-ar-ett-svart-hal-i-genomsnitt
https://proffs.tarkett.se/sv_SE/node/hur-laser-jag-en-epd-12972
https://frageladan.isof.se/faqs/24030
https://www.svenska.se/SAG.pdf
https://www.isof.se/download/18.17dda5f1791cdbd2873a99/1620030264840/Mynd-skrivreg2014-1.pdf
https://frageladan.isof.se/faqs/21726
https://frageladan.isof.se/faqs/21402
https://www.uu.se/institution/fysik-och-astronomi/samverkan/fraga-en-forskare/arkiv/2018-05-18-hur-stort-ar-ett-svart-hal-i-genomsnitt
https://proffs.tarkett.se/sv_SE/node/hur-laser-jag-en-epd-12972

Parses cardinal integers up to 999,999,999,999, signed values, comma
decimals, percentages, explicit EUR and SEK-code amounts with up to two
fractional digits, and scientific notation. ``kr`` amounts are accepted as SEK
only with an explicit Swedish locale. Decimals with nonzero fractional groups
use cardinal readings; groups containing zero are read digitwise to preserve
precision.
Independent grammar examples validate cardinal forms through 26,587,000,000.
Scientific percentages append ``procent`` to the existing deterministic
scientific-notation reading without evaluating the exponent.
Numeric ordinals use Swedish colon suffixes and are converted through 999;
larger ordinal candidates are preserved.

Numeric ranges use ``från ... till ...``. The Swedish Agency for Language and
Folklore's government writing rules document ``från och med``/``till och med``
for numeric intervals, and Swedish grammar examples attest ``från ... till``:
https://www.isof.se/download/18.17dda5f1791cdbd2873a99/1620030264840/Mynd-skrivreg2014-1.pdf
https://fsi-languages.yojik.eu/languages/FSI/Swedish/Basic/FSI%20-%20Swedish%20Basic%20Course%20-%20Student%20Text.pdf

Simple fractions use a cardinal numerator and the denominator's ordinal stem
plus ``-del`` (plural ``-delar``). ``en halv`` is the conventional half form;
the Swedish Academy Grammar gives ``en hel``, ``två hela``, ``en halv``, and
``två halva`` for denominators one and two:
https://soedi.se/filer/pdf/Swedish__A_Comprehensive_Grammar.pdf
https://svenska.se/SAG.pdf

Clock readings support Swedish colloquial 12-hour forms and international
24-hour forms described in *Swedish: A Comprehensive Grammar*, 4.6.1.1.
Seconds, time zones, malformed suffixes, and times embedded in date-time
expressions are preserved:
https://soedi.se/filer/pdf/Swedish__A_Comprehensive_Grammar.pdf
https://frageladan.isof.se/faqs/22011
"""

import re
import unicodedata
from datetime import date

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)
from .normalization_diagnostics import record_event


class SwedishDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Swedish numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.

    ``date_order`` enables Gregorian dates with ``den``, the sourced Swedish
    ordinal day form, month, and the existing cardinal-year renderer. The
    Swedish Institute for Language and Folklore attests ``den 29 februari``;
    Swedish grammar sources state that dates use an ordinal reading:
    https://www.isof.se/utforska/kunskapsbanker/lar-dig-mer-om-arets-namn-och-handelser/handelser/skottar-och-skottdag
    https://fsi-languages.yojik.eu/languages/FSI/Swedish/Basic/FSI%20-%20Swedish%20Basic%20Course%20-%20Student%20Text.pdf.
    """

    max_value = 999_999_999_999
    _implemented_structured_modes = frozenset(
        {"date", "range_mode", "fraction_mode", "time_mode"}
    )
    _units = ("noll", "ett", "två", "tre", "fyra", "fem", "sex", "sju", "åtta", "nio")
    _teens = (
        "tio",
        "elva",
        "tolv",
        "tretton",
        "fjorton",
        "femton",
        "sexton",
        "sjutton",
        "arton",
        "nitton",
    )
    _tens = {
        2: "tjugo",
        3: "trettio",
        4: "fyrtio",
        5: "femtio",
        6: "sextio",
        7: "sjuttio",
        8: "åttio",
        9: "nittio",
    }
    _NUMERIC_ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<value>\p{Nd}{1,3}):"
        r"(?P<suffix>[ae])(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _NUMERIC_ORDINAL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:(?:SEK|EUR|€|kr\.?|krona|kronor)\s+)?"
        r"\p{Nd}{1,12}:[\p{L}]"
        r"(?:\s*(?:SEK|EUR|€|kr\.?|krona|kronor))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _NUMERIC_DATE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"\p{Nd}{1,2}[./-]\p{Nd}{1,2}[./-]\p{Nd}{4}|"
        r"\p{Nd}{4}-\p{Nd}{2}-\p{Nd}{2})"
        r"(?:[-/][\p{L}\p{M}\p{N}_-]+|T\p{Nd}{1,2}:\p{Nd}{2}(?::\p{Nd}{2})?(?:Z|[+\-]\p{Nd}{2}:?\p{Nd}{2})?|"
        r"[ \t]+\p{Nd}{1,2}:\p{Nd}{2}(?::\p{Nd}{2})?(?:[ \t]*(?:Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}))?)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _RANGE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/])"
        r"(?P<left>[+\-−]?(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}+)?)"
        r"[ \t]*(?P<separator>[-‐‑‒–—―])[ \t]*"
        r"(?P<right>[+\-−]?(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}+)?)"
        r"(?P<unit>[ \t]*(?:%|‰|°[cCfF]|mg|kg|km|m))?"
        r"(?P<suffix>(?:[\p{L}\p{M}\p{N}_-]+|[.,:/+\-−]\p{Nd}[\p{Nd}.,:/+\-−]*))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd}|[ \u00a0\u202f]\p{Nd}{3})",
        flags=regex.IGNORECASE,
    )
    _TIME_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<hour>\p{Nd}+)(?P<separator>[:.])(?P<minute>\p{Nd}+)"
        r"(?P<seconds>:\p{Nd}+(?::\p{Nd}+)*)?"
        r"(?P<period>[ \t]*(?:fm|em|a\.?m\.?|p\.?m\.?))?"
        r"(?P<zone>[ \t]*(?:Z|UTC|GMT|PST|PDT|EST|EDT|CST|CDT|MST|MDT|"
        r"CET|CEST|EET|EEST|BST|IST|JST|AEST|AEDT|[A-Za-z]{2,5}|"
        r"[A-Za-z_]+/[A-Za-z_]+|[+\-]\p{Nd}{2}:?\p{Nd}{2}))?"
        r"(?P<suffix>(?:[-/]?[\p{L}\p{M}\p{N}_]+))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _TIME_RANGE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"\p{Nd}+[:.]\p{Nd}+[ \t]*[-‐‑‒–—―][ \t]*\p{Nd}+[:.]\p{Nd}+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _FRACTION_RANGE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+(?:[/⁄][+\-−]?\p{Nd}+)+"
        r"[-‐‑‒–—―][+\-−]?\p{Nd}+(?:[/⁄][+\-−]?\p{Nd}+)+"
        r"(?:[ \t]*(?:°[cCfF]|mg|kg|km|m))?"
        r"[\p{L}\p{M}\p{N}_/-]*"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _MIXED_FRACTION_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+[ \u00a0\u202f]+[+\-−]?\p{Nd}+[/⁄][+\-−]?\p{Nd}+"
        r"(?:[/⁄][+\-−]?\p{Nd}+)*(?:[ \t]*\p{Sc}|[ \t]+[\p{L}\p{M}_-]+|"
        r"[\p{L}\p{M}_-]+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _FRACTION_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<numerator>\p{Nd}+)(?P<separator>[/⁄])"
        r"(?P<denominator>\p{Nd}+)"
        r"(?P<suffix>(?:[/⁄]\p{Nd}+|[ \t]+(?:mg|kg|km|m)\b|"
        r"[ \t]*\p{Sc}|[\p{L}\p{M}_-]+)?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/⁄]\p{Nd})"
    )
    _ORDINAL_WORDS = {
        1: "första",
        2: "andra",
        3: "tredje",
        4: "fjärde",
        5: "femte",
        6: "sjätte",
        7: "sjunde",
        8: "åttonde",
        9: "nionde",
        10: "tionde",
        11: "elfte",
        12: "tolfte",
        13: "trettonde",
        14: "fjortonde",
        15: "femtonde",
        16: "sextonde",
        17: "sjuttonde",
        18: "artonde",
        19: "nittonde",
        20: "tjugonde",
        21: "tjugoförsta",
        22: "tjugoandra",
        23: "tjugotredje",
        24: "tjugofjärde",
        25: "tjugofemte",
        26: "tjugosjätte",
        27: "tjugosjunde",
        28: "tjugoåttonde",
        29: "tjugonionde",
        30: "trettionde",
        31: "trettioförsta",
    }
    _ORDINAL_UNIT_WORDS = {
        1: "första",
        2: "andra",
        3: "tredje",
        4: "fjärde",
        5: "femte",
        6: "sjätte",
        7: "sjunde",
        8: "åttonde",
        9: "nionde",
    }
    _ORDINAL_TENS_WORDS = {
        2: "tjugonde",
        3: "trettionde",
        4: "fyrtionde",
        5: "femtionde",
        6: "sextionde",
        7: "sjuttionde",
        8: "åttionde",
        9: "nittionde",
    }

    _SEK_AMOUNT_PATTERN = re.compile(
        r"(?<![\w\d])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>SEK)\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:[.,:]\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:[.,:]\d{1,2})?)\s*(?P<suffix>SEK))"
        r"(?![\w\d])",
        flags=re.IGNORECASE,
    )
    _KR_AMOUNT_PATTERN = re.compile(
        r"(?<![\w\d])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>kr)\.?\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:[.,:]\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:[.,:]\d{1,2})?)\s*(?P<suffix>kr)\.?)"
        r"(?![\w\d])",
        flags=re.IGNORECASE,
    )
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"\s*\+\s*\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = (
        BaseNumberNormalizer.scientific_currency_percent_candidate_pattern(
            r"(?:SEK|EUR|€|kr\.?|kronor?)"
        )
    )

    def __init__(self, currency_locale: str | None = None) -> None:
        """Initialize the Swedish number normalizer.

        Args:
            currency_locale: Optional Swedish language-country locale that
                resolves the otherwise ambiguous ``kr`` symbol as SEK.
        """
        parts = (currency_locale or "").lower().replace("_", "-").split("-")
        self._accept_kr_symbol = (
            len(parts) >= 2 and parts[0] in {"sv", "swe"} and parts[-1] in {"se", "swe"}
        )

    def __call__(self, text: str) -> str:
        """Convert supported Swedish numeric expressions in text.

        Args:
            text: Text containing Swedish numeric expressions.

        Returns:
            Text with supported numeric expressions spelled in Swedish.
        """
        text = self._replace_configured_dates(text)
        text = self._replace_fractions(text)
        text = self._replace_times(text)
        text = self._replace_ranges(text)
        text = self._replace_numeric_ordinals(text)
        currency_identifiers = r"SEK|EUR|€|krona|kronor"
        if self._accept_kr_symbol:
            currency_identifiers += r"|kr\.?"
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            currency_identifiers,
            scale_pattern=r"miljon(?:er)?|miljard(?:er)?",
        )
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{self._ARITHMETIC_PATTERN.pattern}|"
                rf"{self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
                rf"{self._NUMERIC_ORDINAL_CANDIDATE_PATTERN.pattern}|"
                rf"{self._NUMERIC_DATE_CANDIDATE_PATTERN.pattern}|"
                rf"{self._RANGE_CANDIDATE_PATTERN.pattern}|"
                rf"{self._FRACTION_RANGE_CANDIDATE_PATTERN.pattern}|"
                rf"{self._MIXED_FRACTION_CANDIDATE_PATTERN.pattern}|"
                rf"{self._TIME_CANDIDATE_PATTERN.pattern}|"
                rf"{self._TIME_RANGE_CANDIDATE_PATTERN.pattern}|"
                rf"{self._FRACTION_CANDIDATE_PATTERN.pattern})",
                flags=(
                    self._ARITHMETIC_PATTERN.flags
                    | self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags
                    | self._NUMERIC_ORDINAL_CANDIDATE_PATTERN.flags
                    | self._NUMERIC_DATE_CANDIDATE_PATTERN.flags
                    | self._RANGE_CANDIDATE_PATTERN.flags
                    | self._FRACTION_RANGE_CANDIDATE_PATTERN.flags
                    | self._MIXED_FRACTION_CANDIDATE_PATTERN.flags
                    | self._TIME_CANDIDATE_PATTERN.flags
                    | self._TIME_RANGE_CANDIDATE_PATTERN.flags
                    | self._FRACTION_CANDIDATE_PATTERN.flags
                ),
            ),
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_scientific_percentages(text)
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="plus",
        )
        text = self._replace_sek_amounts(text)
        if self._accept_kr_symbol:
            text = self._replace_kr_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            negative_word="minus",
            decimal_word="komma",
            percent_words=" procent",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            fractional_reading="cardinal",
            ambiguous_three_digit_fraction=True,
            positive_word="plus",
        )
        return self.restore_protected_numbers(text, protected)

    def _replace_configured_dates(self, text: str) -> str:
        """Render numeric Gregorian dates with Swedish ordinal day readings."""
        if self.date_order is None:
            return text
        suffix = (
            r"(?P<suffix>(?:[-/][\p{L}\p{M}\p{N}_-]+|"
            r"T\p{Nd}{1,2}:\p{Nd}{2}(?::\p{Nd}{2})?(?:Z|[+\-]\p{Nd}{2}:?\p{Nd}{2})?|"
            r"[ \t]+\p{Nd}{1,2}:\p{Nd}{2}(?::\p{Nd}{2})?(?:[ \t]*(?:Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}))?))?"
        )
        if self.date_order == "DMY":
            pattern = regex.compile(
                r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
                r"(?P<day>\p{Nd}{1,2})(?P<sep>[./])"
                r"(?P<month>\p{Nd}{1,2})(?P=sep)(?P<year>\p{Nd}{4})"
                + suffix
                + r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
            )
        elif self.date_order == "MDY":
            pattern = regex.compile(
                r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
                r"(?P<month>\p{Nd}{1,2})/(?P<day>\p{Nd}{1,2})/"
                r"(?P<year>\p{Nd}{4})" + suffix + r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
            )
        else:
            pattern = regex.compile(
                r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
                r"(?P<year>\p{Nd}{4})-(?P<month>\p{Nd}{2})-"
                r"(?P<day>\p{Nd}{2})" + suffix + r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
            )
        months = (
            "januari",
            "februari",
            "mars",
            "april",
            "maj",
            "juni",
            "juli",
            "augusti",
            "september",
            "oktober",
            "november",
            "december",
        )

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if match.group("suffix"):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "date_suffix_preserved",
                    token,
                    reason="Dates with times, timezones, or malformed suffixes are unsupported.",
                )
                return token
            day = int("".join(str(unicodedata.decimal(char)) for char in match["day"]))
            month = int(
                "".join(str(unicodedata.decimal(char)) for char in match["month"])
            )
            year = int(
                "".join(str(unicodedata.decimal(char)) for char in match["year"])
            )
            if not 1000 <= year <= 2099:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "unsupported_date_year",
                    token,
                    reason="Swedish date conversion supports years 1000–2099.",
                )
                return token
            try:
                date(year, month, day)
            except ValueError:
                record_event(
                    "invalid_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "invalid_gregorian_date",
                    token,
                    reason="The date is not valid in the Gregorian calendar.",
                )
                return token
            ordinal = self._ORDINAL_WORDS[day]
            rendered = f"den {ordinal} {months[month - 1]} {self._spell(year)}"
            record_event(
                "numeric_expression_normalized",
                "swedish_digits_to_words",
                "gregorian_date",
                token,
                rendered,
                reason=f"Parsed a valid Gregorian date using configured {self.date_order} order.",
            )
            return rendered

        return pattern.sub(replace, text)

    def _replace_fractions(self, text: str) -> str:
        """Read the sourced Swedish simple-fraction subset."""
        date_spans = [
            match.span()
            for match in self._NUMERIC_DATE_CANDIDATE_PATTERN.finditer(text)
        ]
        fraction_ranges = list(self._FRACTION_RANGE_CANDIDATE_PATTERN.finditer(text))
        mixed_fractions = list(self._MIXED_FRACTION_CANDIDATE_PATTERN.finditer(text))

        def is_in_spans(match: regex.Match[str], spans) -> bool:
            return any(
                start <= match.start() and match.end() <= end for start, end in spans
            )

        for match in fraction_ranges:
            if not is_in_spans(match, date_spans):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "fraction_range_unsupported",
                    match.group(),
                    reason="Fraction ranges are outside the supported reading subset.",
                )
        for match in mixed_fractions:
            if is_in_spans(match, date_spans) or is_in_spans(
                match, [span for item in fraction_ranges for span in [item.span()]]
            ):
                continue
            record_event(
                "unsupported_numeric_expression_preserved",
                "swedish_digits_to_words",
                "mixed_fraction_unsupported",
                match.group(),
                reason="Mixed fractions are outside the supported reading subset.",
            )

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if (
                is_in_spans(match, date_spans)
                or is_in_spans(match, [item.span() for item in fraction_ranges])
                or is_in_spans(match, [item.span() for item in mixed_fractions])
            ):
                return token
            if self.fraction_mode != "common":
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "fraction_mode_required",
                    token,
                    reason="Preserved the fraction because fraction reading is disabled.",
                )
                return token

            numerator_text = "".join(
                str(unicodedata.decimal(char)) for char in match.group("numerator")
            )
            denominator_text = "".join(
                str(unicodedata.decimal(char)) for char in match.group("denominator")
            )
            numerator, denominator = int(numerator_text), int(denominator_text)
            if denominator == 0:
                record_event(
                    "invalid_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "zero_fraction_denominator",
                    token,
                    reason="A fraction denominator cannot be zero.",
                )
                return token
            if (
                match.group("suffix")
                or numerator > self.max_value
                or numerator_text.startswith("0")
                and len(numerator_text) > 1
                or denominator_text.startswith("0")
                and len(denominator_text) > 1
                or denominator not in {1, 2, 3, 4, 5, 8, 10, 16}
            ):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "unsupported_fraction",
                    token,
                    reason="The fraction is malformed or outside the validated subset.",
                )
                return token
            numerator_words = "en" if numerator == 1 else self._spell(numerator)
            if denominator == 1:
                denominator_words = "hel" if numerator == 1 else "hela"
            elif denominator == 2:
                denominator_words = (
                    "halv"
                    if numerator == 1
                    else ("halva" if numerator == 2 else "halvor")
                )
            else:
                stem = {
                    3: "tredjedel",
                    4: "fjärdedel",
                    5: "femtedel",
                    8: "åttondel",
                    10: "tiondel",
                    16: "sextondel",
                }[denominator]
                denominator_words = stem if numerator == 1 else f"{stem}ar"
            replacement = f"{numerator_words} {denominator_words}"
            sign = match.group("sign")
            if sign in {"-", "−"}:
                replacement = f"minus {replacement}"
            elif sign == "+":
                replacement = f"plus {replacement}"
            record_event(
                "numeric_expression_normalized",
                "swedish_digits_to_words",
                "simple_fraction",
                token,
                replacement,
                reason="Read a sourced Swedish simple fraction without simplifying it.",
            )
            return replacement

        return self._FRACTION_CANDIDATE_PATTERN.sub(replace, text)

    def _replace_times(self, text: str) -> str:
        """Read supported Swedish clock times without splitting structures."""
        date_spans = [
            match.span()
            for match in self._NUMERIC_DATE_CANDIDATE_PATTERN.finditer(text)
        ]
        time_ranges = list(self._TIME_RANGE_CANDIDATE_PATTERN.finditer(text))

        def contained(match: regex.Match[str], spans) -> bool:
            return any(
                start <= match.start() and match.end() <= end for start, end in spans
            )

        for match in time_ranges:
            if not contained(match, date_spans):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "time_range_unsupported",
                    match.group(),
                    reason="Clock-time ranges are not in the supported time-reading subset.",
                )

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if contained(match, date_spans) or contained(
                match, [item.span() for item in time_ranges]
            ):
                return token
            if self.time_mode == "preserve":
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "time_mode_required",
                    token,
                    reason="Preserved the clock time because time reading is disabled.",
                )
                return token
            if match.group("seconds") or match.group("zone") or match.group("suffix"):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "time_seconds_or_zone_unsupported",
                    token,
                    reason="Seconds, time zones, and malformed time suffixes are unsupported.",
                )
                return token

            def as_int(value: str) -> int:
                return int("".join(str(unicodedata.decimal(char)) for char in value))

            hour_text = match.group("hour")
            minute_text = match.group("minute")
            if len(hour_text) > 2 or len(minute_text) != 2:
                record_event(
                    "invalid_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "invalid_clock_time_width",
                    token,
                    reason="Clock times require a one- or two-digit hour and two-digit minute.",
                )
                return token
            hour, minute = as_int(hour_text), as_int(minute_text)
            period = (match.group("period") or "").strip().lower().replace(".", "")
            if hour > 24 or minute > 59 or (hour == 24 and minute != 0):
                record_event(
                    "invalid_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "invalid_clock_time",
                    token,
                    reason="Clock times require minutes 00–59 and valid 24-hour bounds.",
                )
                return token
            if period in {"fm", "am"}:
                if not 1 <= hour <= 12:
                    record_event(
                        "invalid_numeric_expression_preserved",
                        "swedish_digits_to_words",
                        "invalid_clock_time_period",
                        token,
                        reason="AM/fm notation requires an hour from 1 through 12.",
                    )
                    return token
                hour %= 12
            elif period in {"em", "pm"}:
                if not 1 <= hour <= 12:
                    record_event(
                        "invalid_numeric_expression_preserved",
                        "swedish_digits_to_words",
                        "invalid_clock_time_period",
                        token,
                        reason="PM/em notation requires an hour from 1 through 12.",
                    )
                    return token
                hour = hour % 12 + 12

            if self.time_mode == "24_hour":
                if minute == 0:
                    if period and hour == 0:
                        hour_words = "noll noll"
                    elif period:
                        hour_words = self._spell(hour)
                    elif len(hour_text) == 2 and hour_text.startswith("0"):
                        hour_words = " ".join(
                            self._units[as_int(char)] for char in hour_text
                        )
                    else:
                        hour_words = self._spell(hour)
                    replacement = f"{hour_words} noll noll"
                else:
                    replacement = f"{self._spell(hour)} och {self._spell(minute)}"
            else:
                if hour == 24:
                    record_event(
                        "ambiguous_expression_preserved",
                        "swedish_digits_to_words",
                        "24_hour_endpoint_in_12_hour_mode",
                        token,
                        reason="24:00 is an interval endpoint, not an unambiguous 12-hour clock time.",
                    )
                    return token
                spoken_hour = hour % 12 or 12
                next_hour = spoken_hour % 12 + 1
                current, following = self._spell(spoken_hour), self._spell(next_hour)
                if minute == 0:
                    replacement = current
                elif minute == 1:
                    replacement = f"en minut över {current}"
                elif minute < 15:
                    replacement = f"{self._spell(minute)} över {current}"
                elif minute == 15:
                    replacement = f"kvart över {current}"
                elif minute < 21:
                    replacement = f"{self._spell(minute)} över {current}"
                elif minute < 30:
                    replacement = f"{self._spell(30 - minute)} i halv {following}"
                elif minute == 30:
                    replacement = f"halv {following}"
                elif minute <= 39:
                    replacement = f"{self._spell(minute - 30)} över halv {following}"
                elif minute == 45:
                    replacement = f"kvart i {following}"
                else:
                    minutes_to = 60 - minute
                    unit = "en minut" if minutes_to == 1 else self._spell(minutes_to)
                    replacement = f"{unit} i {following}"
            if period:
                part = "förmiddagen" if period in {"fm", "am"} else "eftermiddagen"
                replacement = f"{replacement} på {part}"
            record_event(
                "numeric_expression_normalized",
                "swedish_digits_to_words",
                "clock_time",
                token,
                replacement,
                reason=f"Read a supported Swedish clock time using {self.time_mode} mode.",
            )
            return replacement

        return self._TIME_CANDIDATE_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_range(cls, token: str) -> bool:
        """Validate complete Swedish range endpoints and grouping syntax."""
        match = cls._RANGE_CANDIDATE_PATTERN.fullmatch(token)
        if match is None or match.group("unit") or match.group("suffix"):
            return False
        return all(
            BaseNumberNormalizer._is_supported_decimal_percent_expression(
                endpoint,
                max_value=cls.max_value,
                decimal_separators=(",",),
                grouping_separators=(" ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=False,
                allow_positive_sign=True,
            )
            for endpoint in (match.group("left"), match.group("right"))
        )

    def _replace_ranges(self, text: str) -> str:
        """Render supported ranges using Swedish ``från ... till ...``."""
        date_spans = [
            match.span()
            for match in self._NUMERIC_DATE_CANDIDATE_PATTERN.finditer(text)
        ]

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if any(
                start <= match.start() and match.end() <= end
                for start, end in date_spans
            ):
                return token
            if self.range_mode != "to" or not self._is_supported_range(token):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "swedish_digits_to_words",
                    "range_preserved",
                    token,
                    reason=(
                        "The range is disabled, malformed, out of range, or has "
                        "an unsupported unit."
                    ),
                )
                return token

            left = self(match.group("left"))
            right = self(match.group("right"))
            if regex.search(r"\p{Nd}", left) or regex.search(r"\p{Nd}", right):
                record_event(
                    "ambiguous_expression_preserved",
                    "swedish_digits_to_words",
                    "ambiguous_range_endpoint",
                    token,
                    reason="At least one endpoint could not be verbalized completely.",
                )
                return token
            replacement = f"från {left} till {right}"
            record_event(
                "numeric_expression_normalized",
                "swedish_digits_to_words",
                "numeric_range",
                token,
                replacement,
                reason="Read a supported Swedish numeric range.",
            )
            return replacement

        return self._RANGE_CANDIDATE_PATTERN.sub(replace, text)

    def _replace_numeric_ordinals(self, text: str) -> str:
        """Expand Swedish numeric ordinals explicitly marked with ``:a``/``:e``."""

        def replace(match: regex.Match[str]) -> str:
            raw_value = match.group("value")
            value = int(raw_value)
            if value == 0 or (len(raw_value) > 1 and raw_value.startswith("0")):
                return match.group()
            ordinal = self._ordinal_word(value)
            if ordinal is None or ordinal[-1] != match.group("suffix"):
                return match.group()
            prefix = text[: match.start()]
            suffix = text[match.end() :]
            if regex.search(
                r"(?:SEK|EUR|€|kr\.?|krona|kronor)\s*$", prefix, regex.IGNORECASE
            ):
                return match.group()
            if regex.match(
                r"\s*(?:SEK|EUR|€|kr\.?|krona|kronor)\b", suffix, regex.IGNORECASE
            ):
                return match.group()
            return ordinal

        return self._NUMERIC_ORDINAL_PATTERN.sub(replace, text)

    @classmethod
    def _ordinal_word(cls, value: int) -> str | None:
        """Return a Swedish ordinal word for a supported value from 1 to 999."""
        ordinal = cls._ORDINAL_WORDS.get(value)
        if ordinal is not None:
            return ordinal
        if 32 <= value <= 99:
            tens, units = divmod(value, 10)
            if units == 0:
                return cls._ORDINAL_TENS_WORDS[tens]
            return cls._tens[tens] + cls._ORDINAL_UNIT_WORDS[units]
        if not 100 <= value <= 999:
            return None
        hundreds, remainder = divmod(value, 100)
        prefix = "hundra" if hundreds == 1 else cls._units[hundreds] + "hundra"
        if not remainder:
            return prefix + "de"
        return prefix + cls._ordinal_word(remainder)

    def _is_supported_numeric_expression(self, token: str) -> bool:
        """Check explicit currency or well-formed Swedish numeric syntax."""
        scientific_percent = self._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent is not None:
            parts = self._scientific_components(scientific_percent.group("number"))
            return parts is not None and not (
                len(parts[1]) > 1 and parts[1].startswith("0")
            )
        scientific = self._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return False
            return True
        if self._is_supported_currency_amount(token):
            return True
        if self._accept_kr_symbol and self._is_supported_kr_amount(token):
            return True
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=self.max_value,
            decimal_separators=(",",),
            grouping_separators=(" ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=True,
            allow_positive_sign=True,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Swedish scientific notation using the comma decimal mark."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render Swedish scientific notation without evaluating the power."""
        rendered = self._render_scientific(match.group())
        return rendered if rendered is not None else match.group()

    @classmethod
    def _render_scientific(cls, token: str) -> str | None:
        """Render one validated scientific literal, or return ``None``."""
        parts = cls._scientific_components(token)
        if parts is None:
            return None
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        normalizer = cls()
        mantissa = normalizer._spell(int(integer_digits))
        if fraction_digits:
            if "0" in fraction_digits:
                fraction_words = " ".join(
                    cls._units[int(digit)] for digit in fraction_digits
                )
            else:
                fraction_words = normalizer._spell(int(fraction_digits))
            mantissa += " komma " + fraction_words
        if sign in {"-", "−"}:
            mantissa = "minus " + mantissa
        elif sign == "+":
            mantissa = "plus " + mantissa
        exponent = normalizer._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "minus " + exponent
        elif exponent_sign == "+":
            exponent = "plus " + exponent
        return f"{mantissa} gånger tio upphöjt till {exponent}"

    @classmethod
    def _replace_scientific_percentages(cls, text: str) -> str:
        """Append Swedish ``procent`` to scientific readings."""

        def replace(match: regex.Match[str]) -> str:
            rendered = cls._render_scientific(match.group("number"))
            return f"{rendered} procent" if rendered is not None else match.group()

        return cls._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        """Check whether an explicit EUR or SEK amount is supported."""
        if BaseNumberNormalizer._is_supported_euro_amount(
            token,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
        ):
            return True
        match = cls._SEK_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_sek_amount(amount) is not None

    @classmethod
    def _parse_sek_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse a Swedish krona amount without rounding."""
        # Swedish TTS references accept comma, period, or colon as a decimal
        # marker for currency. A period followed by three digits is grouping.
        normalized = amount.replace(":", ",")
        if re.search(r"\.\d{3}(?:$|[.,:])", normalized):
            normalized = normalized.replace(".", "")
        elif "." in normalized:
            normalized = normalized.replace(".", ",")
        return BaseNumberNormalizer._parse_euro_amount(
            normalized,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(" ", "\u00a0", "\u202f"),
        )

    @classmethod
    def _replace_sek_amounts(cls, text: str) -> str:
        """Expand amounts marked with the unambiguous ISO code ``SEK``."""

        def replace(match: re.Match[str]) -> str:
            if not cls._is_supported_currency_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = cls._parse_sek_amount(amount)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            return cls._render_currency_amount(
                value,
                fraction,
                sign in {"-", "−"},
                "krona",
                "kronor",
                "öre",
                positive=sign == "+",
            )

        return cls._SEK_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_kr_amount(cls, token: str) -> bool:
        """Check one amount marked with the locale-qualified ``kr`` symbol."""
        match = cls._KR_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_sek_amount(amount) is not None

    @classmethod
    def _replace_kr_amounts(cls, text: str) -> str:
        """Expand amounts marked with ``kr`` when Swedish locale is explicit."""

        def replace(match: re.Match[str]) -> str:
            if not cls._is_supported_kr_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = cls._parse_sek_amount(amount)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            return cls._render_currency_amount(
                value,
                fraction,
                sign in {"-", "−"},
                "krona",
                "kronor",
                "öre",
                positive=sign == "+",
            )

        return cls._KR_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _render_euro_amount(
        cls, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render a Swedish EUR amount using uninflected euro and cent."""
        return cls._render_currency_amount(
            value, fraction, negative, "euro", "euro", "cent"
        )

    @classmethod
    def _render_currency_amount(
        cls,
        value: int,
        fraction: str | None,
        negative: bool,
        singular: str,
        plural: str,
        minor: str,
        positive: bool = False,
    ) -> str:
        """Render Swedish major and minor currency units."""
        # Swedish uses the common-gender form ``en`` before krona/euro; the
        # cardinal renderer's canonical ``ett`` remains unchanged elsewhere.
        normalizer = cls()
        minor_value = int(fraction.ljust(2, "0")) if fraction is not None else 0
        if value == 0 and minor_value:
            text = ""
        else:
            major = "en" if value == 1 else normalizer._spell(value)
            unit = singular if value == 1 else plural
            text = f"{major} {unit}"
        if fraction is not None:
            if minor_value:
                minor_words = (
                    "ett" if minor_value == 1 else normalizer._spell(minor_value)
                )
                connector = " och " if text else ""
                text += f"{connector}{minor_words} {minor}"
        if negative:
            return f"minus {text}"
        return f"plus {text}" if positive else text

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Allow supported Swedish numeric expressions through text cleanup."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._ARITHMETIC_PATTERN,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return self._teens[value - 10]
        tens, units = divmod(value, 10)
        return self._tens[tens] + (self._units[units] if units else "")

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = "etthundra" if hundreds == 1 else self._units[hundreds] + "hundra"
        return prefix + (self._under_hundred(remainder) if remainder else "")

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = (
                "ett tusen"
                if thousands == 1
                else self._under_thousand(thousands) + " tusen"
            )
            return (
                prefix
                if not remainder
                else prefix + " " + self._under_thousand(remainder)
            )
        if value < 1_000_000_000:
            millions, remainder = divmod(value, 1_000_000)
            prefix = (
                "en miljon"
                if millions == 1
                else self._under_thousand(millions) + " miljoner"
            )
            if remainder:
                prefix += " " + self._spell(remainder)
            return prefix
        billions, remainder = divmod(value, 1_000_000_000)
        prefix = (
            "en miljard"
            if billions == 1
            else self._under_thousand(billions) + " miljarder"
        )
        return prefix if not remainder else prefix + " " + self._spell(remainder)


class SwedishWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Swedish cardinal compounds and separated large-number scales.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words class for API metadata.
        max_value: Largest cardinal integer accepted by the parser.
    """

    digits_to_words_normalizer_class = SwedishDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["noll"])
    max_value = SwedishDigitsToWordsNumberNormalizer.max_value

    _units = {
        "noll": 0,
        "ett": 1,
        "en": 1,
        "två": 2,
        "tre": 3,
        "fyra": 4,
        "fem": 5,
        "sex": 6,
        "sju": 7,
        "åtta": 8,
        "nio": 9,
    }
    _teens = {
        "tio": 10,
        "elva": 11,
        "tolv": 12,
        "tretton": 13,
        "fjorton": 14,
        "femton": 15,
        "sexton": 16,
        "sjutton": 17,
        "arton": 18,
        "nitton": 19,
    }
    _tens = {
        "tjugo": 20,
        "trettio": 30,
        "tretti": 30,
        "fyrtio": 40,
        "fyrti": 40,
        "femtio": 50,
        "femti": 50,
        "sextio": 60,
        "sexti": 60,
        "sjuttio": 70,
        "sjutti": 70,
        "åttio": 80,
        "åtti": 80,
        "nittio": 90,
        "nitti": 90,
    }
    _scales = {
        "miljon": (1_000_000, True),
        "miljoner": (1_000_000, False),
        "miljard": (1_000_000_000, True),
        "miljarder": (1_000_000_000, False),
    }
    _number_words = (
        set(_units)
        | set(_teens)
        | set(_tens)
        | set(_scales)
        | {
            "hundra",
            "tusen",
            "biljon",
            "biljoner",
            "triljon",
            "triljoner",
        }
    )
    _unsupported_context = {
        "minus",
        "plus",
        "komma",
        "gånger",
        "halv",
        "halvt",
        "halva",
        "hälft",
        "hälften",
        "fjärdedel",
        "fjärdedelar",
        "tredjedel",
        "tredjedelar",
        "femtedel",
        "femtedelar",
        "procent",
        "procenten",
        "krona",
        "kronor",
        "öre",
        "euron",
        "euro",
        "dollar",
        "dollars",
        "pund",
        "klockan",
        "timme",
        "timmar",
        "minut",
        "minuter",
        "sekund",
        "sekunder",
        "år",
        "datum",
        "januari",
        "februari",
        "mars",
        "april",
        "maj",
        "juni",
        "juli",
        "augusti",
        "september",
        "oktober",
        "november",
        "december",
        "biljon",
        "biljoner",
        "triljon",
        "triljoner",
    }

    @classmethod
    def _parse_under_hundred(cls, text: str) -> int | None:
        """Parse Swedish units, teens, and unit-before-tens compounds."""
        if text in cls._units:
            return cls._units[text]
        if text in cls._teens:
            return cls._teens[text]
        for prefix, tens in cls._tens.items():
            if text == prefix:
                return tens
            if text.startswith(prefix):
                suffix = text[len(prefix) :]
                unit = cls._units.get(suffix)
                if unit is not None and unit > 0:
                    return tens + unit
        return None

    @classmethod
    def _parse_under_thousand(cls, text: str) -> int | None:
        """Parse compact Swedish hundreds and their lower remainder."""
        if text in {"hundra", "etthundra"}:
            return 100
        for unit_word, hundreds in cls._units.items():
            if hundreds < 2:
                continue
            prefix = f"{unit_word}hundra"
            if text == prefix:
                return hundreds * 100
            if text.startswith(prefix):
                remainder = cls._parse_under_hundred(text[len(prefix) :])
                if remainder is not None and remainder > 0:
                    return hundreds * 100 + remainder
        for prefix in ("etthundra", "hundra"):
            if text.startswith(prefix):
                remainder = cls._parse_under_hundred(text[len(prefix) :])
                if remainder is not None and remainder > 0:
                    return 100 + remainder
        return cls._parse_under_hundred(text)

    @classmethod
    def _parse_below_million(cls, text: str) -> int | None:
        """Parse fused Swedish thousand groups below one million."""
        if text == "tusen":
            return 1_000
        marker = text.find("tusen")
        if marker < 0:
            return cls._parse_under_thousand(text)
        prefix = text[:marker]
        if prefix in {"", "ett"}:
            coefficient = 1
        else:
            coefficient = cls._parse_under_thousand(prefix)
            if coefficient == 1:
                return None
        suffix = text[marker + len("tusen") :]
        remainder = cls._parse_under_thousand(suffix) if suffix else 0
        if coefficient is None or coefficient <= 0 or remainder is None:
            return None
        return coefficient * 1_000 + remainder

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token can participate in a Swedish cardinal."""
        return (
            word in cls._number_words
            or cls._parse_under_hundred(word) is not None
            or cls._parse_below_million(word) is not None
        )

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse Swedish fused groups and descending million/billion scales."""
        index = start
        total = 0
        previous_scale = cls.max_value + 1
        saw_scale = False
        while index < len(words):
            scale_index = next(
                (i for i in range(index, len(words)) if words[i] in cls._scales),
                None,
            )
            if scale_index is None:
                parsed_end = None
                remainder = None
                for end in range(len(words), index, -1):
                    candidate = cls._parse_below_million("".join(words[index:end]))
                    if candidate is not None:
                        parsed_end, remainder = end, candidate
                        break
                if parsed_end is None or remainder is None:
                    break
                if saw_scale and (remainder == 0 or remainder >= previous_scale):
                    return None
                total += remainder
                index = parsed_end
                break

            if scale_index == index:
                return None
            coefficient_text = "".join(words[index:scale_index])
            coefficient = cls._parse_below_million(coefficient_text)
            if coefficient is None or coefficient <= 0:
                return None
            scale_word = words[scale_index]
            scale, singular = cls._scales[scale_word]
            if (
                scale >= previous_scale
                or (coefficient == 1) != singular
                or (coefficient == 1 and coefficient_text != "en")
                or coefficient >= 1_000_000
            ):
                return None
            total += coefficient * scale
            previous_scale = scale
            saw_scale = True
            index = scale_index + 1

        if index == start or total > cls.max_value:
            return None
        return total, index

    @classmethod
    def _is_valid_number_span(
        cls,
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
    ) -> bool:
        """Keep ambiguous one forms and unsupported numeric constructions."""
        prefix = text[: matches[start].start()]
        suffix = text[matches[end - 1].end() :]
        if re.search(r"[$€£¥₹]\s*$", prefix) or re.match(r"\s*%", suffix):
            return False
        span_words = [
            cls._normalize_word(match.group()) for match in matches[start:end]
        ]
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if span_words in (["en"], ["ett"]):
            neighbors = []
            if previous is not None:
                neighbors.append(previous)
            if following is not None:
                neighbors.append(following)
            if not any(cls._is_number_word(word) for word in neighbors):
                return False
        context = []
        if previous is not None:
            context.append(previous)
        if following is not None:
            context.append(following)
        if (
            end + 1 < len(matches)
            and following == "och"
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
            and cls._normalize_word(matches[end + 1].group())
            in {"halv", "halvt", "halva", "hälft", "hälften"}
        ):
            return False
        if (
            end + 2 < len(matches)
            and following == "och"
            and cls._tokens_share_sentence(text, matches, end - 1, end + 2)
            and cls._normalize_word(matches[end + 1].group()) in {"en", "ett"}
            and cls._normalize_word(matches[end + 2].group())
            in {"halv", "halvt", "halva", "hälft", "hälften"}
        ):
            return False
        return not any(word in cls._unsupported_context for word in context)
