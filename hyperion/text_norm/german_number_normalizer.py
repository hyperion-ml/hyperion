"""German cardinal integers checked against num2words test vectors.

The examples are from the upstream tests at:
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_de.py
The composition rules are implemented directly from the explicit German
unit–tens, hundred, thousand, and long-scale forms in this module.
Decimal and monetary readings follow Duden's number spelling guidance
(including ``742,85`` as ``siebenhundertzweiundvierzig Komma fünfundachtzig``)
and the cardinal examples in LEO German Grammar §1.4.4.1.
https://www.duden.de/sprachwissen/sprachratgeber/Schreibung-von-Zahlen
https://dict.leo.org/grammatik/deutsch/Wort/Adjektiv/Zahlen/Kardinal.html
Cardinal integers below one trillion, decimal-comma values, negative values,
percentages, and explicitly marked EUR amounts are supported. Ordinary
fractional groups are read as cardinals; groups containing zeros are read
digitwise to preserve written precision. Scientific notation is rendered as
``<mantissa> mal zehn hoch <signed exponent>`` without evaluating the exponent.
https://www.duden.de/rechtschreibung/plus_Adverb
https://www.aukom.info/fileadmin/Webdata/el/deutsch/elearning/01Einheiten/vorsaetze.html
Explicit CHF amounts use ``Schweizer Franken`` and ``Rappen``. Only the
unambiguous ISO code is used to identify Swiss francs; decimal commas and the
Swiss decimal point are accepted in these explicitly marked amounts. Swiss
SECO documents CHF pricing and the 100-Rappen subdivision:
https://www.seco.admin.ch/de/faq-pbv
Explicit NAD/N$ amounts use the CLDR German name ``Namibia-Dollar`` and
``Cent``; explicit ZAR amounts use ``Rand`` and ``Cent``. The German-Namibian
Society identifies German as a language used in Namibia and documents ``N$``
and the 100-Cent subdivision. Namibia's Ministry of Environment and Tourism
also identifies ZAR as legal tender alongside NAD.
https://unicode.org/cldr/charts/49/summary/de.html
https://www.dngev.de/wp-content/uploads/2024/11/DNG-Ausstellung_A4_2021.pdf
https://meft.gov.na/visit-namibia/currency-and-getting-around/101/
Explicit EUR amounts written with a decimal coefficient and ``Million(en)`` or
``Milliarde(n)`` are converted only when they denote a whole-Euro amount, the
scale word agrees with one versus multiple scale units, and the EUR identity
is explicit as ``EUR``, ``€``, or ``Euro``. This covers Duden's attested
``0,8 Millionen`` and ``1,8 Millionen [Euro]`` pattern without guessing a
currency for bare scaled numbers. Coefficients are limited to 999 and six
fractional places; values above the cardinal limit, fractional-Euro results,
and malformed scale agreement remain unchanged. This is a deterministic
normalization convention based on Duden's examples, not a general German
currency grammar for every scaled or abbreviated construction.
https://www.duden.de/rechtschreibung/Million
https://www.duden.de/sprachwissen/sprachratgeber/Schreibung-von-Zahlen

Scientific notation can be combined with explicitly identified EUR, CHF, NAD,
and ZAR amounts. The deterministic reading appends the configured major-unit
name to the scientific reading; it preserves the exponent and does not convert
minor units or evaluate the amount.
"""

import re
import unicodedata
from datetime import date

import regex

_ONES = (
    "null",
    "eins",
    "zwei",
    "drei",
    "vier",
    "fünf",
    "sechs",
    "sieben",
    "acht",
    "neun",
    "zehn",
    "elf",
    "zwölf",
    "dreizehn",
    "vierzehn",
    "fünfzehn",
    "sechzehn",
    "siebzehn",
    "achtzehn",
    "neunzehn",
)
_TENS = {
    20: "zwanzig",
    30: "dreißig",
    40: "vierzig",
    50: "fünfzig",
    60: "sechzig",
    70: "siebzig",
    80: "achtzig",
    90: "neunzig",
}


def _under_thousand(value: int) -> str:
    if value < 20:
        return _ONES[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        if ones == 0:
            return _TENS[value]
        unit = "ein" if ones == 1 else _ONES[ones]
        return f"{unit}und{_TENS[tens * 10]}"
    hundreds, remainder = divmod(value, 100)
    prefix = "einhundert" if hundreds == 1 else f"{_ONES[hundreds]}hundert"
    return prefix if remainder == 0 else prefix + _under_thousand(remainder)


def _cardinal(value: int) -> str:
    if value < 0:
        return f"minus {_cardinal(-value)}"
    if value < 1000:
        return _under_thousand(value)
    if value < 1_000_000:
        thousands, remainder = divmod(value, 1000)
        prefix = (
            "eintausend" if thousands == 1 else _under_thousand(thousands) + "tausend"
        )
        return prefix if remainder == 0 else prefix + _under_thousand(remainder)
    if value < 1_000_000_000:
        millions, remainder = divmod(value, 1_000_000)
        prefix = "eine Million" if millions == 1 else f"{_cardinal(millions)} Millionen"
        return prefix if remainder == 0 else f"{prefix} {_cardinal(remainder)}"
    if value < 1_000_000_000_000:
        billions, remainder = divmod(value, 1_000_000_000)
        prefix = (
            "eine Milliarde" if billions == 1 else f"{_cardinal(billions)} Milliarden"
        )
        return prefix if remainder == 0 else f"{prefix} {_cardinal(remainder)}"
    return str(value)


from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)
from .normalization_diagnostics import record_event


class GermanDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Convert supported numerals, currencies, and configured dates to German.

    Numeric Gregorian dates can be verbalized when ``date_order`` is explicitly
    set to ``DMY``, ``MDY``, or ``YMD``. The canonical reading is a date label
    (``der dritte Mai zweitausendvierundzwanzig``); German uses ordinal day
    forms with month names in dates. ``range_mode="to"`` reads numeric ranges
    with the German ``von ... bis ...`` construction. See
    https://deutschegrammatik20.de/der-einfache-satz/datum/ and
    https://www.duden.de/sprachwissen/sprachratgeber/Schreibung-von-Zahlen and
    https://deutsch.info/grammar/numerals.

    ``time_mode="24_hour"`` reads exact clock notation with ``Uhr``; the
    colloquial 12-hour mode uses the broadly understood ``nach``, ``vor``,
    ``halb``, and ``Viertel`` forms. Regional ``Viertel drei``/``dreiviertel``
    constructions are not inferred or emitted. Grammar examples:
    https://www.goethe.de/resources/files/pdf134/kk-vol-2-lesson-plans-final-01.09.2017.pdf
    https://www.fsi-language-courses.org/languages/German/Basic/Volume%201/Fsi-GermanBasicCourse-Volume1-StudentText.pdf

    ``fraction_mode="common"`` reads isolated slash fractions with
    denominators 1, 2, 3, 4, 5, 8, 10, and 16. Mixed fractions remain intact.
    German forms follow Duden's distinction between substantivized fractions
    (capitalized) and attributive uses (lowercase); these isolated numeric
    tokens use the substantivized convention. See
    https://www.duden.de/sprachwissen/sprachratgeber/Grundzahlen-und-Bruchzahlen
    and the Duden DaF grammar table at
    https://cdn.duden.de/public_files/2019-08/Duden-DaF-Lerngrammatik.pdf.

    ``year_mode="contextual"`` applies German year readings only after an
    explicit ``Jahr``/``Jahre`` context: 1100–1999 use hundred groupings and
    2000–2099 use cardinal forms. Years 1000–1099 also use cardinal forms;
    contextual years outside 1000–2099 remain unchanged. The Society for
    German Language summarizes the Duden convention at
    https://gfds.de/die-aussprache-von-jahreszahlen/.

    ``measurement_mode="verbalize"`` reads mg, kg, m, km, °C, and °F with
    German unit names. Grouping uses German thousands separators and the
    decimal comma. Unit forms use the documented singular/invariant spellings
    (``ein Meter``, ``zwei Meter``, ``zwei Kilogramm``, ``zwei Grad Celsius``).
    SI symbols follow https://www.bipm.org/en/measurement-units; German names
    and forms follow Duden's entries for
    https://www.duden.de/rechtschreibung/Milligramm,
    https://www.duden.de/rechtschreibung/Kilogramm,
    https://www.duden.de/rechtschreibung/Meter,
    https://www.duden.de/deklination/substantive/Kilometer, and
    https://www.duden.de/rechtschreibung/Grad.
    """

    max_value = 999_999_999_999
    _implemented_structured_modes = frozenset(
        {
            "date",
            "range_mode",
            "time_mode",
            "fraction_mode",
            "year_mode",
            "measurement_mode",
            "lowercase_generated_units",
        }
    )
    _MONTHS = (
        "Januar",
        "Februar",
        "März",
        "April",
        "Mai",
        "Juni",
        "Juli",
        "August",
        "September",
        "Oktober",
        "November",
        "Dezember",
    )
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}+)?(?:\s*\+\s*"
        r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}+)?)+(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _RANGE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/])"
        r"(?P<left>[+\-−]?\p{Nd}+(?:[. \u00a0\u202f]\p{Nd}{3})*(?:,\p{Nd}+)?)"
        r"[ \t]*(?P<separator>[-‐‑‒–—―])[ \t]*"
        r"(?P<right>[+\-−]?\p{Nd}+(?:[. \u00a0\u202f]\p{Nd}{3})*(?:,\p{Nd}+)?)"
        r"(?P<unit>[ \t]*(?:°[cCfF]|mg|kg|km|m))?"
        r"(?P<suffix>[\p{L}\p{M}\p{N}_-]+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd}|[ \u00a0\u202f]\p{Nd}{3})",
        flags=regex.IGNORECASE,
    )
    _TIME_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<hour>\p{Nd}+)(?P<separator>[:.])(?P<minute>\p{Nd}+)"
        r"(?P<seconds>:\p{Nd}+(?::\p{Nd}+)*)?"
        r"(?P<uhr>[ \t]+Uhr)?"
        r"(?P<suffix>(?:[ \t]+(?:Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}|"
        r"[A-Za-z]{2,5}|[A-Za-z_]+/[A-Za-z_]+|a\.?m\.?|p\.?m\.?|"
        r"morgens|vormittags|nachmittags|abends|nachts)|"
        r"Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}|[-/]?[\p{L}\p{M}\p{N}_]+))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _TIME_RANGE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"\p{Nd}+[:.]\p{Nd}+[ \t]*[-‐‑‒–—―][ \t]*\p{Nd}+[:.]\p{Nd}+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _DATE_TIME_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:\p{Nd}{4}-\p{Nd}{1,2}-\p{Nd}{1,2}|"
        r"\p{Nd}{1,2}[./]\p{Nd}{1,2}[./]\p{Nd}{4})"
        r"[ T]+\p{Nd}{1,2}[:.]\p{Nd}{2}(?::\p{Nd}{2})?"
        r"(?:[ \t]*(?:Uhr|Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _FRACTION_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<fraction>[+\-−]?\p{Nd}+(?:[ \u00a0\u202f]+\p{Nd}+)?"
        r"(?:[/⁄]\p{Nd}+)+)"
        r"(?:[ \t]*[-‐‑‒–—―][ \t]*[+\-−]?\p{Nd}+(?:[/⁄]\p{Nd}+)*)?"
        r"[\p{L}\p{M}\p{N}_-]*"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}/⁄])"
    )
    _YEAR_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<context>(?:im[ \t]+Jahr(?:e)?|Jahr(?:e)?)[ \t]+)"
        r"(?P<year>\p{Nd}{4})(?P<suffix>[\p{L}\p{M}\p{N}_-]+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _MEASUREMENT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}\p{Sc}.,:/])"
        r"(?P<amount>[+\-−]?\p{Nd}+(?:[., \u00a0\u202f]\p{Nd}+)*)"
        r"[ \t]*(?P<unit>°[cCfF]|mg|kg|km|m)"
        r"(?P<suffix>[\p{L}\p{M}\p{N}_-]*)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _MEASUREMENT_UNITS = {
        "mg": "Milligramm",
        "kg": "Kilogramm",
        "m": "Meter",
        "km": "Kilometer",
        "°C": "Grad Celsius",
        "°F": "Grad Fahrenheit",
    }
    _SCIENTIFIC_NUMBER = (
        r"\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*\s*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_MEASUREMENT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}\p{Sc}.,:/])"
        rf"(?P<amount>[+\-−]?{_SCIENTIFIC_NUMBER})"
        r"[ \t]*(?P<unit>°[cCfF]|mg|kg|km|m)"
        r"(?P<suffix>[\p{L}\p{M}\p{N}_-]*)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _SCIENTIFIC_CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:EUR|Euro|€|CHF|NAD|N\$|ZAR))\s*"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_number>"
        rf"{_SCIENTIFIC_NUMBER})|(?P<suffix_number>{_SCIENTIFIC_NUMBER})"
        r"\s*(?P<suffix>(?i:EUR|Euro|€|CHF|NAD|N\$|ZAR)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰٪]|[.,]\p{Nd})"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _SCIENTIFIC_CURRENCY_PERCENT_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        rf"(?:(?:[+\-−]?(?:EUR|Euro|€|CHF|NAD|N\$|ZAR)\s*[+\-−]?\s*{_SCIENTIFIC_NUMBER})|"
        rf"(?:[+\-−]?{_SCIENTIFIC_NUMBER}\s*(?:EUR|Euro|€|CHF|NAD|N\$|ZAR)))%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _SCALED_EURO_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix>EUR|€)\s*)?"
        r"(?P<coefficient>\p{Nd}+(?:,\p{Nd}{1,18})?)\s*"
        r"(?P<scale>Million(?:en)?|Milliarde(?:n)?)"
        r"(?:\s*(?P<suffix>EUR|€|Euro))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _CHF_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:CHF))\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)\s*(?P<suffix>(?i:CHF)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _REGIONAL_CURRENCY_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:NAD|N\$|ZAR))\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)\s*(?P<suffix>(?i:NAD|ZAR)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _REGIONAL_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:(?:NAD|N\$|ZAR)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-− \u00a0\u202f]\p{Nd}+)*|"
        r"[+\-−]?\s*\p{Nd}+(?:[.,:/+\-− \u00a0\u202f]\p{Nd}+)*\s*(?:NAD|ZAR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Verbalize supported cardinal, decimal, negative, and percent forms.

        Args:
            text: Input text containing Arabic numerals.

        Returns:
            Text with numerals written as German words.
        """

        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            r"EUR|€|CHF|NAD|N\$|ZAR",
            scale_pattern=r"Million(?:en)?|Milliarde(?:n)?|Billion(?:en)?",
        )
        text = self._replace_configured_dates(text)
        if self.year_mode == "contextual":
            text = self._replace_contextual_years(text)
        text = self._replace_times(text)
        text = self._replace_fractions(text)
        text = self._replace_ranges(text)
        text = self._replace_measurements(text)
        candidate_patterns = [
            self._RANGE_CANDIDATE_PATTERN,
            self._TIME_CANDIDATE_PATTERN,
            self._TIME_RANGE_CANDIDATE_PATTERN,
            self._DATE_TIME_CANDIDATE_PATTERN,
            self._FRACTION_CANDIDATE_PATTERN,
            self._MEASUREMENT_CANDIDATE_PATTERN,
            self._SCIENTIFIC_MEASUREMENT_CANDIDATE_PATTERN,
        ]
        if self.year_mode == "contextual":
            candidate_patterns.append(self._YEAR_CANDIDATE_PATTERN)
        text, protected = self.protect_unsupported_numbers(
            text,
            time_mode=self.time_mode,
            fraction_mode=self.fraction_mode,
            measurement_mode=self.measurement_mode,
            additional_pattern=regex.compile(
                "(?:"
                + "|".join(pattern.pattern for pattern in candidate_patterns)
                + ")",
                flags=regex.IGNORECASE,
            ),
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_scientific_currency_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_scaled_euro_amounts(text)
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="plus",
        )
        text = self._replace_chf_amounts(text)
        text = self._replace_regional_currency_amounts(text)
        text = self._replace_decimal_percent_expressions(
            text,
            _cardinal,
            max_value=999_999_999_999,
            decimal_separator=",",
            decimal_word="komma",
            negative_word="minus",
            positive_word="plus",
            percent_words=" Prozent",
            fractional_reading="cardinal",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_range(cls, token: str) -> bool:
        """Validate German range endpoints and reject attached units/suffixes."""
        match = cls._RANGE_CANDIDATE_PATTERN.fullmatch(token)
        if match is None or match.group("unit") or match.group("suffix"):
            return False
        for endpoint in (match.group("left"), match.group("right")):
            normalized = "".join(
                (
                    str(unicodedata.decimal(char))
                    if unicodedata.category(char) == "Nd"
                    else char
                )
                for char in endpoint
            )
            unsigned = normalized.lstrip("+−-")
            integer, _, fraction = unsigned.partition(",")
            integer = integer.replace("\u00a0", " ").replace("\u202f", " ")
            groups = re.split(r"[ .]", integer)
            if len(groups) > 1:
                if any(not group.isdigit() for group in groups):
                    return False
                if not 1 <= len(groups[0]) <= 3 or any(
                    len(group) != 3 for group in groups[1:]
                ):
                    return False
                integer = "".join(groups)
            if not integer.isdigit() or (fraction and not fraction.isdigit()):
                return False
            if len(fraction) > 18 or int(integer) > cls.max_value:
                return False
        return True

    def _replace_ranges(self, text: str) -> str:
        """Read supported ranges with German ``von ... bis ...`` wording."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if self.range_mode != "to" or not self._is_supported_range(token):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    "range_preserved",
                    token,
                    reason=(
                        "The range is disabled, malformed, out of range, or "
                        "contains an unsupported unit."
                    ),
                )
                return token
            left = self(match.group("left"))
            right = self(match.group("right"))
            if regex.search(r"\p{Nd}", left) or regex.search(r"\p{Nd}", right):
                record_event(
                    "ambiguous_expression_preserved",
                    "german_digits_to_words",
                    "ambiguous_range_endpoint",
                    token,
                    reason="At least one endpoint could not be verbalized completely.",
                )
                return token
            replacement = f"von {left} bis {right}"
            record_event(
                "numeric_expression_normalized",
                "german_digits_to_words",
                "numeric_range",
                token,
                replacement,
                reason="Read a supported German numeric range.",
            )
            return replacement

        return self._RANGE_CANDIDATE_PATTERN.sub(replace, text)

    @staticmethod
    def _ordinal_day(value: int) -> str:
        """Render a German date ordinal in the nominative date-label form."""
        irregular = {1: "erste", 3: "dritte", 7: "siebte", 8: "achte"}
        if value in irregular:
            return irregular[value]
        cardinal = _cardinal(value)
        return cardinal + ("te" if value < 20 else "ste")

    def _replace_configured_dates(self, text: str) -> str:
        """Render validated Gregorian dates using the configured input order."""
        order = self.date_order
        if order is None:
            return text
        date_time_spans = [
            match.span() for match in self._DATE_TIME_CANDIDATE_PATTERN.finditer(text)
        ]
        if order == "DMY":
            pattern = regex.compile(
                r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
                r"(?P<day>\p{Nd}{1,2})(?P<sep>[./])"
                r"(?P<month>\p{Nd}{1,2})(?P=sep)(?P<year>\p{Nd}{4})"
                r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[./-][\p{L}\p{M}\p{N}])"
            )
        elif order == "MDY":
            pattern = regex.compile(
                r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
                r"(?P<month>\p{Nd}{1,2})/(?P<day>\p{Nd}{1,2})/"
                r"(?P<year>\p{Nd}{4})"
                r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[./-][\p{L}\p{M}\p{N}])"
            )
        else:
            pattern = regex.compile(
                r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
                r"(?P<year>\p{Nd}{4})-(?P<month>\p{Nd}{1,2})-"
                r"(?P<day>\p{Nd}{1,2})"
                r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[./-][\p{L}\p{M}\p{N}])"
            )

        def replace(match: regex.Match[str]) -> str:
            if any(
                start <= match.start() and match.end() <= end
                for start, end in date_time_spans
            ):
                return match.group()
            day = int("".join(str(unicodedata.decimal(c)) for c in match["day"]))
            month = int("".join(str(unicodedata.decimal(c)) for c in match["month"]))
            year = int("".join(str(unicodedata.decimal(c)) for c in match["year"]))
            if not 1000 <= year <= 2099:
                return match.group()
            try:
                date(year, month, day)
            except ValueError:
                return match.group()
            return f"der {self._ordinal_day(day)} {self._MONTHS[month - 1]} {_cardinal(year)}"

        return pattern.sub(replace, text)

    @staticmethod
    def _is_supported_time(token: str, time_mode: str) -> bool:
        match = GermanDigitsToWordsNumberNormalizer._TIME_CANDIDATE_PATTERN.fullmatch(
            token
        )
        if match is None or match.group("seconds") or match.group("suffix"):
            return False
        hour_text, minute_text = match.group("hour"), match.group("minute")
        if len(hour_text) > 2 or len(minute_text) != 2:
            return False
        hour = int("".join(str(unicodedata.decimal(char)) for char in hour_text))
        minute = int("".join(str(unicodedata.decimal(char)) for char in minute_text))
        return time_mode in {"12_hour", "24_hour"} and hour <= 23 and minute <= 59

    def _replace_times(self, text: str) -> str:
        """Read German clock times using formal or colloquial conventions."""
        date_time_spans = [
            match.span() for match in self._DATE_TIME_CANDIDATE_PATTERN.finditer(text)
        ]
        time_ranges = list(self._TIME_RANGE_CANDIDATE_PATTERN.finditer(text))

        def contained(match: regex.Match[str], spans) -> bool:
            return any(
                start <= match.start() and match.end() <= end for start, end in spans
            )

        for match in time_ranges:
            if not contained(match, date_time_spans):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    "time_range_unsupported",
                    match.group(),
                    reason="Clock-time ranges are not in the supported time-reading subset.",
                )

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if contained(match, date_time_spans) or contained(
                match, [item.span() for item in time_ranges]
            ):
                return token
            if self.time_mode == "preserve":
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    "time_mode_required",
                    token,
                    reason="Preserved the clock time because time reading is disabled.",
                )
                return token
            if match.group("seconds") or match.group("suffix"):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    "time_seconds_zone_or_period_unsupported",
                    token,
                    reason=(
                        "Seconds, time zones, AM/PM, and day-part suffixes are "
                        "outside the supported German time subset."
                    ),
                )
                return token

            def as_int(value: str) -> int:
                return int("".join(str(unicodedata.decimal(char)) for char in value))

            hour_text, minute_text = match.group("hour"), match.group("minute")
            if len(hour_text) > 2 or len(minute_text) != 2:
                record_event(
                    "invalid_numeric_expression_preserved",
                    "german_digits_to_words",
                    "invalid_clock_time_width",
                    token,
                    reason="Clock times require a one- or two-digit hour and two-digit minute.",
                )
                return token
            hour, minute = as_int(hour_text), as_int(minute_text)
            if hour > 23 or minute > 59:
                record_event(
                    "invalid_numeric_expression_preserved",
                    "german_digits_to_words",
                    "invalid_clock_time",
                    token,
                    reason="German clock times require hours 00–23 and minutes 00–59.",
                )
                return token

            if self.time_mode == "24_hour":
                hour_word = "ein" if hour == 1 else _cardinal(hour)
                replacement = f"{hour_word} Uhr"
                if minute:
                    replacement += f" {_cardinal(minute)}"
            else:
                spoken_hour = hour % 12 or 12
                current = _cardinal(spoken_hour)
                following_hour = spoken_hour % 12 + 1
                following = _cardinal(following_hour)
                if minute == 0:
                    replacement = f"{current} Uhr"
                elif minute == 1:
                    replacement = f"eine Minute nach {current}"
                elif minute < 15:
                    replacement = f"{_cardinal(minute)} nach {current}"
                elif minute == 15:
                    replacement = f"Viertel nach {current}"
                elif minute < 30:
                    replacement = f"{_cardinal(30 - minute)} vor halb {following}"
                elif minute == 30:
                    replacement = f"halb {following}"
                elif minute < 45:
                    replacement = f"{_cardinal(minute - 30)} nach halb {following}"
                elif minute == 45:
                    replacement = f"Viertel vor {following}"
                else:
                    minutes_to = 60 - minute
                    if minutes_to == 1:
                        replacement = f"eine Minute vor {following}"
                    else:
                        replacement = f"{_cardinal(minutes_to)} vor {following}"
            record_event(
                "numeric_expression_normalized",
                "german_digits_to_words",
                "clock_time",
                token,
                replacement,
                reason=f"Read a supported German clock time using {self.time_mode} mode.",
            )
            return replacement

        return self._TIME_CANDIDATE_PATTERN.sub(replace, text)

    @staticmethod
    def _is_supported_fraction(token: str, fraction_mode: str) -> bool:
        """Return whether a German slash fraction belongs to the common subset."""
        if fraction_mode != "common":
            return False
        match = regex.fullmatch(
            r"(?P<sign>[+\-−]?)(?P<numerator>\p{Nd}+)[/⁄](?P<denominator>\p{Nd}+)",
            token,
        )
        if match is None:
            return False
        numerator = int(
            "".join(str(unicodedata.decimal(char)) for char in match["numerator"])
        )
        denominator = int(
            "".join(str(unicodedata.decimal(char)) for char in match["denominator"])
        )
        return (
            0 <= numerator <= GermanDigitsToWordsNumberNormalizer.max_value
            and denominator in {1, 2, 3, 4, 5, 8, 10, 16}
        )

    def _replace_fractions(self, text: str) -> str:
        """Read a sourced subset of isolated German slash fractions."""
        fraction_pattern = regex.compile(
            r"(?P<sign>[+\-−]?)(?P<numerator>\p{Nd}+)[/⁄](?P<denominator>\p{Nd}+)"
        )

        def as_int(value: str) -> int:
            return int("".join(str(unicodedata.decimal(char)) for char in value))

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            fraction = match["fraction"]
            if regex.search(r"(?<=\d)[-‐‑‒–—―](?=[+\-−]?\d)", token):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    "fraction_composition_unsupported",
                    token,
                    reason="Mixed fractions and fraction ranges are not supported.",
                )
                return token
            if token != fraction:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    "fraction_suffix_unsupported",
                    token,
                    reason="Attached identifiers or units are not part of fraction reading.",
                )
                return token
            parsed = fraction_pattern.fullmatch(fraction)
            if parsed is None:
                reason = (
                    "Mixed fractions are not supported."
                    if regex.search(r"\s", fraction)
                    else "Only one numerator/denominator pair without suffixes is supported."
                )
                rule = (
                    "mixed_fraction_unsupported"
                    if regex.search(r"\s", fraction)
                    else "malformed_fraction"
                )
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    rule,
                    token,
                    reason=reason,
                )
                return token
            numerator = as_int(parsed["numerator"])
            denominator = as_int(parsed["denominator"])
            if denominator == 0:
                record_event(
                    "invalid_numeric_expression_preserved",
                    "german_digits_to_words",
                    "zero_fraction_denominator",
                    token,
                    reason="A fraction denominator cannot be zero.",
                )
                return token
            if self.fraction_mode != "common":
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    "fraction_mode_required",
                    token,
                    reason="Fraction reading is disabled by configuration.",
                )
                return token
            if not self._is_supported_fraction(fraction, self.fraction_mode):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    "fraction_denominator_unsupported",
                    token,
                    reason="The denominator is outside the documented German fraction subset.",
                )
                return token

            denominator_forms = {
                1: ("Ganzes", "Ganze"),
                2: ("Halb", "Halbe"),
                3: ("Drittel", "Drittel"),
                4: ("Viertel", "Viertel"),
                5: ("Fünftel", "Fünftel"),
                8: ("Achtel", "Achtel"),
                10: ("Zehntel", "Zehntel"),
                16: ("Sechzehntel", "Sechzehntel"),
            }
            singular, plural = denominator_forms[denominator]
            numerator_word = "ein" if numerator == 1 else _cardinal(numerator)
            replacement = f"{numerator_word} {singular if numerator == 1 else plural}"
            if parsed["sign"] in {"-", "−"}:
                replacement = f"minus {replacement}"
            elif parsed["sign"] == "+":
                replacement = f"plus {replacement}"
            record_event(
                "numeric_expression_normalized",
                "german_digits_to_words",
                "common_fraction",
                token,
                replacement,
                reason="Read an isolated German fraction with a supported denominator.",
            )
            return replacement

        return self._FRACTION_CANDIDATE_PATTERN.sub(replace, text)

    def _replace_contextual_years(self, text: str) -> str:
        """Use German year readings only in an explicit Jahr context."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            year_text = match["year"]
            year = int("".join(str(unicodedata.decimal(char)) for char in year_text))
            if match["suffix"]:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    "malformed_contextual_year",
                    token,
                    reason="The year is followed by an identifier-like suffix.",
                )
                return token
            if not 1000 <= year <= 2099:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    "contextual_year_out_of_range",
                    token,
                    reason="Contextual German year readings are limited to 1000–2099.",
                )
                return token
            if 1100 <= year <= 1999:
                century, remainder = divmod(year, 100)
                reading = _cardinal(century) + "hundert"
                if remainder:
                    reading += _cardinal(remainder)
            else:
                reading = _cardinal(year)
            replacement = match["context"] + reading
            record_event(
                "numeric_expression_normalized",
                "german_digits_to_words",
                "contextual_year",
                token,
                replacement,
                reason="Read a year in the explicit German Jahr context.",
            )
            return replacement

        return self._YEAR_CANDIDATE_PATTERN.sub(replace, text)

    @classmethod
    def _measurement_components(
        cls, token: str, measurement_mode: str
    ) -> tuple[str, str, bool] | None:
        """Validate one German quantity and report whether its value is one."""
        match = cls._MEASUREMENT_CANDIDATE_PATTERN.fullmatch(token)
        if (
            match is None
            or measurement_mode != "verbalize"
            or match["suffix"]
            or match["unit"] not in cls._MEASUREMENT_UNITS
        ):
            return None
        amount = match["amount"]
        normalized = "".join(
            (
                str(unicodedata.decimal(char))
                if unicodedata.category(char) == "Nd"
                else char
            )
            for char in amount
        )
        unsigned = normalized.lstrip("+-−")
        integer, separator, fraction = unsigned.partition(",")
        if separator and "," in fraction:
            return None
        separators = [char for char in integer if char in ". \u00a0\u202f"]
        if separators:
            if len(set(separators)) != 1:
                return None
            groups = integer.split(separators[0])
            if not 1 <= len(groups[0]) <= 3 or any(
                len(group) != 3 or not group.isdigit() for group in groups[1:]
            ):
                return None
            integer = "".join(groups)
        elif not integer.isdigit():
            return None
        if (
            not integer.isdigit()
            or (len(integer) > 1 and integer.startswith("0"))
            or (fraction and not fraction.isdigit())
            or len(fraction) > 18
            or int(integer) > cls.max_value
        ):
            return None
        is_one = int(integer) == 1 and (not fraction or set(fraction) <= {"0"})
        return amount, match["unit"], is_one

    def _replace_measurements(self, text: str) -> str:
        """Verbalize configured German measurements or preserve them atomically."""
        range_spans = [
            match.span() for match in self._RANGE_CANDIDATE_PATTERN.finditer(text)
        ]
        scientific_spans = [
            match.span()
            for match in self._SCIENTIFIC_MEASUREMENT_CANDIDATE_PATTERN.finditer(text)
        ]
        for match in self._SCIENTIFIC_MEASUREMENT_CANDIDATE_PATTERN.finditer(text):
            if any(
                start <= match.start() and match.end() <= end
                for start, end in range_spans
            ):
                continue
            record_event(
                "unsupported_numeric_expression_preserved",
                "german_digits_to_words",
                "scientific_measurement_unsupported",
                match.group(),
                reason="Scientific notation combined with a unit is not supported.",
            )

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if any(
                start <= match.start() and match.end() <= end
                for start, end in range_spans
            ):
                return token
            if any(
                start <= match.start() and match.end() <= end
                for start, end in scientific_spans
            ):
                return token
            components = self._measurement_components(token, self.measurement_mode)
            if components is None:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "german_digits_to_words",
                    (
                        "measurement_mode_required"
                        if self.measurement_mode == "preserve"
                        else "unsupported_measurement"
                    ),
                    token,
                    reason=(
                        "Preserved a disabled, malformed, or unsupported German measurement."
                    ),
                )
                return token
            amount, unit, is_one = components
            number_words = self._replace_decimal_percent_expressions(
                amount,
                _cardinal,
                max_value=self.max_value,
                decimal_separator=",",
                decimal_word="komma",
                negative_word="minus",
                positive_word="plus",
                percent_words="",
                fractional_reading="cardinal",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=False,
            )
            if is_one and "," not in amount:
                sign = amount[0] if amount[:1] in {"+", "-", "−"} else ""
                number_words = {"-": "minus ", "−": "minus ", "+": "plus "}.get(
                    sign, ""
                ) + "ein"
            unit_words = self._MEASUREMENT_UNITS[unit]
            if self.lowercase_generated_units:
                unit_words = unit_words.lower()
            replacement = f"{number_words} {unit_words}"
            record_event(
                "numeric_expression_normalized",
                "german_digits_to_words",
                "measurement_quantity",
                token,
                replacement,
                reason="Converted a supported German measurement and its unit.",
            )
            return replacement

        return self._MEASUREMENT_CANDIDATE_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_scientific_currency(cls, token: str) -> bool:
        token = token.strip()
        match = cls._SCIENTIFIC_CURRENCY_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        number = match.group("prefix_number") or match.group("suffix_number")
        return cls._scientific_components(number) is not None

    def _replace_scientific_currency_amounts(self, text: str) -> str:
        """Render explicit currency scientific notation without evaluating it."""
        currency_names = {
            "EUR": "Euro",
            "EURO": "Euro",
            "€": "Euro",
            "CHF": "Schweizer Franken",
            "NAD": "Namibia-Dollar",
            "N$": "Namibia-Dollar",
            "ZAR": "Rand",
        }

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_currency(token):
                return token
            number = match.group("prefix_number") or match.group("suffix_number")
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign:
                number = sign + number
            scientific_match = regex.fullmatch(
                rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", number
            )
            if scientific_match is None:
                return token
            words = self._replace_scientific(scientific_match)
            raw_unit = match.group("prefix") or match.group("suffix")
            unit = "NAD" if raw_unit.upper() == "N$" else raw_unit.upper()
            return f"{words} {currency_names[unit]}"

        return self._SCIENTIFIC_CURRENCY_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        return (
            match is not None
            and cls._scientific_components(match.group("number")) is not None
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render a scientific percentage without evaluating its exponent."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_scientific_percentage(match.group()):
                return match.group()
            number = match.group("number")
            numeric = regex.fullmatch(rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", number)
            if numeric is None:
                return match.group()
            return f"{self._replace_scientific(numeric)} Prozent"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_scientific(cls, match: regex.Match[str]) -> str:
        parts = cls._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("," + fraction if fraction else "")
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            _cardinal,
            max_value=cls.max_value,
            decimal_separator=",",
            decimal_word="komma",
            negative_word="",
            percent_words="",
            fractional_reading="cardinal",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )
        exponent_words = _cardinal(int(exponent))
        if sign in {"-", "−"}:
            words = "minus " + words
        elif sign == "+":
            words = "plus " + words
        if exponent_sign in {"-", "−"}:
            exponent_words = "minus " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "plus " + exponent_words
        return f"{words} mal zehn hoch {exponent_words}"

    @classmethod
    def _parse_scaled_euro_amount(cls, token: str) -> tuple[str, int] | None:
        """Parse explicit, exactly representable German million-scale EUR."""
        match = cls._SCALED_EURO_PATTERN.fullmatch(token)
        if (
            match is None
            or (match.group("prefix") is None and match.group("suffix") is None)
            or (match.group("prefix") is not None and match.group("suffix") is not None)
        ):
            return None
        coefficient = "".join(
            str(unicodedata.decimal(char)) if char.isdecimal() else char
            for char in match.group("coefficient")
        )
        integer, _, fraction = coefficient.partition(",")
        if len(fraction) > 6:
            return None
        coefficient_numerator = int(integer + fraction)
        denominator = 10 ** len(fraction)
        if coefficient_numerator > 999 * denominator:
            return None
        scale_name = match.group("scale").lower()
        if scale_name.startswith("million"):
            scale = 1_000_000
            singular = scale_name == "million"
        else:
            scale = 1_000_000_000
            singular = scale_name == "milliarde"
        if singular != (coefficient_numerator == denominator):
            return None
        numerator = coefficient_numerator * scale
        if numerator % denominator:
            return None
        value = numerator // denominator
        if value > cls.max_value:
            return None
        return match.group("sign"), value

    @classmethod
    def _is_supported_scaled_euro_amount(cls, token: str) -> bool:
        return cls._parse_scaled_euro_amount(token) is not None

    def _replace_scaled_euro_amounts(self, text: str) -> str:
        """Render sourced decimal million/milliard Euro amounts exactly."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_scaled_euro_amount(match.group())
            if parsed is None:
                return match.group()
            sign, value = parsed
            words = self._render_euro_amount(value, None, sign in {"-", "−"})
            return f"plus {words}" if sign == "+" else words

        return self._SCALED_EURO_PATTERN.sub(replace, text)

    @staticmethod
    def _render_euro_amount(value: int, fraction: str | None, negative: bool) -> str:
        """Render an explicitly identified euro amount in German."""
        words = ""
        if value:
            words = "ein Euro" if value == 1 else f"{_cardinal(value)} Euro"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_words = "ein Cent" if cents == 1 else f"{_cardinal(cents)} Cent"
                words = f"{words} und {cents_words}" if words else cents_words
        if not words:
            words = "null Euro"
        return f"minus {words}" if negative else words

    @classmethod
    def _parse_chf_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse German or Swiss decimal notation for an explicit CHF amount."""
        if regex.fullmatch(r"\p{Nd}{1,3}\.\p{Nd}{3}", amount):
            # This may be German thousands grouping or unsupported Swiss
            # three-place decimal notation, so do not choose an interpretation.
            return None
        for decimal_separator in (",", "."):
            grouping = (" ", "'", "’", "\u00a0", "\u202f")
            if decimal_separator == ",":
                grouping = (*grouping, ".")
            parsed = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=decimal_separator,
                grouping_separators=grouping,
            )
            if parsed is not None:
                return parsed
        return None

    @classmethod
    def _parse_regional_currency_amount(
        cls, amount: str
    ) -> tuple[int, str | None] | None:
        """Parse explicit NAD/ZAR amounts without guessing three-digit decimals."""
        return cls._parse_chf_amount(amount)

    @classmethod
    def _is_supported_regional_currency_amount(cls, token: str) -> bool:
        match = cls._REGIONAL_CURRENCY_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_regional_currency_amount(amount) is not None

    def _replace_regional_currency_amounts(self, text: str) -> str:
        """Render explicitly marked Namibian dollars and South African rand."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_regional_currency_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = self._parse_regional_currency_amount(amount)
            code = (match.group("prefix") or match.group("suffix")).upper()
            if code == "N$":
                code = "NAD"
            major_unit = "Namibia-Dollar" if code == "NAD" else "Rand"
            if value:
                words = (
                    f"ein {major_unit}"
                    if value == 1
                    else f"{_cardinal(value)} {major_unit}"
                )
            else:
                words = f"null {major_unit}"
            if fraction is not None:
                cents = int(fraction.ljust(2, "0"))
                if cents:
                    cent_words = (
                        "ein Cent" if cents == 1 else f"{_cardinal(cents)} Cent"
                    )
                    words = f"{words} und {cent_words}"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                return f"minus {words}"
            if sign == "+":
                return f"plus {words}"
            return words

        return self._REGIONAL_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_chf_amount(cls, token: str) -> bool:
        """Validate a complete explicitly marked Swiss-franc amount."""
        match = cls._CHF_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_chf_amount(amount) is not None

    def _replace_chf_amounts(self, text: str) -> str:
        """Render explicitly identified Swiss francs using German forms."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_chf_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = self._parse_chf_amount(amount)
            if value == 1:
                words = "ein Schweizer Franken"
            elif value:
                words = f"{_cardinal(value)} Schweizer Franken"
            else:
                words = "null Schweizer Franken"

            if fraction is not None:
                rappen = int(fraction.ljust(2, "0"))
                if rappen:
                    minor = (
                        "ein Rappen" if rappen == 1 else f"{_cardinal(rappen)} Rappen"
                    )
                    words = f"{words} und {minor}" if value else minor
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                return f"minus {words}"
            if sign == "+":
                return f"plus {words}"
            return words

        return self._CHF_AMOUNT_PATTERN.sub(replace, text)

    @staticmethod
    def protect_unsupported_numbers(
        text: str,
        additional_pattern: regex.Pattern[str] | None = None,
        *,
        time_mode: str = "preserve",
        fraction_mode: str = "preserve",
        measurement_mode: str = "preserve",
    ) -> tuple[str, list[str]]:
        """Protect unsupported forms while allowing supported German literals."""
        protected_patterns = [
            GermanDigitsToWordsNumberNormalizer._ARITHMETIC_PATTERN,
            GermanDigitsToWordsNumberNormalizer._SCIENTIFIC_CURRENCY_PATTERN,
            GermanDigitsToWordsNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN,
            GermanDigitsToWordsNumberNormalizer._SCIENTIFIC_CURRENCY_PERCENT_CANDIDATE,
            GermanDigitsToWordsNumberNormalizer._REGIONAL_CURRENCY_CANDIDATE_PATTERN,
            GermanDigitsToWordsNumberNormalizer._SCALED_EURO_PATTERN,
        ]
        if additional_pattern is not None:
            protected_patterns.append(additional_pattern)
        combined_flags = 0
        for pattern in protected_patterns:
            combined_flags |= pattern.flags
        combined_pattern = regex.compile(
            "(?:" + "|".join(pattern.pattern for pattern in protected_patterns) + ")",
            flags=combined_flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=lambda token: (
                GermanDigitsToWordsNumberNormalizer._is_supported_time(token, time_mode)
                or GermanDigitsToWordsNumberNormalizer._is_supported_fraction(
                    token, fraction_mode
                )
                or GermanDigitsToWordsNumberNormalizer._measurement_components(
                    token, measurement_mode
                )
                is not None
                or GermanDigitsToWordsNumberNormalizer._is_supported_scientific_percentage(
                    token
                )
                or (
                    GermanDigitsToWordsNumberNormalizer._SCIENTIFIC_CURRENCY_PERCENT_CANDIDATE.fullmatch(
                        token.strip()
                    )
                    is None
                    and (
                        GermanDigitsToWordsNumberNormalizer._scientific_components(
                            token
                        )
                        is not None
                        or GermanDigitsToWordsNumberNormalizer._is_supported_scientific_currency(
                            token
                        )
                        or GermanDigitsToWordsNumberNormalizer._is_supported_scaled_euro_amount(
                            token
                        )
                        or BaseNumberNormalizer._is_supported_euro_amount(
                            token,
                            max_value=999_999_999_999,
                            decimal_separator=",",
                            grouping_separators=(".", " ", "\u00a0", "\u202f"),
                            allow_positive_sign=True,
                        )
                        or GermanDigitsToWordsNumberNormalizer._is_supported_chf_amount(
                            token
                        )
                        or GermanDigitsToWordsNumberNormalizer._is_supported_regional_currency_amount(
                            token
                        )
                        or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                            token,
                            max_value=999_999_999_999,
                            decimal_separators=(",",),
                            grouping_separators=(".", " ", "\u00a0", "\u202f"),
                            ambiguous_three_digit_fraction=False,
                            allow_positive_sign=True,
                        )
                    )
                )
            ),
            additional_pattern=combined_pattern,
        )


class GermanWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert German cardinal word expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words class for API metadata.
    """

    digits_to_words_normalizer_class = GermanDigitsToWordsNumberNormalizer
    max_value = 999_999_999_999
    _unsupported_number_prefix_words = frozenset({"minus", "negativ", "negative"})
    _unsupported_number_context_words = frozenset(
        {
            # Spoken arithmetic operators; preserve both operands and the
            # result rather than treating them as independent cardinals.
            "plus",
            "minus",
            "mal",
            "geteilt",
            "durch",
            "gleich",
            "komma",
            "punkt",
            "prozent",
            "euro",
            "cent",
            "drittel",
            "hälfte",
            "viertel",
            "dollar",
            "dollars",
            "franken",
            "uhr",
            "stunde",
            "stunden",
            "minute",
            "minuten",
            "sekunde",
            "sekunden",
            "halb",
            "halbe",
            "halben",
            "halber",
            "halbes",
            "viertel",
            "tag",
            "tage",
            "tagen",
            "woche",
            "wochen",
            "monat",
            "monate",
            "monaten",
            "jahr",
            "jahre",
            "jahren",
            "januar",
            "februar",
            "märz",
            "april",
            "mai",
            "juni",
            "juli",
            "august",
            "september",
            "oktober",
            "november",
            "dezember",
        }
    )
    _SMALL = {word: value for value, word in enumerate(_ONES)}
    _SMALL.update({"ein": 1, "eine": 1})
    _UNIT_PREFIXES = {
        "ein": 1,
        **{word: value for value, word in enumerate(_ONES[2:], 2)},
    }
    _TEN_VALUES = {word: value for value, word in _TENS.items()}
    _SCALES = {
        "tausend": 1_000,
        "million": 1_000_000,
        "millionen": 1_000_000,
        "milliarde": 1_000_000_000,
        "milliarden": 1_000_000_000,
    }
    _SINGULAR_NOUN_SCALES = {"million", "milliarde"}
    _PLURAL_NOUN_SCALES = {"millionen", "milliarden"}

    @classmethod
    def _parse_under_hundred(cls, word: str) -> int | None:
        value = cls._SMALL.get(word)
        if value is not None:
            return value
        ten_value = cls._TEN_VALUES.get(word)
        if ten_value is not None:
            return ten_value
        if "und" not in word:
            return None
        unit_word, ten_word = word.split("und", 1)
        unit = cls._UNIT_PREFIXES.get(unit_word)
        ten = cls._TEN_VALUES.get(ten_word)
        if unit is None or ten is None:
            return None
        return ten + unit

    @classmethod
    def _parse_under_thousand(cls, word: str) -> int | None:
        value = cls._parse_under_hundred(word)
        if value is not None:
            return value
        if "hundert" not in word:
            return None
        coefficient_word, remainder_word = word.split("hundert", 1)
        coefficient = cls._UNIT_PREFIXES.get(coefficient_word or "ein")
        # German also forms the traditional 1100–1900 readings used especially
        # for years (e.g. ``neunzehnhundertfünfundsechzig``). These are
        # independently attested cardinal constructions, not a general license
        # to use arbitrary multiples of hundert.
        if coefficient is None or not (
            1 <= coefficient <= 9 or 11 <= coefficient <= 19
        ):
            return None
        if remainder_word == "undeins":
            # LEO §2.1.2.9.1.f permits optional ``und`` before a final
            # ``eins`` in hundred compounds (``zweihundertundeins``).
            remainder = 1
        else:
            remainder = (
                cls._parse_under_hundred(remainder_word) if remainder_word else 0
            )
        if remainder is None or not 0 <= remainder < 100:
            return None
        return coefficient * 100 + remainder

    @classmethod
    def _parse_compound(cls, word: str) -> int | None:
        if "tausend" not in word:
            return cls._parse_under_thousand(word)
        coefficient_word, remainder_word = word.split("tausend", 1)
        coefficient = (
            cls._parse_under_thousand(coefficient_word) if coefficient_word else 1
        )
        if remainder_word == "undeins":
            # LEO lists both ``tausendeins`` and ``tausendundeins`` forms.
            remainder = 1
        else:
            remainder = (
                cls._parse_under_thousand(remainder_word) if remainder_word else 0
            )
        if (
            coefficient is None
            or not 1 <= coefficient < 1000
            or remainder is None
            or not 0 <= remainder < 1000
        ):
            return None
        return coefficient * 1000 + remainder

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        index = start
        total = 0
        previous_scale = 10**13
        used_scale = False
        while index < len(words):
            word = words[index]
            if word in cls._SCALES:
                # Unlike ``tausend``, million and milliard are nouns and need
                # an explicit agreeing coefficient in a cardinal expression.
                if word != "tausend":
                    return None
                coefficient, scale, end = 1, cls._SCALES[word], index + 1
            else:
                coefficient = cls._parse_compound(word)
                if coefficient is None:
                    return None
                if index + 1 < len(words) and words[index + 1] in cls._SCALES:
                    scale_word = words[index + 1]
                    scale = cls._SCALES[scale_word]
                    if scale_word in cls._SINGULAR_NOUN_SCALES:
                        if coefficient != 1 or word != "eine":
                            return None
                    elif scale_word in cls._PLURAL_NOUN_SCALES and coefficient == 1:
                        return None
                    end = index + 2
                else:
                    if not used_scale and word in {"ein", "eine"}:
                        return None
                    return total + coefficient, index + 1

            if coefficient < 1 or coefficient > 999 or scale >= previous_scale:
                return None
            total += coefficient * scale
            previous_scale = scale
            used_scale = True
            index = end
        return (total, index) if used_scale else None

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Preserve spelled clock phrases such as ``fünf vor acht``."""
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        words = [cls._normalize_word(match.group()) for match in matches]
        if (
            end + 1 < len(words)
            and words[end : end + 2] == ["ist", "gleich"]
            and text[matches[end - 1].end() : matches[end].start()].isspace()
            and text[matches[end].end() : matches[end + 1].start()].isspace()
        ):
            return False
        if (
            end + 1 < len(words)
            and words[end] in {"vor", "nach"}
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
            and cls._can_start_number(words[end + 1])
        ):
            return False
        if (
            start >= 2
            and words[start - 1] in {"vor", "nach"}
            and cls._tokens_share_sentence(text, matches, start - 2, start)
            and (cls._is_number_word(words[start - 2]) or words[start - 2] == "viertel")
        ):
            return False
        return True

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in cls._SCALES
            or cls._parse_compound(word) is not None
            or word == "hundert"
        )
