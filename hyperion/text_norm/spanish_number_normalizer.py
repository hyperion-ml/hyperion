"""Spanish cardinal integers, based on the established num2words rules.

The number forms are independently checked against the upstream cardinal test
vectors: https://github.com/savoirfairelinux/num2words/blob/master/tests/test_es.py
Cardinal spelling and apocope references:
https://www.rae.es/diccionario-estudiante/docs/numerales.pdf
https://www.rae.es/gram%C3%A1tica/sintaxis/la-alternancia-ununo-art%C3%ADculos-y-pronombres-indefinidos
https://unicode.org/cldr/charts/49/summary/es.html
https://www.canada.ca/en/immigration-refugees-citizenship/services/settle-canada/money.html
https://laws-lois.justice.gc.ca/eng/acts/C-52/section-3.html
The conservative currency ambiguity policy preserves a number before
``real/reales`` because the RAE documents both adjectival and monetary uses:
https://dle.rae.es/real
Scientific readings use the RAE's ``por diez elevado a`` construction as
demonstrated in the Xunta de Galicia's mathematics resource:
https://recursos.edu.xunta.gal/sites/default/files/guia-creagal/1639064646/RC_MAT_2ESO_REA01_V01.pdf
Cardinal integers through 999,999,999,999 are supported. The reverse renderer
also handles decimals, signs, percentages, explicit EUR/MXN/PEN/USD and
regional ISO currency amounts, and scientific notation with the sourced
``por diez elevado a`` wording. Scientific percentages append ``por ciento``
as a deterministic composition; the exponent is not evaluated. Explicit
currency-plus-scientific-percent forms remain unchanged. Explicit positive
signs on marked currency amounts are retained with the scoring-convention
word ``más``.

``range_mode="to"`` renders validated ranges with Spanish ``de ... a ...``.
The construction is documented in established Spanish usage as ``de dos a
tres`` (for an interval):
https://espanolavanzado.com/desde-o-de/
Numeric Gregorian dates use the configured input order and are spoken as
``veintinueve de febrero de dos mil veinticuatro``. FundéuRAE gives
day-month-year as the Spanish order, supports ISO YMD in technical contexts,
and documents ``uno``/``primero`` variation for day one; this normalizer uses
the cardinal ``uno`` convention:
https://www.fundeu.es/recomendacion/como-se-escriben-las-fechas/
Simple fractions use a cardinal numerator plus the Spanish fractional form
for denominators 1, 2, 3, 4, 5, 8, 10, and 16. Mixed fractions remain
preserved; terminology and number construction follow FundéuRAE and the DLE:
https://www.fundeu.es/consulta/numerales-fraccionarios-1993/
https://www.fundeu.es/consulta/fracciones-de-la-unidad-1788/
https://dle.rae.es/dieciseisavo
https://dle.rae.es/d%C3%A9cimo
Measurement symbols use the Spanish SI unit names and grammatical agreement.
Symbols are case-sensitive and invariant in written form:
https://www.fundeu.es/consulta/simbolos-2378/
https://www.rae.es/diccionario-estudiante/docs/ortografia.pdf
"""

import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation

import regex


def _with_spanish_positive_sign(words: str, sign: str) -> str:
    """Retain an explicit unary positive sign in Spanish scoring text."""
    return f"más {words}" if sign == "+" else words


_UNITS = (
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
)
_TEENS = (
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
)
_TWENTIES = (
    "veinte",
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
)
_TENS = (
    "",
    "",
    "",
    "treinta",
    "cuarenta",
    "cincuenta",
    "sesenta",
    "setenta",
    "ochenta",
    "noventa",
)
_HUNDREDS = (
    "",
    "ciento",
    "doscientos",
    "trescientos",
    "cuatrocientos",
    "quinientos",
    "seiscientos",
    "setecientos",
    "ochocientos",
    "novecientos",
)


def _under_thousand(value: int) -> str:
    if value < 10:
        return _UNITS[value]
    if value < 20:
        return _TEENS[value - 10]
    if value < 30:
        return _TWENTIES[value - 20]
    if value < 100:
        tens, units = divmod(value, 10)
        return _TENS[tens] if units == 0 else f"{_TENS[tens]} y {_UNITS[units]}"
    if value == 100:
        return "cien"
    hundreds, remainder = divmod(value, 100)
    prefix = _HUNDREDS[hundreds]
    return prefix if remainder == 0 else f"{prefix} {_under_thousand(remainder)}"


def _cardinal(value: int) -> str:
    if value < 0:
        return f"menos {_cardinal(-value)}"
    if value < 1000:
        return _under_thousand(value)
    if value < 1_000_000:
        thousands, remainder = divmod(value, 1000)
        prefix = "mil" if thousands == 1 else f"{_under_thousand(thousands)} mil"
        return prefix if remainder == 0 else f"{prefix} {_under_thousand(remainder)}"
    if value < 1_000_000_000:
        millions, remainder = divmod(value, 1_000_000)
        prefix = "un millón" if millions == 1 else f"{_cardinal(millions)} millones"
        return prefix if remainder == 0 else f"{prefix} {_cardinal(remainder)}"
    if value <= 999_999_999_999:
        billions, remainder = divmod(value, 1_000_000_000)
        prefix = (
            "mil millones" if billions == 1 else f"{_cardinal(billions)} mil millones"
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


class SpanishDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Convert Arabic numerals to Spanish cardinal words.

    Ungrouped cardinal integers, negative cardinals, decimal-comma values, and
    percentages are supported. Ambiguous or unsupported numeric syntax is
    preserved rather than partially converted.
    """

    max_value = 999_999_999_999
    _implemented_structured_modes = frozenset(
        {"range_mode", "date", "fraction_mode", "measurement_mode"}
    )
    _MONTH_NAMES = (
        "enero",
        "febrero",
        "marzo",
        "abril",
        "mayo",
        "junio",
        "julio",
        "agosto",
        "septiembre",
        "octubre",
        "noviembre",
        "diciembre",
    )
    _DATE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<first>\p{Nd}{1,4})(?P<separator>[-/.])"
        r"(?P<second>\p{Nd}{1,2})(?P=separator)(?P<third>\p{Nd}{1,4})"
        r"(?P<suffix>(?:[-/.][\p{L}\p{M}\p{N}_-]+|"
        r"T\p{Nd}{1,2}:\p{Nd}{2}(?::\p{Nd}{2})?(?:Z|[+\-]\p{Nd}{2}:?\p{Nd}{2})?|"
        r"[ \t]+\p{Nd}{1,2}:\p{Nd}{2}(?::\p{Nd}{2})?"
        r"(?:[ \t]*(?:Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}))?))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _FRACTION_ENDPOINT = r"[+\-−]?\p{Nd}+(?:[/⁄][+\-−]?\p{Nd}+)+"
    _FRACTION_RANGE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        rf"{_FRACTION_ENDPOINT}[-‐‑‒–—―]{_FRACTION_ENDPOINT}"
        r"(?:[ \t]*(?:°[cCfF]|mg|kg|km|m))?"
        r"(?P<suffix>[\p{L}\p{M}\p{N}_-]+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _MIXED_FRACTION_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+[ \u00a0\u202f]+\p{Nd}+[/⁄]"
        r"[+\-−]?\p{Nd}+(?:[/⁄]\p{Nd}+)*"
        r"(?:[ \t]+(?:°[cCfF]|mg|kg|km|m|metros?|kilómetros?|"
        r"kilogramos?|miligramos?|euros?|dólares?|pesos?|libras?|reales?|"
        r"(?i:USD|EUR|GBP|MXN|ARS|CLP|COP|PEN|VES|UYU|BOB|CRC|GTQ|PYG|DOP)))?"
        r"(?:[ \t]*\p{Sc}|[\p{L}\p{M}_-]+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _FRACTION_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<currency_prefix>(?i:USD|EUR|GBP|MXN|ARS|CLP|COP|PEN|VES|"
        r"UYU|BOB|CRC|GTQ|PYG|DOP)\s*|\p{Sc}\s*)?"
        r"(?P<sign>[+\-−]?)(?P<numerator>\p{Nd}+)"
        r"(?P<separator>[/⁄])(?P<denominator_sign>[+\-−]?)"
        r"(?P<denominator>\p{Nd}+)"
        r"(?P<suffix>(?:[ \t]*\p{Sc}|[ \t]+(?:°[cCfF]|mg|kg|km|m|metros?|kilómetros?|"
        r"kilogramos?|miligramos?|euros?|dólares?|pesos?|libras?|reales?|"
        r"(?i:USD|EUR|GBP|MXN|ARS|CLP|COP|PEN|VES|UYU|BOB|CRC|GTQ|PYG|DOP))|"
        r"\p{Sc}|(?:[/⁄][+\-−]?\p{Nd}+)*[\p{L}\p{M}_-]*)"
        r")"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/⁄]\p{Nd})"
    )
    _MEASUREMENT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}\p{Sc}.,:/+\-−‐‑‒–—―])"
        r"(?P<amount>[+\-−]?\p{Nd}+(?:[.,:/+\-−]\p{Nd}+|"
        r"[ \u00a0\u202f]\p{Nd}+)*)[ \t]*"
        r"(?P<unit>°[cCfF]|(?i:mg|kg|km|m|miligramas?|kilogramos?|"
        r"kilómetros?|metros?|grados?[ \t]+Celsius|grados?[ \t]+Fahrenheit))"
        r"(?P<suffix>[\p{N}_/-]*)"
        r"(?![.,]\p{Nd})"
    )
    _MEASUREMENT_UNITS = {
        "mg": ("miligramo", "miligramos"),
        "kg": ("kilogramo", "kilogramos"),
        "m": ("metro", "metros"),
        "km": ("kilómetro", "kilómetros"),
        "°C": ("grado Celsius", "grados Celsius"),
        "°F": ("grado Fahrenheit", "grados Fahrenheit"),
    }
    _RANGE_ENDPOINT = (
        r"[+\-−]?(?:\p{Nd}{1,3}(?:\.\p{Nd}{3})+|"
        r"\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}+|\.\p{Nd}{1,2})?"
    )
    _RANGE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        rf"(?P<left>{_RANGE_ENDPOINT})[ \t]*"
        r"(?P<separator>[-‐‑‒–—―])[ \t]*"
        rf"(?P<right>{_RANGE_ENDPOINT})"
        r"(?P<unit>[ \t]*(?:°[cCfF]|mg|kg|km|m))?"
        r"(?P<suffix>[\p{L}\p{M}\p{N}_-]+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd}|"
        r"[ \u00a0\u202f]\p{Nd}{3})"
    )
    _SCIENTIFIC_NUMBER = (
        r"\p{Nd}+(?:[.,]\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*\s*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _LOCALE_DOLLAR_CURRENCIES = {
        "AR": "ARS",
        "ARG": "ARS",
        "CA": "CAD",
        "CAN": "CAD",
        "BZ": "BZD",
        "BLZ": "BZD",
        "CL": "CLP",
        "CHL": "CLP",
        "CO": "COP",
        "COL": "COP",
        "CU": "CUP",
        "CUB": "CUP",
        "DO": "DOP",
        "DOM": "DOP",
        "EC": "USD",
        "ECU": "USD",
        "MX": "MXN",
        "MEX": "MXN",
        "PR": "USD",
        "PRI": "USD",
        "SV": "USD",
        "SLV": "USD",
        "US": "USD",
        "USA": "USD",
        "UY": "UYU",
        "URY": "UYU",
    }
    _LOCALE_QUETZAL_COUNTRIES = {"GT", "GTM"}
    _LOCALE_BS_CURRENCIES = {
        "BO": "BOB",
        "BOL": "BOB",
        "VE": "VES",
        "VEN": "VES",
    }
    _BS_SYMBOL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)(?:Bs\s*"
        r"(?P<prefix_amount>\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:[.,](?P<prefix_fraction>\d{1,2}))?|"
        r"(?P<suffix_amount>\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:[.,](?P<suffix_fraction>\d{1,2}))?\s*Bs)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _BS_SYMBOL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:Bs\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*Bs)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _DOLLAR_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<prefix_sign>[+\-−]?)(?P<prefix_symbol>\$)\s*"
        r"(?P<prefix_amount>\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])|"
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<suffix_sign>[+\-−]?)(?P<suffix_amount>\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*)"
        r"\s*(?P<suffix_symbol>\$)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _CAD_SYMBOL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:(?P<prefix_sign>[+\-−]?)CA\$\s*"
        r"(?P<prefix_amount>\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*)|"
        r"(?P<suffix_sign>[+\-−]?)(?P<suffix_amount>"
        r"\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*)\s*CA\$)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _CAD_SYMBOL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:[+\-−]?CA\$\s*[+\-−]?\s*\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*|"
        r"[+\-−]?\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*\s*CA\$)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    # Spanish ordinal abbreviations use a point followed by a raised
    # indicator. Keep this deliberately bounded to 1–99, whose standard
    # ordinal forms can be rendered compositionally without inventing large
    # ordinal scale names. The apocopated ``.er`` form is valid only for
    # masculine forms ending in primero/tercero.
    _ORDINAL_ABBREVIATION_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.+\-−/:])"
        r"(?P<value>\p{Nd}{1,2})\.(?P<suffix>º|ª|er|os|as)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ORDINAL_ABBREVIATION_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.+\-−/:])"
        r"[+\-−]?\p{Nd}+\.(?:º|ª|er|os|as)(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _DEGREE_AMOUNT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.+\-−/:])"
        r"[+\-−]?\p{Nd}+°(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _PHP_SYMBOL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign_before>[+\-−]?)₱\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<amount>\d{1,3}(?:,\d{3})+|\d+)(?:[.,](?P<fraction>\d{1,2}))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)"
    )
    _PYG_SYMBOL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)₲\s*"
        r"(?P<amount>\d{1,3}(?:,\d{3})+|\d+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)"
    )
    _PYG_SYMBOL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?₲\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _PEN_SYMBOL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign_before>[+\-−]?)S/\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<amount>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<fraction>\d{1,2}))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _PAB_SYMBOL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])"
        r"(?P<sign_before>[+\-−]?)(?:B/\.\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:[.,](?P<prefix_fraction>\d{1,2}))?|"
        r"(?P<suffix_amount>\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:[.,](?P<suffix_fraction>\d{1,2}))?\s*B/\.)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _PAB_SYMBOL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:[+\-−]?B/\.\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"[+\-−]?\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*B/\.)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _CRC_SYMBOL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])"
        r"(?P<sign_before>[+\-−]?)(?:₡\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:[.,](?P<prefix_fraction>\d{1,2}))?|"
        r"(?P<suffix_amount>\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:[.,](?P<suffix_fraction>\d{1,2}))?\s*₡)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)"
    )
    _CRC_SYMBOL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:[+\-−]?₡\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"[+\-−]?\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*₡)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _GTQ_SYMBOL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign_before>[+\-−]?)[Qq]\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<amount>\d{1,3}(?:,\d{3})+|\d+)(?:[.,](?P<fraction>\d{1,2}))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)"
    )
    _GTQ_SYMBOL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?[Qq]\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _MXN_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>MXN)\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)"
        r"\s*(?P<suffix>MXN))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _MXN_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]*)(?:"
        r"MXN\s*[+\-−]*\s*\d+(?:[.,:/−-]\d+)*|"
        r"\d+(?:[.,:/−-]\d+)*\s*MXN)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    # ISO codes are used because Spanish is spoken in countries with different
    # currencies and the corresponding symbols (especially ``$``) are
    # ambiguous. These names follow CLDR's Spanish currency data. Two-place
    # minor-unit renderings are validated for ARS, BOB, BRL, BZD, CAD, CHF,
    # COP, CRC, CUP, DOP, GTQ, HNL, MXN, NIO, PAB, PEN, PHP, USD, UYU, and
    # VES. CLP and PYG have no fractional digits in CLDR; XAF is whole-unit
    # only in this normalizer.
    _REGIONAL_CURRENCIES = {
        "ARS": ("peso argentino", "pesos argentinos"),
        "BOB": ("boliviano", "bolivianos"),
        "BRL": ("real brasileño", "reales brasileños"),
        "CAD": ("dólar canadiense", "dólares canadienses"),
        "BZD": ("dólar beliceño", "dólares beliceños"),
        "CHF": ("franco suizo", "francos suizos"),
        "CLP": ("peso chileno", "pesos chilenos"),
        "COP": ("peso colombiano", "pesos colombianos"),
        "CRC": ("colón costarricense", "colones costarricenses"),
        "CUP": ("peso cubano", "pesos cubanos"),
        "DOP": ("peso dominicano", "pesos dominicanos"),
        "GTQ": ("quetzal guatemalteco", "quetzales guatemaltecos"),
        "HNL": ("lempira hondureño", "lempiras hondureños"),
        "NIO": ("córdoba nicaragüense", "córdobas nicaragüenses"),
        "PAB": ("balboa panameño", "balboas panameños"),
        "PEN": ("sol peruano", "soles peruanos"),
        "PHP": ("peso filipino", "pesos filipinos"),
        "PYG": ("guaraní paraguayo", "guaraníes paraguayos"),
        "UYU": ("peso uruguayo", "pesos uruguayos"),
        "USD": ("dólar estadounidense", "dólares estadounidenses"),
        "VES": ("bolívar venezolano", "bolívares venezolanos"),
        "XAF": ("franco CFA de África Central", "francos CFA de África Central"),
    }
    _REGIONAL_CURRENCY_CODES = "|".join(
        sorted(_REGIONAL_CURRENCIES, key=len, reverse=True)
    )
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:€|EUR|MXN|{_REGIONAL_CURRENCY_CODES}|US\$|\$|euros?)\s*[+\-−]?\s*{_SCIENTIFIC_NUMBER}|[+\-−]?{_SCIENTIFIC_NUMBER}\s*(?:€|EUR|MXN|{_REGIONAL_CURRENCY_CODES}|US\$|\$|euros?))%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _SCALED_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)(?P<amount>(?:\p{{Nd}}{{1,3}}"
        rf"(?:[. \u00a0\u202f]\p{{Nd}}{{3}})+|\p{{Nd}}+)"
        rf"(?:,\p{{Nd}}{{1,2}})?)\s+"
        rf"(?P<scale>mil\s+millones|millón|millones)\s*"
        rf"(?:(?P<of>de)\s*)?"
        rf"(?P<currency>€|EUR|MXN|{_REGIONAL_CURRENCY_CODES}|euros?)"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )
    _SCALED_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"[+\-−]*\p{{Nd}}+(?:[.,:/+\-− \u00a0\u202f]\p{{Nd}}+)*\s+"
        rf"(?:mil\s+mill(?:ó|o)nes|mill(?:ó|o)n(?:es)?)\s*(?:de\s*)?"
        rf"(?:€|EUR|MXN|{_REGIONAL_CURRENCY_CODES}|euros?)"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )
    _REGIONAL_CURRENCY_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>{_REGIONAL_CURRENCY_CODES})\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.(?P<prefix_fraction>\d{1,2})|,(?P<prefix_comma_fraction>\d{1,2}))?|"
        r"(?P<suffix_amount>\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.(?P<suffix_fraction>\d{1,2})|,(?P<suffix_comma_fraction>\d{1,2}))?\s*"
        rf"(?P<suffix>{_REGIONAL_CURRENCY_CODES}))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _REGIONAL_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]*)(?:"
        rf"(?:{_REGIONAL_CURRENCY_CODES})\s*[+\-−]*\s*\d+(?:[.,:/−-]\d+)*|"
        rf"\d+(?:[.,:/−-]\d+)*\s*(?:{_REGIONAL_CURRENCY_CODES}))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_FRANC_AMOUNT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])Fr\.?\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __init__(self, dialect: str | None = None) -> None:
        """Initialize Spanish digit expansion with optional country locale.

        Args:
            dialect: Optional language-country locale (for example,
                ``spa-mex`` or ``es-MX``). It selects a local currency for an
                otherwise ambiguous dollar sign only when the country has a
                corresponding currency in the validated Spanish currency map.
        """
        country = dialect.replace("_", "-").split("-")[-1].upper() if dialect else ""
        self._locale_dollar_currency = self._LOCALE_DOLLAR_CURRENCIES.get(country)
        self._locale_quetzal = country in self._LOCALE_QUETZAL_COUNTRIES
        self._locale_bs_currency = self._LOCALE_BS_CURRENCIES.get(country)

    def qualify_locale_currency_symbols(self, text: str) -> str:
        """Replace country-resolved ``$`` or ``Q`` with explicit ISO codes."""
        code = self._locale_dollar_currency
        if code is not None:

            def qualify_dollar(match: regex.Match[str]) -> str:
                prefix_sign = (
                    match.group("prefix_sign") or match.group("suffix_sign") or ""
                )
                amount = match.group("prefix_amount") or match.group("suffix_amount")
                qualified = f"{prefix_sign}{code} {amount}"
                supported = (
                    self._is_supported_mxn_amount(qualified)
                    if code == "MXN"
                    else self._is_supported_regional_currency_amount(qualified)
                )
                return qualified if supported else match.group()

            text = self._DOLLAR_AMOUNT_PATTERN.sub(qualify_dollar, text)

        if self._locale_quetzal:

            def qualify_quetzal(match: regex.Match[str]) -> str:
                sign_before = match.group("sign_before") or ""
                sign_after = match.group("sign_after") or ""
                if sign_before and sign_after:
                    return match.group()
                sign = sign_before or sign_after
                amount = match.group("amount")
                fraction = match.group("fraction")
                literal = amount if fraction is None else f"{amount}.{fraction}"
                qualified = f"{sign}GTQ {literal}"
                return (
                    qualified
                    if self._is_supported_regional_currency_amount(qualified)
                    else match.group()
                )

            text = self._GTQ_SYMBOL_AMOUNT_PATTERN.sub(qualify_quetzal, text)

        if self._locale_bs_currency:

            def qualify_bs(match: regex.Match[str]) -> str:
                code = self._locale_bs_currency
                amount = match.group("prefix_amount") or match.group("suffix_amount")
                fraction = match.group("prefix_fraction") or match.group(
                    "suffix_fraction"
                )
                literal = amount if fraction is None else f"{amount}.{fraction}"
                sign = match.group("sign") or ""
                qualified = f"{sign}{code} {literal}"
                return (
                    qualified
                    if self._is_supported_regional_currency_amount(qualified)
                    else match.group()
                )

            text = self._BS_SYMBOL_AMOUNT_PATTERN.sub(qualify_bs, text)

        return text

    def qualify_cad_currency_symbol(self, text: str) -> str:
        """Resolve the unambiguous Canadian ``CA$`` symbol to CAD."""

        def qualify(match: regex.Match[str]) -> str:
            sign = match.group("prefix_sign") or match.group("suffix_sign") or ""
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            qualified = f"{sign}CAD {amount}"
            return (
                qualified
                if self._is_supported_regional_currency_amount(qualified)
                else match.group()
            )

        return self._CAD_SYMBOL_AMOUNT_PATTERN.sub(qualify, text)

    def qualify_pen_currency_symbol(self, text: str) -> str:
        """Replace Peru's unambiguous ``S/`` sol symbol with the PEN code."""

        def qualify(match: regex.Match[str]) -> str:
            if match.group("sign_before") and match.group("sign_after"):
                return match.group()
            sign = match.group("sign_before") or match.group("sign_after") or ""
            amount = match.group("amount")
            fraction = match.group("fraction")
            literal = f"{amount}.{fraction}" if fraction is not None else amount
            qualified = f"{sign}PEN {literal}"
            return (
                qualified
                if self._is_supported_regional_currency_amount(qualified)
                else match.group()
            )

        return self._PEN_SYMBOL_AMOUNT_PATTERN.sub(qualify, text)

    def qualify_pab_currency_symbol(self, text: str) -> str:
        """Replace Panama's explicit ``B/.`` balboa symbol with PAB."""

        def qualify(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            sign = sign_before or sign_after
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            fraction = match.group("prefix_fraction") or match.group("suffix_fraction")
            literal = amount if fraction is None else f"{amount}.{fraction}"
            qualified = f"{sign}PAB {literal}"
            return (
                qualified
                if self._is_supported_regional_currency_amount(qualified)
                else match.group()
            )

        return self._PAB_SYMBOL_AMOUNT_PATTERN.sub(qualify, text)

    def qualify_crc_currency_symbol(self, text: str) -> str:
        """Replace Costa Rica's explicit ``₡`` sign with the CRC code."""

        def qualify(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            sign = sign_before or sign_after
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            fraction = match.group("prefix_fraction") or match.group("suffix_fraction")
            literal = amount if fraction is None else f"{amount}.{fraction}"
            qualified = f"{sign}CRC {literal}"
            return (
                qualified
                if self._is_supported_regional_currency_amount(qualified)
                else match.group()
            )

        return self._CRC_SYMBOL_AMOUNT_PATTERN.sub(qualify, text)

    def qualify_php_currency_symbol(self, text: str) -> str:
        """Replace the unambiguous Philippine peso sign with its ISO code."""

        def qualify(match: regex.Match[str]) -> str:
            if match.group("sign_before") and match.group("sign_after"):
                return match.group()
            sign = match.group("sign_before") or match.group("sign_after") or ""
            amount = match.group("amount")
            fraction = match.group("fraction")
            literal = amount if fraction is None else f"{amount}.{fraction}"
            qualified = f"{sign}PHP {literal}"
            return (
                qualified
                if self._is_supported_regional_currency_amount(qualified)
                else match.group()
            )

        return self._PHP_SYMBOL_AMOUNT_PATTERN.sub(qualify, text)

    def qualify_pyg_currency_symbol(self, text: str) -> str:
        """Replace Paraguay's official ``₲`` symbol with the PYG code."""

        def qualify(match: regex.Match[str]) -> str:
            sign = match.group("sign") or ""
            qualified = f"{sign}PYG {match.group('amount')}"
            return (
                qualified
                if self._is_supported_regional_currency_amount(qualified)
                else match.group()
            )

        return self._PYG_SYMBOL_AMOUNT_PATTERN.sub(qualify, text)

    def __call__(self, text: str) -> str:
        """Verbalize supported nonnegative integer numerals in text.

        Args:
            text: Input text containing Arabic numerals.

        Returns:
            Text with supported numerals written as Spanish words.
        """

        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            rf"EUR|€|MXN|{self._REGIONAL_CURRENCY_CODES}|US\$|\$|euros?",
            scale_pattern=r"mil\s+millones|millón|millones",
        )
        text = self._replace_dates(text)
        text = self._replace_ranges(text)
        text = self._replace_fractions(text)
        text = self._replace_measurements(text)
        text = self.qualify_locale_currency_symbols(text)
        text = self.qualify_cad_currency_symbol(text)
        text = self.qualify_php_currency_symbol(text)
        text = self.qualify_pyg_currency_symbol(text)
        text = self.qualify_pen_currency_symbol(text)
        text = self.qualify_pab_currency_symbol(text)
        text = self.qualify_crc_currency_symbol(text)
        text = self._replace_scaled_currency_amounts(text)
        text = self.normalize_ordinal_abbreviations(text)
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="más",
        )
        text = self._replace_mxn_amounts(text)
        text = self._replace_regional_currency_amounts(text)
        text = self._replace_decimal_percent_expressions(
            text,
            _cardinal,
            max_value=self.max_value,
            decimal_separator=",",
            alternate_decimal_separator=".",
            decimal_word="coma",
            negative_word="menos",
            percent_words=" por ciento",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
            ambiguous_single_grouping_separator=True,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def normalize_ordinal_abbreviations(cls, text: str) -> str:
        """Convert unambiguous Spanish ordinal abbreviations from 1.º to 99.º.

        Masculine and feminine indicators produce corresponding canonical
        forms. Plural ``.os`` and ``.as`` indicators produce corresponding
        masculine and feminine plural ordinals. The apocopated ``.er``
        indicator is accepted for 1, 3, 11, 13, and compound values ending in
        1 or 3 from 21 through 99.
        """
        units_masculine = (
            "primero",
            "segundo",
            "tercero",
            "cuarto",
            "quinto",
            "sexto",
            "séptimo",
            "octavo",
            "noveno",
        )
        units_feminine = (
            "primera",
            "segunda",
            "tercera",
            "cuarta",
            "quinta",
            "sexta",
            "séptima",
            "octava",
            "novena",
        )
        teens_masculine = {
            10: "décimo",
            11: "undécimo",
            12: "duodécimo",
            13: "décimo tercero",
            14: "décimo cuarto",
            15: "décimo quinto",
            16: "décimo sexto",
            17: "décimo séptimo",
            18: "décimo octavo",
            19: "décimo noveno",
        }
        tens_masculine = {
            20: "vigésimo",
            30: "trigésimo",
            40: "cuadragésimo",
            50: "quincuagésimo",
            60: "sexagésimo",
            70: "septuagésimo",
            80: "octogésimo",
            90: "nonagésimo",
        }

        def ordinal(value: int, feminine: bool) -> str | None:
            units = units_feminine if feminine else units_masculine
            if value == 1 or value == 3 or 4 <= value <= 9:
                return units[value - 1]
            if value == 2:
                return units[1]
            if value == 10:
                return "décima" if feminine else "décimo"
            if 11 <= value <= 19:
                base = teens_masculine[value]
                if feminine:
                    return (
                        base.replace("décimo", "décima", 1)
                        .replace("undécimo", "undécima", 1)
                        .replace("duodécimo", "duodécima", 1)
                    )
                return base
            if value == 20:
                return "vigésima" if feminine else "vigésimo"
            tens, unit = divmod(value, 10)
            if tens not in range(2, 10):
                return None
            prefix = tens_masculine[tens * 10]
            if feminine:
                prefix = prefix[:-1] + "a"
            if unit == 0:
                return prefix
            return f"{prefix} {units[unit - 1]}"

        def replace(match: regex.Match[str]) -> str:
            raw_value = match.group("value")
            if raw_value.startswith("0"):
                return match.group()
            value = int("".join(str(unicodedata.decimal(c)) for c in raw_value))
            suffix = match.group("suffix").lower()
            if suffix == "er":
                if value not in {1, 3, 11, 13} and not (
                    21 <= value <= 99 and value % 10 in {1, 3}
                ):
                    return match.group()
                if value == 11:
                    return "decimoprimer"
                if value == 13:
                    return "decimotercer"
                word = ordinal(value, feminine=False)
                if word is None:
                    return match.group()
                return word[:-1] if word.endswith("ero") else word
            plural = suffix in {"os", "as"}
            word = ordinal(value, feminine=suffix in {"ª", "as"})
            if word is None:
                return match.group()
            return " ".join(f"{part}s" for part in word.split()) if plural else word

        return cls._ORDINAL_ABBREVIATION_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_ordinal_abbreviation(cls, token: str) -> bool:
        """Return whether a complete ordinal abbreviation is in scope."""
        match = cls._ORDINAL_ABBREVIATION_PATTERN.fullmatch(token)
        if match is None or match.group("value").startswith("0"):
            return False
        value = int("".join(str(unicodedata.decimal(c)) for c in match.group("value")))
        suffix = match.group("suffix").lower()
        if suffix in {"º", "ª", "os", "as"}:
            return value <= 99
        return value in {1, 3, 11, 13} or (21 <= value <= 99 and value % 10 in {1, 3})

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        """Check whether the token is a supported numeric or currency literal."""
        return (
            cls._scaled_currency_components(token) is not None
            or cls._scientific_components(token) is not None
            or BaseNumberNormalizer._is_supported_euro_amount(
                token,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                allow_positive_sign=True,
            )
            or cls._is_supported_mxn_amount(token)
            or cls._is_supported_regional_currency_amount(token)
        )

    @classmethod
    def _scaled_currency_components(
        cls, token: str
    ) -> tuple[regex.Match[str], int, str | None, str] | None:
        """Validate an explicitly coded Spanish million-scale amount."""
        match = cls._SCALED_CURRENCY_PATTERN.fullmatch(token)
        if match is None:
            return None
        raw_currency = match.group("currency")
        normalized_currency = raw_currency.lower()
        currency = (
            "EUR"
            if normalized_currency in {"€", "euros", "euro", "eur"}
            else raw_currency.upper()
        )
        if normalized_currency in {"euro", "euros"} and match.group("of") is None:
            return None
        parsed = BaseNumberNormalizer._parse_euro_amount(
            match.group("amount"),
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
        )
        if parsed is None:
            return None
        value, fraction = parsed
        scale = regex.sub(r"\s+", " ", match.group("scale").lower())
        if scale != "mil millones":
            exact_one = value == 1 and (
                fraction is None or not any(ch != "0" for ch in fraction)
            )
            if scale.endswith("s") == exact_one:
                return None
        elif value > 999:
            # The coefficient in ``N mil millones`` is conventionally 1–999;
            # larger values require a different long-scale construction.
            return None
        if currency not in {"EUR", "MXN"} and currency not in cls._REGIONAL_CURRENCIES:
            return None
        return match, value, fraction, currency

    def _replace_scaled_currency_amounts(self, text: str) -> str:
        """Expand Spanish million-scale amounts with an explicit currency."""

        def replace(match: regex.Match[str]) -> str:
            components = self._scaled_currency_components(match.group())
            if components is None:
                return match.group()
            parsed_match, value, fraction, currency = components
            amount = parsed_match.group("amount")
            scale = regex.sub(r"\s+", " ", parsed_match.group("scale").lower())
            if fraction is None:
                if scale == "mil millones" and value == 1:
                    coefficient = ""
                else:
                    coefficient = self._apocopate_currency_count(_cardinal(value))
            else:
                coefficient = BaseNumberNormalizer._replace_decimal_percent_expressions(
                    amount,
                    _cardinal,
                    max_value=self.max_value,
                    decimal_separator=",",
                    decimal_word="coma",
                    negative_word="",
                    percent_words="",
                    grouping_separators=(".", " ", "\u00a0", "\u202f"),
                    fractional_reading="digits",
                    ambiguous_three_digit_fraction=False,
                )
            if currency == "EUR":
                plural_currency = "euros"
            elif currency == "MXN":
                plural_currency = "pesos mexicanos"
            else:
                plural_currency = self._REGIONAL_CURRENCIES[currency][1]
            words = f"{coefficient + ' ' if coefficient else ''}{scale} de {plural_currency}"
            sign = parsed_match.group("sign")
            if sign in {"-", "−"}:
                return f"menos {words}"
            return _with_spanish_positive_sign(words, sign)

        return self._SCALED_CURRENCY_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_regional_currency_amount(cls, token: str) -> bool:
        """Check a whole-unit amount marked by a Spanish-locale ISO code."""
        match = cls._REGIONAL_CURRENCY_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        digits = amount.replace(",", "")
        code = (match.group("prefix") or match.group("suffix")).upper()
        fraction = (
            match.group("prefix_fraction")
            or match.group("suffix_fraction")
            or match.group("prefix_comma_fraction")
            or match.group("suffix_comma_fraction")
        )
        if fraction is not None:
            if code not in {
                "ARS",
                "BOB",
                "BRL",
                "CAD",
                "BZD",
                "CHF",
                "CRC",
                "COP",
                "CUP",
                "DOP",
                "GTQ",
                "HNL",
                "NIO",
                "PAB",
                "PEN",
                "PHP",
                "UYU",
                "VES",
                "USD",
            }:
                return False
            return (
                BaseNumberNormalizer._parse_euro_amount(
                    f"{amount}.{fraction}",
                    max_value=cls.max_value,
                    decimal_separator=".",
                    grouping_separators=(",",),
                )
                is not None
            )
        if code in {
            "ARS",
            "BOB",
            "BRL",
            "CAD",
            "BZD",
            "CHF",
            "CRC",
            "COP",
            "CUP",
            "DOP",
            "GTQ",
            "HNL",
            "NIO",
            "PAB",
            "PHP",
            "UYU",
            "VES",
            "USD",
        } and re.fullmatch(r"\d{1,3},\d{3}", amount):
            # With no locale, a lone comma followed by three digits could be
            # either a grouping mark or a three-place decimal separator.
            return False
        return (len(digits) == 1 or not digits.startswith("0")) and int(
            digits
        ) <= cls.max_value

    def _replace_regional_currency_amounts(self, text: str) -> str:
        """Expand whole amounts for explicitly identified regional currencies."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_regional_currency_amount(token):
                return token
            sign = match.group("sign_before") or match.group("sign_after") or ""

            def apply_sign(words: str) -> str:
                return _with_spanish_positive_sign(words, sign)

            code = (match.group("prefix") or match.group("suffix")).upper()
            value_text = match.group("prefix_amount") or match.group("suffix_amount")
            value = int(value_text.replace(",", ""))
            fraction = (
                match.group("prefix_fraction")
                or match.group("suffix_fraction")
                or match.group("prefix_comma_fraction")
                or match.group("suffix_comma_fraction")
            )
            if code == "PEN" and fraction is not None:
                parsed = BaseNumberNormalizer._parse_euro_amount(
                    f"{value_text}.{fraction}",
                    max_value=self.max_value,
                    decimal_separator=".",
                    grouping_separators=(",",),
                )
                if parsed is None:
                    return token
                value, fraction = parsed
                return apply_sign(
                    self._render_pen_amount(value, fraction, sign in {"-", "−"})
                )
            if code == "USD" and fraction is not None:
                parsed = BaseNumberNormalizer._parse_euro_amount(
                    f"{value_text}.{fraction}",
                    max_value=self.max_value,
                    decimal_separator=".",
                    grouping_separators=(",",),
                )
                if parsed is None:
                    return token
                value, fraction = parsed
                return apply_sign(
                    self._render_usd_amount(value, fraction, sign in {"-", "−"})
                )
            if code == "CHF" and fraction is not None:
                parsed = BaseNumberNormalizer._parse_euro_amount(
                    f"{value_text}.{fraction}",
                    max_value=self.max_value,
                    decimal_separator=".",
                    grouping_separators=(",",),
                )
                if parsed is None:
                    return token
                value, fraction = parsed
                singular, plural = self._REGIONAL_CURRENCIES[code]
                return apply_sign(
                    self._render_centavo_currency_amount(
                        value,
                        fraction,
                        sign in {"-", "−"},
                        singular,
                        plural,
                        "céntimo",
                        "céntimos",
                    )
                )
            if code == "ARS" and fraction is not None:
                parsed = BaseNumberNormalizer._parse_euro_amount(
                    f"{value_text}.{fraction}",
                    max_value=self.max_value,
                    decimal_separator=".",
                    grouping_separators=(",",),
                )
                if parsed is None:
                    return token
                value, fraction = parsed
                return apply_sign(
                    self._render_ars_amount(value, fraction, sign in {"-", "−"})
                )
            if code == "BOB" and fraction is not None:
                parsed = BaseNumberNormalizer._parse_euro_amount(
                    f"{value_text}.{fraction}",
                    max_value=self.max_value,
                    decimal_separator=".",
                    grouping_separators=(",",),
                )
                if parsed is None:
                    return token
                value, fraction = parsed
                return apply_sign(
                    self._render_bob_amount(value, fraction, sign in {"-", "−"})
                )
            if (
                code
                in {
                    "BZD",
                    "BRL",
                    "CAD",
                    "CRC",
                    "CUP",
                    "COP",
                    "HNL",
                    "NIO",
                    "PHP",
                    "VES",
                }
                and fraction is not None
            ):
                parsed = BaseNumberNormalizer._parse_euro_amount(
                    f"{value_text}.{fraction}",
                    max_value=self.max_value,
                    decimal_separator=".",
                    grouping_separators=(",",),
                )
                if parsed is None:
                    return token
                value, fraction = parsed
                singular, plural = self._REGIONAL_CURRENCIES[code]
                if code in {
                    "BRL",
                    "BZD",
                    "CAD",
                    "CRC",
                    "COP",
                    "CUP",
                    "PHP",
                    "VES",
                }:
                    minor_singular, minor_plural = (
                        ("céntimo", "céntimos")
                        if code in {"CRC", "VES"}
                        else ("centavo", "centavos")
                    )
                    return apply_sign(
                        self._render_centavo_currency_amount(
                            value,
                            fraction,
                            sign in {"-", "−"},
                            singular,
                            plural,
                            minor_singular,
                            minor_plural,
                        )
                    )
                return apply_sign(
                    self._render_centavo_currency_amount(
                        value, fraction, sign in {"-", "−"}, singular, plural
                    )
                )
            if code == "PAB" and fraction is not None:
                parsed = BaseNumberNormalizer._parse_euro_amount(
                    f"{value_text}.{fraction}",
                    max_value=self.max_value,
                    decimal_separator=".",
                    grouping_separators=(",",),
                )
                if parsed is None:
                    return token
                value, fraction = parsed
                singular, plural = self._REGIONAL_CURRENCIES[code]
                return apply_sign(
                    self._render_centavo_currency_amount(
                        value,
                        fraction,
                        sign in {"-", "−"},
                        singular,
                        plural,
                        "centésimo",
                        "centésimos",
                    )
                )
            if code == "UYU" and fraction is not None:
                parsed = BaseNumberNormalizer._parse_euro_amount(
                    f"{value_text}.{fraction}",
                    max_value=self.max_value,
                    decimal_separator=".",
                    grouping_separators=(",",),
                )
                if parsed is None:
                    return token
                value, fraction = parsed
                singular, plural = self._REGIONAL_CURRENCIES[code]
                return apply_sign(
                    self._render_centavo_currency_amount(
                        value,
                        fraction,
                        sign in {"-", "−"},
                        singular,
                        plural,
                        "centésimo",
                        "centésimos",
                    )
                )
            if code == "DOP" and fraction is not None:
                parsed = BaseNumberNormalizer._parse_euro_amount(
                    f"{value_text}.{fraction}",
                    max_value=self.max_value,
                    decimal_separator=".",
                    grouping_separators=(",",),
                )
                if parsed is None:
                    return token
                value, fraction = parsed
                return apply_sign(
                    self._render_dop_amount(value, fraction, sign in {"-", "−"})
                )
            if code == "GTQ" and fraction is not None:
                parsed = BaseNumberNormalizer._parse_euro_amount(
                    f"{value_text}.{fraction}",
                    max_value=self.max_value,
                    decimal_separator=".",
                    grouping_separators=(",",),
                )
                if parsed is None:
                    return token
                value, fraction = parsed
                return apply_sign(
                    self._render_gtq_amount(value, fraction, sign in {"-", "−"})
                )
            singular, plural = self._REGIONAL_CURRENCIES[code]
            if value == 1:
                amount_words = f"un {singular}"
            elif value and value >= 1_000_000 and value % 1_000_000 == 0:
                amount_words = f"{_cardinal(value)} de {plural}"
            else:
                amount_words = (
                    f"{self._apocopate_currency_count(_cardinal(value))} {plural}"
                )
            if sign in {"-", "−"}:
                return f"menos {amount_words}"
            return apply_sign(amount_words)

        return self._REGIONAL_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    def _render_ars_amount(self, value: int, fraction: str, negative: bool) -> str:
        """Render Argentine pesos and centavos without rounding."""
        if value == 1:
            words = "un peso argentino"
        elif value:
            words = (
                f"{self._apocopate_currency_count(_cardinal(value))} pesos argentinos"
            )
        else:
            words = ""

        cents = int(fraction.ljust(2, "0"))
        if cents:
            cents_words = "un centavo" if cents == 1 else f"{_cardinal(cents)} centavos"
            if value:
                words = f"{words} con {cents_words}"
            else:
                words = f"{cents_words} de peso argentino"
        elif not words:
            words = "cero pesos argentinos"
        return f"menos {words}" if negative else words

    def _render_bob_amount(self, value: int, fraction: str, negative: bool) -> str:
        """Render Bolivianos and centavos without rounding."""
        if value == 1:
            words = "un boliviano"
        elif value:
            words = f"{self._apocopate_currency_count(_cardinal(value))} bolivianos"
        else:
            words = ""

        cents = int(fraction.ljust(2, "0"))
        if cents:
            cents_words = "un centavo" if cents == 1 else f"{_cardinal(cents)} centavos"
            words = (
                f"{words} con {cents_words}" if value else f"{cents_words} de boliviano"
            )
        elif not words:
            words = "cero bolivianos"
        return f"menos {words}" if negative else words

    def _render_centavo_currency_amount(
        self,
        value: int,
        fraction: str,
        negative: bool,
        singular: str,
        plural: str,
        minor_singular: str = "centavo",
        minor_plural: str = "centavos",
    ) -> str:
        """Render a regional currency amount whose minor unit is a centavo."""
        if value == 1:
            words = f"un {singular}"
        elif value and value >= 1_000_000 and value % 1_000_000 == 0:
            words = f"{_cardinal(value)} de {plural}"
        elif value:
            words = f"{self._apocopate_currency_count(_cardinal(value))} {plural}"
        else:
            words = ""

        cents = int(fraction.ljust(2, "0"))
        if cents:
            cents_words = (
                f"un {minor_singular}"
                if cents == 1
                else f"{_cardinal(cents)} {minor_plural}"
            )
            words = (
                f"{words} con {cents_words}"
                if value
                else f"{cents_words} de {singular}"
            )
        elif not words:
            words = f"cero {plural}"
        return f"menos {words}" if negative else words

    def _render_dop_amount(self, value: int, fraction: str, negative: bool) -> str:
        """Render Dominican pesos and centavos without rounding."""
        if value == 1:
            words = "un peso dominicano"
        elif value and value >= 1_000_000 and value % 1_000_000 == 0:
            words = f"{_cardinal(value)} de pesos dominicanos"
        elif value:
            words = (
                f"{self._apocopate_currency_count(_cardinal(value))} "
                "pesos dominicanos"
            )
        else:
            words = ""

        cents = int(fraction.ljust(2, "0"))
        if cents:
            cents_words = "un centavo" if cents == 1 else f"{_cardinal(cents)} centavos"
            words = (
                f"{words} con {cents_words}"
                if value
                else f"{cents_words} de peso dominicano"
            )
        elif not words:
            words = "cero pesos dominicanos"
        return f"menos {words}" if negative else words

    def _render_gtq_amount(self, value: int, fraction: str, negative: bool) -> str:
        """Render Guatemalan quetzales and centavos without rounding."""
        if value == 1:
            words = "un quetzal guatemalteco"
        elif value and value >= 1_000_000 and value % 1_000_000 == 0:
            words = f"{_cardinal(value)} de quetzales guatemaltecos"
        elif value:
            words = (
                f"{self._apocopate_currency_count(_cardinal(value))} "
                "quetzales guatemaltecos"
            )
        else:
            words = ""

        cents = int(fraction.ljust(2, "0"))
        if cents:
            cents_words = "un centavo" if cents == 1 else f"{_cardinal(cents)} centavos"
            words = (
                f"{words} con {cents_words}"
                if value
                else f"{cents_words} de quetzal guatemalteco"
            )
        elif not words:
            words = "cero quetzales guatemaltecos"
        return f"menos {words}" if negative else words

    def _render_usd_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render US dollars and centavos in Spanish without rounding."""
        if value == 1:
            words = "un dólar estadounidense"
        elif value and value >= 1_000_000 and value % 1_000_000 == 0:
            words = f"{_cardinal(value)} de dólares estadounidenses"
        else:
            words = (
                f"{self._apocopate_currency_count(_cardinal(value))} "
                "dólares estadounidenses"
            )

        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cent_words = (
                    "un centavo"
                    if cents == 1
                    else f"{self._apocopate_currency_count(_cardinal(cents))} centavos"
                )
                words = (
                    f"{cent_words} de dólar estadounidense"
                    if value == 0
                    else f"{words} con {cent_words}"
                )
        return f"menos {words}" if negative else words

    def _render_pen_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render Peruvian soles and céntimos with up to two decimals."""
        if value == 1:
            words = "un sol peruano"
        elif value and value >= 1_000_000 and value % 1_000_000 == 0:
            words = f"{_cardinal(value)} de soles peruanos"
        else:
            words = f"{self._apocopate_currency_count(_cardinal(value))} soles peruanos"

        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_words = (
                    "un céntimo" if cents == 1 else f"{_cardinal(cents)} céntimos"
                )
                words = (
                    f"{cents_words} de sol peruano"
                    if value == 0
                    else f"{words} con {cents_words}"
                )
        return f"menos {words}" if negative else words

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Spanish scientific notation with either decimal mark."""
        if "," in token and "." in token:
            return None
        separator = "," if "," in token else "."
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=separator, max_value=cls.max_value
        )
        if parts is not None and len(parts[2]) == 3:
            return None
        return parts

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        return (
            match is not None
            and cls._scientific_components(match.group("number")) is not None
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render Spanish scientific percentages without evaluating exponents."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_percentage(token):
                return token
            number = match.group("number")
            scientific = regex.fullmatch(rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", number)
            if scientific is None:
                return token
            return f"{self._replace_scientific(scientific)} por ciento"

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
            decimal_separator="," if fraction else ",",
            alternate_decimal_separator=".",
            decimal_word="coma",
            negative_word="",
            percent_words="",
            ambiguous_three_digit_fraction=False,
            ambiguous_single_grouping_separator=True,
        )
        exponent_words = _cardinal(int(exponent))
        if sign in {"-", "−"}:
            words = "menos " + words
        elif sign == "+":
            words = "más " + words
        if exponent_sign in {"-", "−"}:
            exponent_words = "menos " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "más " + exponent_words
        return f"{words} por diez elevado a {exponent_words}"

    @classmethod
    def _is_supported_mxn_amount(cls, token: str) -> bool:
        """Check one complete MXN expression using Mexican separators."""
        match = cls._MXN_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return (
            BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=".",
                grouping_separators=(",", " ", "\u00a0", "\u202f"),
            )
            is not None
        )

    def _replace_mxn_amounts(self, text: str) -> str:
        """Expand explicitly coded Mexican-peso amounts."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_mxn_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=self.max_value,
                decimal_separator=".",
                grouping_separators=(",", " ", "\u00a0", "\u202f"),
            )
            sign = match.group("sign_before") or match.group("sign_after") or ""
            words = self._render_mxn_amount(value, fraction, sign in {"-", "−"})
            return _with_spanish_positive_sign(words, sign)

        return self._MXN_AMOUNT_PATTERN.sub(replace, text)

    def _render_mxn_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render Mexican pesos and centavos using conventional Spanish forms."""
        if value == 1:
            words = "un peso mexicano"
        elif value and value >= 1_000_000 and value % 1_000_000 == 0:
            words = f"{_cardinal(value)} de pesos mexicanos"
        else:
            words = (
                f"{self._apocopate_currency_count(_cardinal(value))} pesos mexicanos"
            )

        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cent_words = (
                    "un centavo" if cents == 1 else f"{_cardinal(cents)} centavos"
                )
                words = (
                    f"{cent_words} de peso mexicano"
                    if value == 0
                    else f"{words} con {cent_words}"
                )
        return f"menos {words}" if negative else words

    @staticmethod
    def _apocopate_currency_count(words: str) -> str:
        """Use Spanish masculine apocope before euro and céntimo nouns."""
        if words.endswith("veintiuno"):
            return words[:-3] + "ún"
        if words.endswith(" uno"):
            return words[:-3] + "un"
        if words == "uno":
            return "un"
        return words

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render one explicitly identified euro amount in Spanish."""
        if value == 1:
            words = "un euro"
        elif value:
            words = f"{self._apocopate_currency_count(_cardinal(value))} euros"
        else:
            words = "cero euros"

        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cent_words = (
                    "un céntimo"
                    if cents == 1
                    else f"{self._apocopate_currency_count(_cardinal(cents))} céntimos"
                )
                words = f"{words} con {cent_words}" if value else cent_words
        return f"menos {words}" if negative else words

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Protect unsupported forms while allowing supported Spanish literals."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=lambda token: (
                SpanishDigitsToWordsNumberNormalizer._is_supported_scientific_percentage(
                    token
                )
                or SpanishDigitsToWordsNumberNormalizer._is_supported_currency_amount(
                    token
                )
                or SpanishDigitsToWordsNumberNormalizer._is_supported_ordinal_abbreviation(
                    token
                )
                or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                    token,
                    max_value=SpanishDigitsToWordsNumberNormalizer.max_value,
                    decimal_separators=(",", "."),
                    grouping_separators=(".", " ", "\u00a0", "\u202f"),
                    ambiguous_three_digit_fraction=False,
                    ambiguous_single_grouping_separator=True,
                )
            ),
            additional_pattern=regex.compile(
                rf"(?:{SpanishDigitsToWordsNumberNormalizer._SCALED_CURRENCY_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._MXN_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._REGIONAL_CURRENCY_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._BS_SYMBOL_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._PYG_SYMBOL_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._CAD_SYMBOL_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._PAB_SYMBOL_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._CRC_SYMBOL_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._GTQ_SYMBOL_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._RANGE_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._DATE_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._FRACTION_RANGE_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._MIXED_FRACTION_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._FRACTION_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._MEASUREMENT_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._ORDINAL_ABBREVIATION_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._DEGREE_AMOUNT_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._UNSUPPORTED_FRANC_AMOUNT_CANDIDATE_PATTERN.pattern}|"
                rf"{SpanishDigitsToWordsNumberNormalizer._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern})",
                flags=SpanishDigitsToWordsNumberNormalizer._SCALED_CURRENCY_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._MXN_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._REGIONAL_CURRENCY_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._BS_SYMBOL_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._PYG_SYMBOL_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._CAD_SYMBOL_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._PAB_SYMBOL_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._CRC_SYMBOL_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._GTQ_SYMBOL_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._RANGE_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._DATE_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._FRACTION_RANGE_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._MIXED_FRACTION_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._FRACTION_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._MEASUREMENT_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._ORDINAL_ABBREVIATION_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._DEGREE_AMOUNT_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._UNSUPPORTED_FRANC_AMOUNT_CANDIDATE_PATTERN.flags
                | SpanishDigitsToWordsNumberNormalizer._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags,
            ),
        )

    @classmethod
    def _is_supported_range(cls, token: str, range_mode: str) -> bool:
        """Validate complete Spanish range syntax and both numeric endpoints."""
        match = cls._RANGE_CANDIDATE_PATTERN.fullmatch(token)
        if (
            match is None
            or match.group("unit")
            or match.group("suffix")
            or range_mode != "to"
        ):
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
            integer, _, fraction = (
                unsigned.replace("\u00a0", " ").replace("\u202f", " ").partition(",")
            )
            groups = integer.split(".")
            if len(groups) > 1 and len(groups[-1]) in {1, 2}:
                if len(groups) != 2:
                    return False
                integer, fraction = groups[0], groups[1]
            else:
                integer = "".join(groups)
            integer = integer.replace(" ", "")
            if not integer.isdigit() or len(fraction) > 18:
                return False
            if int(integer) > cls.max_value:
                return False
        return True

    def _replace_ranges(self, text: str) -> str:
        """Render supported ranges using Spanish ``de ... a ...`` wording."""
        date_spans = [
            match.span() for match in self._DATE_CANDIDATE_PATTERN.finditer(text)
        ]

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if any(
                start <= match.start() and match.end() <= end
                for start, end in date_spans
            ):
                return token
            if not self._is_supported_range(token, self.range_mode):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "spanish_digits_to_words",
                    "range_preserved",
                    token,
                    reason=(
                        "The range is disabled, out of range, or has an "
                        "unsupported unit."
                    ),
                )
                return token

            left = self._render_range_endpoint(match.group("left"))
            right = self._render_range_endpoint(match.group("right"))
            if regex.search(r"\p{Nd}", left) or regex.search(r"\p{Nd}", right):
                record_event(
                    "ambiguous_expression_preserved",
                    "spanish_digits_to_words",
                    "ambiguous_range_endpoint",
                    token,
                    reason=(
                        "At least one endpoint has an ambiguous or unsupported "
                        "Spanish numeric format."
                    ),
                )
                return token
            replacement = f"de {left} a {right}"
            record_event(
                "numeric_expression_normalized",
                "spanish_digits_to_words",
                "numeric_range",
                token,
                replacement,
                reason="Read a supported Spanish numeric range.",
            )
            return replacement

        return self._RANGE_CANDIDATE_PATTERN.sub(replace, text)

    @staticmethod
    def _render_range_endpoint(endpoint: str) -> str:
        """Reuse Spanish's existing numeral renderer for a validated endpoint."""
        normalizer = SpanishDigitsToWordsNumberNormalizer(range_mode="preserve")
        return normalizer(endpoint)

    @classmethod
    def _date_components(
        cls, token: str, date_order: str | None
    ) -> tuple[int, int, int] | None:
        """Parse a valid supported Gregorian date under explicit input order."""
        match = cls._DATE_CANDIDATE_PATTERN.fullmatch(token)
        if match is None or match.group("suffix") or date_order is None:
            return None
        fields = [
            "".join(str(unicodedata.decimal(char)) for char in match.group(name))
            for name in ("first", "second", "third")
        ]
        first, second, third = fields
        if date_order == "YMD":
            if len(first) != 4 or len(second) > 2 or len(third) > 2:
                return None
            year, month, day = int(first), int(second), int(third)
        else:
            if len(third) != 4 or len(first) > 2 or len(second) > 2:
                return None
            year = int(third)
            month, day = (
                (int(first), int(second))
                if date_order == "MDY"
                else (int(second), int(first))
            )
        if not 1000 <= year <= 2099:
            return None
        try:
            date(year, month, day)
        except ValueError:
            return None
        return year, month, day

    def _replace_dates(self, text: str) -> str:
        """Read valid dates using configured input order and Spanish grammar."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            components = self._date_components(token, self.date_order)
            if components is None:
                rule = (
                    "date_order_required"
                    if self.date_order is None
                    else "invalid_gregorian_date"
                )
                reason = (
                    "Preserved the date because input order is unspecified."
                    if self.date_order is None
                    else "Preserved an invalid, unsupported, or suffixed date."
                )
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "spanish_digits_to_words",
                    rule,
                    token,
                    reason=reason,
                )
                return token

            year, month, day = components
            day_words = "uno" if day == 1 else _cardinal(day)
            replacement = (
                f"{day_words} de {self._MONTH_NAMES[month - 1]} de {_cardinal(year)}"
            )
            record_event(
                "numeric_expression_normalized",
                "spanish_digits_to_words",
                "gregorian_date",
                token,
                replacement,
                reason=(
                    f"Read a valid Gregorian date using configured "
                    f"{self.date_order} input order."
                ),
            )
            return replacement

        return self._DATE_CANDIDATE_PATTERN.sub(replace, text)

    @classmethod
    def _fraction_components(
        cls, match: regex.Match[str], fraction_mode: str
    ) -> tuple[int, int, str] | None:
        """Parse a supported simple fraction without reducing its value."""
        if (
            fraction_mode != "common"
            or match.group("currency_prefix")
            or match.group("suffix")
            or match.group("denominator_sign")
        ):
            return None
        numerator_text = match.group("numerator")
        denominator_text = match.group("denominator")
        if any(
            len(value) > 1 and unicodedata.decimal(value[0]) == 0
            for value in (numerator_text, denominator_text)
        ):
            return None
        numerator = int(
            "".join(str(unicodedata.decimal(char)) for char in numerator_text)
        )
        denominator = int(
            "".join(str(unicodedata.decimal(char)) for char in denominator_text)
        )
        if (
            numerator == 0
            or numerator > cls.max_value
            or denominator not in {1, 2, 3, 4, 5, 8, 10, 16}
        ):
            return None
        return numerator, denominator, match.group("sign")

    def _replace_fractions(self, text: str) -> str:
        """Read a bounded set of Spanish simple fractions without arithmetic."""
        date_spans = [
            match.span() for match in self._DATE_CANDIDATE_PATTERN.finditer(text)
        ]
        protected_spans = [
            match.span()
            for pattern in (
                self._DATE_CANDIDATE_PATTERN,
                self._FRACTION_RANGE_CANDIDATE_PATTERN,
                self._MIXED_FRACTION_CANDIDATE_PATTERN,
            )
            for match in pattern.finditer(text)
        ]
        for pattern, rule, reason in (
            (
                self._FRACTION_RANGE_CANDIDATE_PATTERN,
                "fraction_range_unsupported",
                "Preserved the complete range because fraction endpoints are unsupported.",
            ),
            (
                self._MIXED_FRACTION_CANDIDATE_PATTERN,
                "mixed_fraction_unsupported",
                "Preserved the complete mixed fraction; only simple fractions are supported.",
            ),
        ):
            for match in pattern.finditer(text):
                if any(
                    start <= match.start() and match.end() <= end
                    for start, end in date_spans
                ):
                    continue
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "spanish_digits_to_words",
                    rule,
                    match.group(),
                    reason=reason,
                )

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if any(
                start <= match.start() and match.end() <= end
                for start, end in protected_spans
            ):
                return token
            if self.fraction_mode != "common":
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "spanish_digits_to_words",
                    "fraction_mode_required",
                    token,
                    reason="Preserved the fraction because fraction reading is disabled.",
                )
                return token
            if (
                match.group("denominator")
                and int(
                    "".join(
                        str(unicodedata.decimal(char))
                        for char in match.group("denominator")
                    )
                )
                == 0
            ):
                rule = "zero_fraction_denominator"
                reason = "A fraction with a zero denominator is unsupported."
            elif match.group("suffix"):
                rule = "malformed_fraction"
                reason = "Preserved a malformed or suffixed fraction atomically."
            elif any(
                len(value) > 1 and unicodedata.decimal(value[0]) == 0
                for value in (match.group("numerator"), match.group("denominator"))
            ):
                rule = "leading_zero_fraction"
                reason = "Preserved a fraction with a zero-padded component."
            else:
                rule = "unsupported_fraction"
                reason = "The fraction is outside the validated Spanish subset."
            components = self._fraction_components(match, self.fraction_mode)
            if components is None:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "spanish_digits_to_words",
                    rule,
                    token,
                    reason=reason,
                )
                return token

            numerator, denominator, sign = components
            numerator_words = _cardinal(numerator)
            if numerator == 1:
                numerator_words = self._apocopate_currency_count(numerator_words)
            if denominator == 1:
                denominator_word = "entero" if numerator == 1 else "enteros"
            else:
                denominator_word = {
                    2: "medio",
                    3: "tercio",
                    4: "cuarto",
                    5: "quinto",
                    8: "octavo",
                    10: "décimo",
                    16: "dieciseisavo",
                }[denominator]
                if numerator != 1:
                    denominator_word += "s"
            replacement = f"{numerator_words} {denominator_word}"
            if sign in {"-", "−"}:
                replacement = f"menos {replacement}"
            elif sign == "+":
                replacement = f"más {replacement}"
            record_event(
                "numeric_expression_normalized",
                "spanish_digits_to_words",
                "simple_fraction",
                token,
                replacement,
                reason="Read a supported Spanish fraction without simplifying it.",
            )
            return replacement

        return self._FRACTION_CANDIDATE_PATTERN.sub(replace, text)

    def _replace_measurements(self, text: str) -> str:
        """Read supported Spanish measurements when explicitly enabled."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            amount = match.group("amount")
            unit = match.group("unit")
            if self.measurement_mode != "verbalize":
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "spanish_digits_to_words",
                    "measurement_mode_required",
                    token,
                    reason="Measurement reading is disabled.",
                )
                return token
            if match.group("suffix") or unit not in self._MEASUREMENT_UNITS:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "spanish_digits_to_words",
                    "unsupported_measurement",
                    token,
                    reason="The unit spelling or quantity syntax is unsupported.",
                )
                return token

            normalized = "".join(
                (
                    str(unicodedata.decimal(char))
                    if unicodedata.category(char) == "Nd"
                    else char
                )
                for char in amount
            ).replace("−", "-")
            if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
                normalized,
                max_value=self.max_value,
                decimal_separators=(",", "."),
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=False,
                ambiguous_single_grouping_separator=True,
            ):
                record_event(
                    "ambiguous_expression_preserved",
                    "spanish_digits_to_words",
                    "ambiguous_measurement_amount",
                    token,
                    reason="The quantity has ambiguous or unsupported numeric syntax.",
                )
                return token

            spoken_amount = BaseNumberNormalizer._replace_decimal_percent_expressions(
                normalized,
                _cardinal,
                max_value=self.max_value,
                decimal_separator=",",
                alternate_decimal_separator=".",
                decimal_word="coma",
                negative_word="menos",
                positive_word="más",
                percent_words=" por ciento",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=False,
                ambiguous_single_grouping_separator=True,
            )
            if regex.search(r"\p{Nd}", spoken_amount):
                record_event(
                    "ambiguous_expression_preserved",
                    "spanish_digits_to_words",
                    "ambiguous_measurement_amount",
                    token,
                    reason="The quantity could not be rendered without ambiguity.",
                )
                return token

            unsigned = normalized.lstrip("+-")
            canonical = unsigned.replace("\u00a0", " ").replace("\u202f", " ")
            if "," in canonical:
                canonical = canonical.replace(".", "").replace(",", ".")
            elif "." in canonical:
                if canonical.count(".") > 1:
                    canonical = canonical.replace(".", "")
                else:
                    _, fraction = canonical.split(".")
                    if len(fraction) == 3:
                        record_event(
                            "ambiguous_expression_preserved",
                            "spanish_digits_to_words",
                            "ambiguous_measurement_amount",
                            token,
                            reason="A period followed by three digits is ambiguous grouping.",
                        )
                        return token
            canonical = canonical.replace(" ", "")
            try:
                numeric_value = Decimal(canonical)
            except InvalidOperation:
                return token

            singular, plural = self._MEASUREMENT_UNITS[unit]
            unit_words = singular if abs(numeric_value) == 1 else plural
            if self.lowercase_generated_units:
                unit_words = unit_words.lower()
            if not any(separator in normalized for separator in (",", ".")):
                spoken_amount = self._apocopate_currency_count(spoken_amount)
            replacement = f"{spoken_amount} {unit_words}"
            record_event(
                "numeric_expression_normalized",
                "spanish_digits_to_words",
                "measurement_quantity",
                token,
                replacement,
                reason="Read a supported Spanish measurement and applied unit agreement.",
            )
            return replacement

        return self._MEASUREMENT_CANDIDATE_PATTERN.sub(replace, text)


class SpanishWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert Spanish cardinal word expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter, retained for
            API compatibility. Parsing uses the explicit Spanish rules below.
    """

    digits_to_words_normalizer_class = SpanishDigitsToWordsNumberNormalizer
    _supports_conservative_currency_ambiguity = True
    _zero_words = frozenset(["cero"])
    max_value = 999_999_999_999
    _unsupported_number_prefix_words = frozenset(
        {"menos", "negativo", "negativa", "negativos", "negativas"}
    )
    _unsupported_number_context_words = frozenset(
        {
            "coma",
            "punto",
            "por",
            "ciento",
            "cientos",
            "porcentaje",
            # A Spanish long-scale billón is 10**12, beyond this parser's
            # declared maximum. Keep the complete phrase intact rather than
            # converting only its coefficient.
            "billon",
            "billón",
            "billones",
            "tercio",
            "tercios",
            "medio",
            "media",
            "mitad",
            "cuarto",
            "cuartos",
            "euro",
            "euros",
            "céntimo",
            "céntimos",
            "centavo",
            "centavos",
            "dólar",
            "dólares",
            "peso",
            "pesos",
            "yen",
            "yenes",
            "libra",
            "libras",
            "hora",
            "horas",
            "minuto",
            "minutos",
            "segundo",
            "segundos",
            "mediodía",
            "medianoche",
            "enero",
            "febrero",
            "marzo",
            "abril",
            "mayo",
            "junio",
            "julio",
            "agosto",
            "septiembre",
            "setiembre",
            "octubre",
            "noviembre",
            "diciembre",
        }
    )
    _MONTHS = frozenset(
        {
            "enero",
            "febrero",
            "marzo",
            "abril",
            "mayo",
            "junio",
            "julio",
            "agosto",
            "septiembre",
            "setiembre",
            "octubre",
            "noviembre",
            "diciembre",
        }
    )

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        base_accept = super()._accept_number_span_in_text(
            text, matches, words, start, end
        )
        if not base_accept:
            previous = cls._previous_word_in_sentence(text, matches, start)
            separator = (
                text[matches[start - 1].end() : matches[start].start()] if start else ""
            )
            # ``ciento`` is a percent marker in ``por ciento``. It should not
            # suppress an independent number after an explicit list separator.
            independent_after_ciento = (
                previous == "ciento"
                and any(char in separator for char in ",;:")
                and cls._accept_number_span_at(words, start)
                and cls._following_word_in_sentence(text, matches, end)
                not in cls._unsupported_number_context_words
            )
            if not independent_after_ciento:
                return False

        # RAE lists ``ciento`` as an alternative for 100, but before a noun
        # Spanish uses the apocopated form ``cien``. Avoid rewriting a
        # potentially malformed/incomplete ``ciento + word`` as a cardinal.
        if words[start:end] == ["ciento"] and end < len(matches):
            gap = text[matches[end - 1].end() : matches[end].start()]
            if cls._is_joinable_gap(gap):
                return False

        # A conjunction after an unparseable million-scale phrase must not
        # make the following cardinal look independent. For example,
        # ``millón y cinco`` has no expressed coefficient; preserve the whole
        # phrase. If the scale phrase before ``y`` is valid (``dos millones y
        # cinco``), the parser treats the conjunction as a boundary and the
        # cardinals remain independent rather than adding them.
        if (
            start >= 2
            and words[start - 1] == "y"
            and words[start - 2]
            in (cls._MILLION_WORDS | cls._MILLARDO_WORDS | {"billón", "billones"})
        ):
            conjunction = start - 1
            valid_prefix = False
            for phrase_start in range(conjunction):
                if not all(
                    cls._is_joinable_gap(
                        text[matches[index].end() : matches[index + 1].start()]
                    )
                    for index in range(phrase_start, conjunction - 1)
                ):
                    continue
                parsed_prefix = cls._parse_expression(words, phrase_start)
                if parsed_prefix is not None and parsed_prefix[1] == conjunction:
                    valid_prefix = True
                    break
            if not valid_prefix:
                return False

        # A numerator with ``de cada`` is a ratio/fractional construction, not
        # a standalone cardinal expression supported by this parser.
        if (end + 1 < len(words) and words[end : end + 2] == ["de", "cada"]) or (
            start >= 2
            and words[start - 2 : start] == ["de", "cada"]
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            return False

        # Preserve spoken fractional constructions such as ``dos y medio``
        # without converting only their cardinal numerator.
        if end < len(words) and words[end] == "y":
            if (
                end + 1 < len(words)
                and words[end + 1]
                in {
                    "medio",
                    "media",
                    "medios",
                    "medias",
                    "cuarto",
                    "cuartos",
                    "tercio",
                    "tercios",
                }
            ) or (
                end + 2 < len(words)
                and words[end + 1] in {"un", "una"}
                and words[end + 2] in {"cuarto", "tercio"}
            ):
                return False

        # ``veinte y uno`` is not a standard Spanish cardinal spelling; avoid
        # converting either component as if it were an independent list.
        if (
            start >= 2
            and words[start - 1] == "y"
            and words[start - 2] == "veinte"
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            return False
        if (
            end + 1 < len(words)
            and words[end] == "y"
            and words[start:end] == ["veinte"]
            and words[end + 1] in cls._SMALL_VALUES
            and 1 <= cls._SMALL_VALUES[words[end + 1]] <= 9
        ):
            return False
        # ``uno y otro`` is a pronominal expression, not a cardinal list.
        if (
            words[start:end] == ["uno"]
            and end + 1 < len(words)
            and words[end] in {"y", "u"}
            and words[end + 1] in {"otro", "otra", "otros", "otras"}
        ):
            return False

        # In Spanish dates, the day precedes ``de`` and a month name. Do not
        # normalize just the day while leaving the rest of the date in words.
        if (
            end + 1 < len(words)
            and words[end] == "de"
            and words[end + 1] in cls._MONTHS
        ):
            return False
        # A year following ``de`` is also part of a written date (``de enero
        # de dos mil veinticinco``).
        if (
            start >= 2
            and words[start - 1] == "de"
            and words[start - 2] in cls._MONTHS
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            return False

        # Preserve clear clock-time introductions (``a las dos``, ``son las
        # dos``); ``las dos manzanas`` remains an ordinary cardinal phrase.
        clock_hour_start = (
            start >= 1
            and words[start - 1] == "las"
            and (start == 1 or words[start - 2] in {"a", "son"})
            and cls._tokens_share_sentence(text, matches, start - 1, start)
        )
        if clock_hour_start:
            tail = tuple(words[end : end + 3])
            has_clock_cue = (
                end == len(words)
                or tail[:2] in {("en", "punto"), ("y", "media"), ("y", "cuarto")}
                or tail[:2] in {("menos", "cuarto"), ("menos", "un")}
                or (
                    len(tail) >= 2
                    and tail[0] in {"y", "menos"}
                    and tail[1] in cls._SMALL_VALUES
                    and 1 <= cls._SMALL_VALUES[tail[1]] <= 59
                )
                or (
                    len(tail) >= 1
                    and tail[0] in cls._SMALL_VALUES
                    and 1 <= cls._SMALL_VALUES[tail[0]] <= 59
                    and (
                        end + 1 == len(words) or words[end + 1] in {"minuto", "minutos"}
                    )
                )
                or tail == ("de", "la", "tarde")
                or tail == ("de", "la", "mañana")
                or tail == ("de", "la", "noche")
            )
            if has_clock_cue:
                return False

        # When the hour span is rejected above, also reject a numeric minute
        # later in the same ``las X y/menos Y`` clock phrase.
        if start >= 2 and words[start - 1] in {"y", "menos"}:
            hour_start = start - 2
            has_clock_intro = (
                hour_start >= 1
                and words[hour_start - 1] in {"la", "las"}
                and (hour_start == 1 or words[hour_start - 2] in {"a", "es", "son"})
                and cls._tokens_share_sentence(text, matches, hour_start - 1, start)
            )
            minute = cls._SMALL_VALUES.get(words[start])
            hour = (
                1
                if words[hour_start] in {"un", "una", "uno"}
                else cls._SMALL_VALUES.get(words[hour_start])
            )
            if (
                has_clock_intro
                and minute is not None
                and 1 <= minute <= 59
                and hour is not None
            ):
                return False

        return True

    def _preserve_conservative_currency_ambiguity(
        self,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        if (
            getattr(self, "currency_ambiguity_policy", "legacy") != "conservative"
            or end >= len(matches)
            or words[end] not in {"real", "reales"}
            or not self._is_joinable_gap(
                text[matches[end - 1].end() : matches[end].start()]
            )
        ):
            return False

        span = (matches[start].start(), matches[end].end())
        record_event(
            "ambiguous_expression",
            "spanish_word_to_digits",
            "ambiguous_currency_unit",
            text[span[0] : span[1]],
            input_span=span,
            reason=(
                "real/reales can be an adjective or a monetary noun; "
                "the conservative policy preserves the complete phrase."
            ),
        )
        return True

    _SMALL_VALUES = {
        **{word: value for value, word in enumerate(_UNITS)},
        **{word: value + 10 for value, word in enumerate(_TEENS)},
        **{word: value + 20 for value, word in enumerate(_TWENTIES)},
        **{word: value * 10 for value, word in enumerate(_TENS) if word},
    }
    _SMALL_VALUES.update(
        {
            "veintiun": 21,
            "veintiún": 21,
            "veintiuna": 21,
            "dieciseis": 16,
            "veintidos": 22,
            "veintitres": 23,
            "veintiseis": 26,
        }
    )
    _HUNDRED_VALUES = {
        **{word: value * 100 for value, word in enumerate(_HUNDREDS) if word},
        "cien": 100,
        "ciento": 100,
    }
    _HUNDRED_VALUES.update(
        {
            "doscientas": 200,
            "trescientas": 300,
            "cuatrocientas": 400,
            "quinientas": 500,
            "seiscientas": 600,
            "setecientas": 700,
            "ochocientas": 800,
            "novecientas": 900,
        }
    )
    _MILLION_WORDS = {"millon", "millón", "millones"}
    _MILLARDO_WORDS = {"millardo", "millardos"}
    _NON_APOCOPATED_ONE_FORMS = frozenset({"uno", "una", "veintiuno", "veintiuna"})
    _APOCOPATED_ONE_FORMS = frozenset({"un", "veintiun", "veintiún"})
    _ONE_FORMS = _NON_APOCOPATED_ONE_FORMS | _APOCOPATED_ONE_FORMS
    _NUMBER_WORDS = (
        frozenset(_SMALL_VALUES)
        | frozenset(_HUNDRED_VALUES)
        | frozenset({"mil", "y"})
        | frozenset(_MILLION_WORDS)
        | frozenset(_MILLARDO_WORDS)
    )

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one Spanish unit, teen, tens, or hundreds expression."""
        if start >= len(words):
            return None

        word = words[start]
        if word in cls._SMALL_VALUES:
            value = cls._SMALL_VALUES[word]
            end = start + 1
            if value >= 30 and end + 1 < len(words) and words[end] == "y":
                unit_word = words[end + 1]
                unit = (
                    1
                    if unit_word in {"un", "una"}
                    else cls._SMALL_VALUES.get(unit_word)
                )
                if unit is not None and 1 <= unit <= 9:
                    return value + unit, end + 2
            return value, end

        if word in {"un", "una"}:
            # These forms are valid before a scale, but are also common
            # articles. The scale parser below rejects them as bare cardinals.
            return 1, start + 1

        hundred = cls._HUNDRED_VALUES.get(word)
        if hundred is None:
            return None
        end = start + 1
        if word == "cien":
            return hundred, end
        if word == "ciento":
            remainder = cls._parse_under_thousand(words, end)
            if remainder is None or not 0 < remainder[0] < 100:
                return None
            return 100 + remainder[0], remainder[1]
        if end < len(words):
            remainder = cls._parse_under_thousand(words, end)
            if remainder is not None and 0 < remainder[0] < 100:
                return hundred + remainder[0], remainder[1]
        return hundred, end

    @classmethod
    def _parse_expression(cls, words: list[str], start: int) -> tuple[int, int] | None:
        """Parse a complete descending Spanish cardinal scale expression."""
        if start >= len(words):
            return None

        # RAE lists ``cien o ciento`` for 100. The ordinary number parser
        # handles ``ciento`` before a lower cardinal (ciento uno); this case
        # handles the attested complete standalone alternative.
        if words[start] == "ciento" and (
            start + 1 == len(words) or not cls._is_number_word(words[start + 1])
        ):
            return 100, start + 1

        # ``mil`` is used directly for 1,000; unlike ``millón``, it does not
        # take an expressed ``un``/``uno``/``una`` coefficient in standard
        # cardinal composition (RAE numeral table).
        if words[start] in {"un", "uno", "una"} and start + 1 < len(words):
            if words[start + 1] == "mil":
                return None

        index = start
        total = 0
        previous_scale = 10**13
        used_scale = False

        while index < len(words):
            if used_scale and words[index] == "y":
                # The RAE cardinal table uses ``y`` between tens and units,
                # not between completed thousand/million groups. Treat it as
                # an ordinary conjunction separating independent expressions.
                return total, index
            if used_scale and previous_scale >= 1_000_000 and words[index] == "de":
                # Spanish scale nouns such as ``millón`` take ``de`` before
                # their quantified noun: ``un millón de personas``.
                return total, index
            if (
                used_scale
                and previous_scale == 1_000
                and words[index] not in cls._NUMBER_WORDS
                and words[index] != "de"
            ):
                # Unlike ``millón``, adjectival ``mil`` directly modifies a
                # noun: ``mil personas``. End the numeric span before that
                # noun instead of rejecting the complete cardinal expression.
                return total, index
            if (
                words[index] == "mil"
                and index + 1 < len(words)
                and words[index + 1] in cls._MILLION_WORDS
            ):
                if words[index + 1] != "millones":
                    return None
                coefficient, scale, end = 1, 1_000_000_000, index + 2
            else:
                parsed = cls._parse_under_thousand(words, index)
                if parsed is None:
                    # RAE classifies millón/millones as nouns that require a
                    # determiner. Do not infer an exact coefficient from a
                    # bare scale noun (especially plural ``millones``).
                    if not used_scale and words[index] == "mil":
                        coefficient, scale, end = 1, 1_000, index + 1
                    else:
                        return None
                else:
                    coefficient, after_coefficient = parsed
                    if (
                        after_coefficient < len(words)
                        and words[after_coefficient] == "mil"
                    ):
                        # ``mil`` is masculine: a coefficient ending in uno,
                        # una, or veintiuno must use its apocopated form
                        # (``veintiún mil``, ``ciento un mil``).
                        if (
                            words[after_coefficient - 1] in cls._ONE_FORMS
                            and words[after_coefficient - 1]
                            not in cls._APOCOPATED_ONE_FORMS
                        ):
                            return None
                        if (
                            after_coefficient + 1 < len(words)
                            and words[after_coefficient + 1] in cls._MILLION_WORDS
                        ):
                            scale, end = 1_000_000_000, after_coefficient + 2
                        else:
                            scale, end = 1_000, after_coefficient + 1
                    elif (
                        after_coefficient < len(words)
                        and words[after_coefficient] in cls._MILLION_WORDS
                    ):
                        scale_word = words[after_coefficient]
                        if (scale_word in {"millon", "millón"}) != (coefficient == 1):
                            return None
                        if coefficient == 1 and words[index:after_coefficient] != [
                            "un"
                        ]:
                            return None
                        if (
                            coefficient > 1
                            and words[after_coefficient - 1]
                            in cls._NON_APOCOPATED_ONE_FORMS
                        ):
                            return None
                        scale, end = 1_000_000, after_coefficient + 1
                    elif (
                        after_coefficient < len(words)
                        and words[after_coefficient] in cls._MILLARDO_WORDS
                    ):
                        scale, end = 1_000_000_000, after_coefficient + 1
                        scale_word = words[after_coefficient]
                        if (scale_word == "millardo") != (coefficient == 1):
                            return None
                        if coefficient == 1 and words[index:after_coefficient] != [
                            "un"
                        ]:
                            return None
                        if (
                            coefficient > 1
                            and words[after_coefficient - 1]
                            in cls._NON_APOCOPATED_ONE_FORMS
                        ):
                            return None
                    else:
                        if used_scale and coefficient < 1000:
                            return total + coefficient, after_coefficient
                        if not used_scale and words[index] in {"un", "una"}:
                            return None
                        return (
                            (coefficient, after_coefficient) if not used_scale else None
                        )

            if coefficient < 1 or coefficient > 999 or scale >= previous_scale:
                return None
            total += coefficient * scale
            previous_scale = scale
            used_scale = True
            index = end
            if (
                words[end - 1] in cls._MILLARDO_WORDS
                and index < len(words)
                and words[index] in cls._NUMBER_WORDS
                and words[index] != "y"
            ):
                # FundéuRAE treats ``millardo`` as a count noun, not as a
                # composable scale adjective. Preserve constructions such as
                # ``dos millardos tres millones`` instead of interpreting
                # them as a single cardinal expression. ``y`` remains a
                # boundary between independent numbers, not an additive link.
                return None

        return (total, index) if used_scale else None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse Spanish cardinal grammar without consulting reverse output."""
        return cls._parse_expression(words, start)

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Preserve Spanish number words adjacent to unsupported symbols."""
        return not cls._has_adjacent_unsupported_number_symbol(
            text, matches, start, end
        )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in cls._SMALL_VALUES
            or word in cls._HUNDRED_VALUES
            or word in {"un", "una", "mil"}
            or word in cls._MILLION_WORDS
            or word in cls._MILLARDO_WORDS
        )
