"""French cardinal integers checked against num2words test vectors.

The examples are from the upstream tests at:
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_fr.py
The 71 form follows the Office québécois de la langue française reference:
https://vitrinelinguistique.oqlf.gouv.qc.ca/24631/la-prononciation/prononciation-des-nombres/prononciation-de-et-dans-les-nombres-composes
The French decimal comma and percentage spelling follow the Government of
Canada Language Portal's number guidance and the Académie française entry for
``pour cent``:
https://nos-langues.canada.ca/fr/cles-de-la-redaction/nombre
https://www.academie-francaise.fr/pourcent-au-lieu-de-pour-cent
https://fr.khanacademy.org/math/terminales-technologiques/x73c12dcea9f2e5f7-calcul-numerique-notation-scientifique/x73c12dcea9f2e5f7-notation-scientifique/v/scientific-notation-examples
The milliard scale, its plural agreement, and mixed large-number examples follow the Government of Canada Language Portal: https://nos-langues.canada.ca/fr/cles-de-la-redaction/mille-million-milliard
Cardinal integers through 999,999,999,999, decimal-comma values, negative values,
percentages, and explicitly marked EUR amounts are supported. Fractional
parts without zeros are spoken as
cardinals (for example, ``3,5`` as ``trois virgule cinq``); a fractional part
containing zero is spoken digitwise to preserve its written precision.
Scientific notation is rendered as ``<mantissa> fois dix puissance <exponent>``;
the exponent is spoken rather than evaluated.
Explicit CHF amounts are also supported using ``franc suisse`` and
``centime``; only the unambiguous ``CHF`` code identifies this currency.
Swiss decimal-point and French decimal-comma forms are accepted in CHF
amounts, following the Swiss SECO examples (including ``1.99 fr.``).
https://www.seco.admin.ch/fr/faq-oip
Explicit unary positive signs on supported currency amounts use ``plus`` as a
deterministic scoring convention, consistent with the French mathematical
sign vocabulary; this does not claim a specific conversational currency
prosody.
"""

import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation

import regex

_ONES = (
    "zéro",
    "un",
    "deux",
    "trois",
    "quatre",
    "cinq",
    "six",
    "sept",
    "huit",
    "neuf",
    "dix",
    "onze",
    "douze",
    "treize",
    "quatorze",
    "quinze",
    "seize",
)
_TENS = {20: "vingt", 30: "trente", 40: "quarante", 50: "cinquante", 60: "soixante"}
_REGIONAL_TENS = {
    "septante": 70,
    "huitante": 80,
    "octante": 80,
    "nonante": 90,
}
_MAX_CARDINAL_VALUE = 999_999_999_999
_FRENCH_CODED_CURRENCY_CODES = "XOF|XAF|XPF|DZD|MAD|TND|HTG|DJF|KMF|MGA|GNF|BIF|CDF|RWF|MUR|SCR|MRU|LBP|VUV|USD|GBP"
_FRENCH_ORDINAL_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    r"(?P<number>\p{Nd}+)(?P<suffix>ers|res|er|re|ds|des|e|es|d|de)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[+\-−]\p{Nd})",
    flags=regex.IGNORECASE,
)
_FRENCH_SMALL_ORDINALS = {
    3: "troisième",
    4: "quatrième",
    5: "cinquième",
    6: "sixième",
    7: "septième",
    8: "huitième",
    9: "neuvième",
    10: "dixième",
    11: "onzième",
    12: "douzième",
    13: "treizième",
    14: "quatorzième",
    15: "quinzième",
    16: "seizième",
}
_FRENCH_ORDINAL_FINALS = {
    "un": "unième",
    "deux": "deuxième",
    "trois": "troisième",
    "quatre": "quatrième",
    "cinq": "cinquième",
    "six": "sixième",
    "sept": "septième",
    "huit": "huitième",
    "neuf": "neuvième",
    "dix": "dixième",
    "onze": "onzième",
    "douze": "douzième",
    "treize": "treizième",
    "quatorze": "quatorzième",
    "quinze": "quinzième",
    "seize": "seizième",
}
_FRENCH_TENS_ORDINALS = {
    20: "vingtième",
    30: "trentième",
    40: "quarantième",
    50: "cinquantième",
    60: "soixantième",
    70: "soixante-dixième",
    80: "quatre-vingtième",
    90: "quatre-vingt-dixième",
}
_FRENCH_LARGE_ORDINALS = {100: "centième", 1_000: "millième"}

_FRENCH_SCIENTIFIC_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
    r"(?:[eE]|\s*[xX×*·⋅]\s*10(?:\^|\*\*))"
    r"[+\-−]?\p{Nd}+"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰\p{Sc}]|[.,:/+\-−]\p{Nd})"
)
_FRENCH_SCIENTIFIC_NUMBER = (
    r"\p{Nd}+(?:,\p{Nd}+)?"
    r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
    r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*\s*[+\-−]?\p{Nd}+))"
)
_FRENCH_SCIENTIFIC_PERCENT_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    rf"(?P<number>[+\-−]?{_FRENCH_SCIENTIFIC_NUMBER})%"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})"
)
_FRENCH_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:EUR|€|CHF|CAD|\$|(?i:{_FRENCH_CODED_CURRENCY_CODES}))\s*[+\-−]?\s*{_FRENCH_SCIENTIFIC_NUMBER}|[+\-−]?{_FRENCH_SCIENTIFIC_NUMBER}\s*(?:EUR|€|CHF|CAD|\$|(?i:{_FRENCH_CODED_CURRENCY_CODES})))%"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
    flags=regex.IGNORECASE,
)
_FRENCH_SCALED_EURO_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    r"(?P<sign>[+\-−]?)(?P<amount>"
    r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    r"(?:,\p{Nd}{1,2})?)\s+"
    r"(?P<scale>million|millions|milliard|milliards)\s*"
    r"(?:d[’']\s*)?(?P<currency>euros|EUR|€)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
    flags=regex.IGNORECASE,
)
_FRENCH_SCALED_EURO_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
    r"[+\-−]?\p{Nd}+(?:[., \u00a0\u202f]\p{Nd}+)*\s+"
    r"(?:million|millions|milliard|milliards)\s*"
    r"(?:d[’']\s*)?(?:euros|EUR|€)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
    flags=regex.IGNORECASE,
)
_FRENCH_CURRENCY_ARITHMETIC_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
    rf"[+\-−]?\s*(?:EUR|€|CHF|CAD|\$|(?i:{_FRENCH_CODED_CURRENCY_CODES}))"
    rf"\s*[+\-−]?\s*\p{{Nd}}+(?:[,.]\p{{Nd}}+)?"
    rf"(?:\s+(?:million|millions|milliard|milliards))?\s*[+\-−]\s*"
    rf"\p{{Nd}}+(?:[,.]\p{{Nd}}+)?|"
    rf"[+\-−]?\s*\p{{Nd}}+(?:[,.]\p{{Nd}}+)?\s*[+\-−]\s*"
    rf"\p{{Nd}}+(?:[,.]\p{{Nd}}+)?"
    rf"(?:\s+(?:million|millions|milliard|milliards))?\s*"
    rf"(?:EUR|€|CHF|CAD|\$|(?i:{_FRENCH_CODED_CURRENCY_CODES}))|"
    rf"[+\-−]?\s*\p{{Nd}}+(?:[,.]\p{{Nd}}+)?\s+"
    rf"(?:million|millions|milliard|milliards)\s*(?:d[’']\s*)?"
    rf"(?:euros|EUR|€)\s*[+\-−]\s*\p{{Nd}}+(?:[,.]\p{{Nd}}+)?"
    rf")"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
    flags=regex.IGNORECASE,
)


def _with_french_sign(words: str, sign: str) -> str:
    """Add a parsed unary sign using French mathematical sign words."""
    if sign in {"-", "−"}:
        return f"moins {words}"
    if sign == "+":
        return f"plus {words}"
    return words


def _under_hundred(value: int) -> str:
    if value < len(_ONES):
        return _ONES[value]
    if value < 20:
        return f"dix-{_ONES[value - 10]}"
    if value < 70:
        tens, ones = divmod(value, 10)
        tens_word = _TENS[tens * 10]
        if ones == 0:
            return tens_word
        return f"{tens_word} et un" if ones == 1 else f"{tens_word}-{_ONES[ones]}"
    if value < 80:
        return (
            "soixante et onze"
            if value == 71
            else f"soixante-{_under_hundred(value - 60)}"
        )
    if value < 100:
        remainder = value - 80
        return (
            "quatre-vingts"
            if remainder == 0
            else f"quatre-vingt-{_under_hundred(remainder)}"
        )
    raise ValueError("value must be less than 100")


def _cardinal(value: int) -> str:
    if value < 0:
        return f"moins {_cardinal(-value)}"
    if value < 100:
        return _under_hundred(value)
    if value < 1000:
        hundreds, remainder = divmod(value, 100)
        prefix = "cent" if hundreds == 1 else f"{_ONES[hundreds]} cent"
        if remainder == 0 and hundreds > 1:
            prefix += "s"
        return prefix if remainder == 0 else f"{prefix} {_cardinal(remainder)}"
    if value < 1_000_000:
        thousands, remainder = divmod(value, 1000)
        prefix = "mille" if thousands == 1 else f"{_cardinal(thousands)} mille"
        return prefix if remainder == 0 else f"{prefix} {_cardinal(remainder)}"
    if value < 1_000_000_000:
        millions, remainder = divmod(value, 1_000_000)
        prefix = f"{_cardinal(millions)} million" + ("s" if millions > 1 else "")
        return prefix if remainder == 0 else f"{prefix} {_cardinal(remainder)}"
    if value < 1_000_000_000_000:
        milliards, remainder = divmod(value, 1_000_000_000)
        prefix = f"{_cardinal(milliards)} milliard" + ("s" if milliards > 1 else "")
        return prefix if remainder == 0 else f"{prefix} {_cardinal(remainder)}"
    return str(value)


def _ordinal_under_hundred(value: int) -> str | None:
    """Render sourced French ordinal words for values from 1 through 99."""
    if value == 1:
        return "premier"
    if value == 2:
        return "deuxième"
    if value in _FRENCH_LARGE_ORDINALS:
        return _FRENCH_LARGE_ORDINALS[value]
    if value in _FRENCH_SMALL_ORDINALS:
        return _FRENCH_SMALL_ORDINALS[value]
    if value in _FRENCH_TENS_ORDINALS:
        return _FRENCH_TENS_ORDINALS[value]
    if not 1 < value < 100:
        return None

    cardinal = _under_hundred(value)
    separator = max(cardinal.rfind(" "), cardinal.rfind("-"))
    final_word = cardinal[separator + 1 :]
    ordinal_final = _FRENCH_ORDINAL_FINALS.get(final_word)
    if ordinal_final is None:
        return None
    return cardinal[: separator + 1] + ordinal_final


from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)
from .normalization_diagnostics import record_event


class FrenchDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Convert supported numerals to French words.

        ``digit_sequence_mode="digits"`` reads isolated digit runs one digit at a
        time using this normalizer's existing zero-through-nine vocabulary.
        ``range_mode="to"`` uses the sourced French ``de ... à ...`` construction
        for supported signed and decimal ranges without units. Grouped integer
        endpoints accept French narrow or ordinary no-break spacing.

        Range construction reference:
        https://vitrinelinguistique.oqlf.gouv.qc.ca/22305/la-syntaxe/les-prepositions/preposition-devant-un-nom/expression-dapproximations-ou-de-limites

        Explicit ``date_order`` values parse numeric Gregorian dates, with French
        day-month-year output and ``premier`` for the first day of a month.
        Date convention references:
        https://vitrinelinguistique.oqlf.gouv.qc.ca/21640/la-typographie/nombres/ecriture-des-dates
        https://www.clo-ocol.gc.ca/sites/default/files/active-offer-tool.pdf

        ``fraction_mode="common"`` reads a bounded set of simple fractions with
        French denominator nouns and agreement. Mixed fractions remain preserved.
        Fraction terminology and agreement follow:
        https://vitrinelinguistique.oqlf.gouv.qc.ca/25138/la-typographie/nombres/ecriture-des-fractions

    Clock times support traditional French 12-hour readings and the 24-hour
    numeric-hour readings. Numeric AM/PM markers, seconds, time zones, and
    day-part-qualified forms are preserved rather than translated mechanically.
    The Office québécois de la langue française recommends 24-hour time in general
    writing and gives the 24-hour span as 0–23; the Government of Canada's
    Language Portal advises against ``a.m.``/``p.m.`` in French:
    https://vitrinelinguistique.oqlf.gouv.qc.ca/21516/la-typographie/nombres/ecriture-des-heures
    https://nos-langues.canada.ca/fr/cles-de-la-redaction/heure-ecriture-de-lheure
    """

    max_value = _MAX_CARDINAL_VALUE
    _implemented_structured_modes = frozenset(
        {
            "range_mode",
            "date",
            "fraction_mode",
            "measurement_mode",
            "time_mode",
            "lowercase_generated_units",
        }
    )
    _MONTH_NAMES = (
        "janvier",
        "février",
        "mars",
        "avril",
        "mai",
        "juin",
        "juillet",
        "août",
        "septembre",
        "octobre",
        "novembre",
        "décembre",
    )
    _DATE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<first>\p{Nd}{1,4})(?P<separator>[-/])"
        r"(?P<second>\p{Nd}{1,2})(?P=separator)(?P<third>\p{Nd}{1,4})"
        r"(?P<suffix>(?:[-/][\p{L}\p{M}\p{N}_-]+|T\p{Nd}{1,2}:\p{Nd}{2}(?::\p{Nd}{2})?(?:Z|[+\-]\p{Nd}{2}:?\p{Nd}{2})?|[ \t]+\p{Nd}{1,2}:\p{Nd}{2}(?::\p{Nd}{2})?(?:[ \t]*(?:Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}))?))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _TIME_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<hour>\p{Nd}+)(?P<separator>[:.])(?P<minute>\p{Nd}+)"
        r"(?P<seconds>:\p{Nd}+(?::\p{Nd}+)*)?"
        r"(?P<suffix>(?:[ \t]+(?:Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}|"
        r"[A-Za-z]{2,5}|[A-Za-z_]+/[A-Za-z_]+|"
        r"a\.?m\.?|p\.?m\.?|du matin|du soir|de l['’]après-midi)|"
        r"Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}|[-/]?[\p{L}\p{M}\p{N}_]+))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _TIME_RANGE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"\p{Nd}+[:.]\p{Nd}+[ \t]*[-‐‑‒–—―][ \t]*\p{Nd}+[:.]\p{Nd}+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _RANGE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<left>[+\-−]?\p{Nd}+(?:[ \u00a0\u202f]\p{Nd}{3})*(?:,\p{Nd}+)?)"
        r"[ \t]*"
        r"(?P<separator>[-‐‑‒–—―])[ \t]*"
        r"(?P<right>[+\-−]?\p{Nd}+(?:[ \u00a0\u202f]\p{Nd}{3})*(?:,\p{Nd}+)?)"
        r"(?P<unit>[ \t]*(?:°[cCfF]|mg|kg|km|m))?"
        r"(?P<suffix>[\p{L}\p{M}\p{N}_-]+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd}|[ \u00a0\u202f]\p{Nd}{3})"
    )
    _MIXED_FRACTION_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+[ \u00a0\u202f]+\p{Nd}+/\p{Nd}+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _FRACTION_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<numerator>\p{Nd}+)/(?P<denominator>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[/,:.]\p{Nd})"
    )
    _MEASUREMENT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}\p{Sc}])"
        r"(?P<amount>[+\-−]?(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:[.,]\p{Nd}+)?)\s*"
        r"(?P<unit>°[cCfF]|mg|kg|km|m)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _MEASUREMENT_UNITS = {
        "mg": ("milligramme", "milligrammes"),
        "kg": ("kilogramme", "kilogrammes"),
        "m": ("mètre", "mètres"),
        "km": ("kilomètre", "kilomètres"),
        "°C": ("degré Celsius", "degrés Celsius"),
        "°F": ("degré Fahrenheit", "degrés Fahrenheit"),
    }

    _CAD_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>CAD|\$\s*(?:CA|CAN))\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)\s*(?P<suffix>CAD|\$\s*(?:CA|CAN)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _CAD_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)(?:"
        r"(?:CAD|\$\s*(?:CA|CAN|US|USA))\s*[+\-−]?\s*\d+"
        r"(?:(?:[.,:/−-]|[ \u00a0\u202f])\d+)*|"
        r"\d+(?:(?:[.,:/−-]|[ \u00a0\u202f])\d+)*\s*"
        r"(?:CAD|\$\s*(?:CA|CAN|US|USA)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _CHF_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:CHF))\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)\s*(?P<suffix>(?i:CHF)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _CHF_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]*CHF\s*[+\-−]*\s*\p{Nd}+(?:(?:[.,:/−-]|[ \u00a0\u202f])\p{Nd}+)*|"
        r"[+\-−]*\p{Nd}+(?:(?:[.,:/−-]|[ \u00a0\u202f])\p{Nd}+)*\s*CHF)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _FRANC_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:{_FRENCH_CODED_CURRENCY_CODES}))\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:,\p{Nd}{1,3})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|"
        rf"\p{{Nd}}+)(?:,\p{{Nd}}{{1,3}})?)\s*(?P<suffix>(?i:{_FRENCH_CODED_CURRENCY_CODES})))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _FRANC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        rf"[+\-−]?(?i:{_FRENCH_CODED_CURRENCY_CODES})\s*[+\-−]?\s*"
        r"\p{Nd}+(?:(?:[.,:/+\-−]|[ \u00a0\u202f])\p{Nd}+)*|"
        rf"[+\-−]?\p{{Nd}}+(?:(?:[.,:/+\-−]|[ \u00a0\u202f])\p{{Nd}}+)*\s*(?i:{_FRENCH_CODED_CURRENCY_CODES}))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _REGIONAL_CURRENCY_NAMES = {
        "XOF": ("franc CFA BCEAO", "francs CFA BCEAO"),
        "XAF": ("franc CFA BEAC", "francs CFA BEAC"),
        "XPF": ("franc CFP", "francs CFP"),
        "DZD": ("dinar algérien", "dinars algériens"),
        "MAD": ("dirham marocain", "dirhams marocains"),
        "TND": ("dinar tunisien", "dinars tunisiens"),
        "HTG": ("gourde haïtienne", "gourdes haïtiennes"),
        "DJF": ("franc djiboutien", "francs djiboutiens"),
        "KMF": ("franc comorien", "francs comoriens"),
        "MGA": ("ariary malgache", "ariarys malgaches"),
        "GNF": ("franc guinéen", "francs guinéens"),
        "BIF": ("franc burundais", "francs burundais"),
        "CDF": ("franc congolais", "francs congolais"),
        "RWF": ("franc rwandais", "francs rwandais"),
        "MUR": ("roupie mauricienne", "roupies mauriciennes"),
        "SCR": ("roupie des Seychelles", "roupies des Seychelles"),
        "MRU": ("ouguiya mauritanien", "ouguiyas mauritaniens"),
        "LBP": ("livre libanaise", "livres libanaises"),
        "VUV": ("vatu", "vatus"),
        "USD": ("dollar des États-Unis", "dollars des États-Unis"),
        "GBP": ("livre sterling", "livres sterling"),
    }

    def __call__(self, text: str) -> str:
        """Verbalize supported cardinal, decimal, negative, and percent forms.

        Args:
            text: Input text containing Arabic numerals.

        Returns:
            Text with numerals written as French words.
        """

        text = self._replace_ordinal_expressions(text)
        text = self._replace_dates(text)
        text = self._replace_times(text)
        text = self._replace_ranges(text)
        text = self._replace_measurements(text)
        text = self._replace_fractions(text)
        text, protected = self.protect_unsupported_numbers(
            text,
            range_mode=self.range_mode,
            date_order=self.date_order,
            fraction_mode=self.fraction_mode,
            measurement_mode=self.measurement_mode,
            time_mode=self.time_mode,
        )
        text = self._replace_scaled_euro_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = _FRENCH_SCIENTIFIC_PATTERN.sub(self._replace_scientific, text)
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=_MAX_CARDINAL_VALUE,
            decimal_separator=",",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="plus",
        )
        text = self._replace_cad_amounts(text)
        text = self._replace_chf_amounts(text)
        text = self._replace_franc_amounts(text)
        text = self._replace_decimal_percent_expressions(
            text,
            _cardinal,
            max_value=_MAX_CARDINAL_VALUE,
            decimal_separator=",",
            decimal_word="virgule",
            negative_word="moins",
            percent_words=" pour cent",
            fractional_reading="cardinal",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )
        return self.restore_protected_numbers(text, protected)

    @staticmethod
    def _fraction_values(match: regex.Match[str]) -> tuple[int, int] | None:
        """Return supported positive numerator and denominator values."""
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
            numerator < 1
            or numerator > _MAX_CARDINAL_VALUE
            or denominator not in {1, 2, 3, 4, 5, 8, 10, 16}
        ):
            return None
        return numerator, denominator

    @classmethod
    def _measurement_components(
        cls, token: str, measurement_mode: str
    ) -> tuple[str, str] | None:
        """Validate one French measurement literal under the configured mode."""
        match = cls._MEASUREMENT_CANDIDATE_PATTERN.fullmatch(token)
        if match is None or measurement_mode != "verbalize":
            return None
        unit = match.group("unit")
        if unit not in cls._MEASUREMENT_UNITS:
            return None
        amount = match.group("amount")
        if "." in amount:
            return None
        normalized = "".join(
            (
                str(unicodedata.decimal(char))
                if unicodedata.category(char) == "Nd"
                else char
            )
            for char in amount
        )
        normalized = re.sub(r"[ \u00a0\u202f]", "", normalized)
        integer = normalized.lstrip("+−-").partition(",")[0]
        if len(integer) > 1 and integer.startswith("0"):
            return None
        if int(integer) > _MAX_CARDINAL_VALUE:
            return None
        return amount, unit

    def _replace_measurements(self, text: str) -> str:
        """Read supported SI/temperature quantities or preserve them atomically."""
        range_spans = [
            match.span() for match in self._RANGE_CANDIDATE_PATTERN.finditer(text)
        ]

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if any(
                start <= match.start() and match.end() <= end
                for start, end in range_spans
            ):
                return token
            components = self._measurement_components(token, self.measurement_mode)
            if components is None:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "french_digits_to_words",
                    (
                        "measurement_mode_required"
                        if self.measurement_mode == "preserve"
                        else "unsupported_measurement"
                    ),
                    token,
                    None,
                    None,
                    "Preserved a disabled, malformed, or unsupported French measurement.",
                )
                return token
            amount, unit = components
            number_words = self._render_range_endpoint(amount)
            try:
                numeric_value = Decimal(
                    re.sub(r"[ \u00a0\u202f]", "", amount)
                    .replace("−", "-")
                    .replace(",", ".")
                )
            except InvalidOperation:
                return token
            singular, plural = self._MEASUREMENT_UNITS[unit]
            unit_words = singular if abs(numeric_value) == 1 else plural
            if self.lowercase_generated_units:
                unit_words = unit_words.lower()
            replacement = f"{number_words} {unit_words}"
            record_event(
                "numeric_expression_normalized",
                "french_digits_to_words",
                "measurement_quantity",
                token,
                replacement,
                None,
                "Converted a supported French measurement and its unit.",
            )
            return replacement

        return self._MEASUREMENT_CANDIDATE_PATTERN.sub(replace, text)

    def _replace_fractions(self, text: str) -> str:
        """Read validated simple fractions without evaluating or simplifying."""
        mixed_spans = [
            match.span()
            for match in self._MIXED_FRACTION_CANDIDATE_PATTERN.finditer(text)
        ]
        for start, end in mixed_spans:
            token = text[start:end]
            record_event(
                "unsupported_numeric_expression_preserved",
                "french_digits_to_words",
                "mixed_fraction_unsupported",
                token,
                None,
                None,
                "Preserved the complete mixed fraction; only simple fractions are supported.",
            )

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if any(
                start <= match.start() and match.end() <= end
                for start, end in mixed_spans
            ):
                return token
            if self.fraction_mode != "common":
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "french_digits_to_words",
                    "fraction_mode_required",
                    token,
                    None,
                    None,
                    "Preserved the fraction because fraction reading is disabled.",
                )
                return token
            values = self._fraction_values(match)
            if values is None:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "french_digits_to_words",
                    "unsupported_fraction",
                    token,
                    None,
                    None,
                    "Preserved a fraction with a zero denominator or unsupported values.",
                )
                return token
            numerator, denominator = values
            if denominator == 1:
                denominator_word = "unité" if numerator == 1 else "unités"
                numerator_words = "une" if numerator == 1 else _cardinal(numerator)
            else:
                denominator_word = {
                    2: "demi",
                    3: "tiers",
                    4: "quart",
                    5: "cinquième",
                    8: "huitième",
                    10: "dixième",
                    16: "seizième",
                }[denominator]
                if numerator != 1 and denominator != 3:
                    denominator_word += "s"
                numerator_words = "un" if numerator == 1 else _cardinal(numerator)
            sign = match.group("sign")
            if sign in {"-", "−"}:
                numerator_words = f"moins {numerator_words}"
            elif sign == "+":
                numerator_words = f"plus {numerator_words}"
            replacement = f"{numerator_words} {denominator_word}"
            record_event(
                "numeric_expression_normalized",
                "french_digits_to_words",
                "simple_fraction",
                token,
                replacement,
                None,
                "Read a sourced French simple fraction without simplifying it.",
            )
            return replacement

        return self._FRACTION_CANDIDATE_PATTERN.sub(replace, text)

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
            if len(first) != 4:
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
        """Read valid dates using configured input order and French grammar."""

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
                    "french_digits_to_words",
                    rule,
                    token,
                    None,
                    None,
                    reason,
                )
                return token
            year, month, day = components
            day_words = "premier" if day == 1 else _cardinal(day)
            replacement = (
                f"le {day_words} {self._MONTH_NAMES[month - 1]} {_cardinal(year)}"
            )
            record_event(
                "numeric_expression_normalized",
                "french_digits_to_words",
                "gregorian_date",
                token,
                replacement,
                None,
                f"Parsed a valid Gregorian date using configured {self.date_order} order.",
            )
            return replacement

        return self._DATE_CANDIDATE_PATTERN.sub(replace, text)

    @staticmethod
    def _is_supported_time(token: str, time_mode: str) -> bool:
        match = FrenchDigitsToWordsNumberNormalizer._TIME_CANDIDATE_PATTERN.fullmatch(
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
        """Read supported French 12-hour and 24-hour clock times."""
        date_spans = [
            match.span() for match in self._DATE_CANDIDATE_PATTERN.finditer(text)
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
                    "french_digits_to_words",
                    "time_range_unsupported",
                    match.group(),
                    None,
                    None,
                    "Clock-time ranges are not in the supported time-reading subset.",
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
                    "french_digits_to_words",
                    "time_mode_required",
                    token,
                    None,
                    None,
                    "Preserved the clock time because time reading is disabled.",
                )
                return token
            if match.group("seconds") or match.group("suffix"):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "french_digits_to_words",
                    "time_seconds_zone_or_period_unsupported",
                    token,
                    None,
                    None,
                    "Seconds, time zones, and AM/PM or day-part suffixes are unsupported.",
                )
                return token
            hour_text, minute_text = match.group("hour"), match.group("minute")
            if len(hour_text) > 2 or len(minute_text) != 2:
                record_event(
                    "invalid_numeric_expression_preserved",
                    "french_digits_to_words",
                    "invalid_clock_time_width",
                    token,
                    None,
                    None,
                    "Clock times require a one- or two-digit hour and two-digit minute.",
                )
                return token
            hour = int("".join(str(unicodedata.decimal(char)) for char in hour_text))
            minute = int(
                "".join(str(unicodedata.decimal(char)) for char in minute_text)
            )
            if hour > 23 or minute > 59:
                record_event(
                    "invalid_numeric_expression_preserved",
                    "french_digits_to_words",
                    "invalid_clock_time",
                    token,
                    None,
                    None,
                    "French clock times require hours 00–23 and minutes 00–59.",
                )
                return token

            if self.time_mode == "24_hour":
                if hour == 0:
                    replacement = (
                        "minuit" if minute == 0 else f"minuit {_cardinal(minute)}"
                    )
                elif hour == 12 and minute == 0:
                    replacement = "midi"
                else:
                    hour_word = _cardinal(hour)
                    hour_unit = "heure" if hour == 1 else "heures"
                    replacement = f"{hour_word} {hour_unit}"
                    if minute:
                        replacement += f" {_cardinal(minute)}"
            else:
                if hour == 0 and minute == 0:
                    replacement = "minuit"
                elif hour == 12 and minute == 0:
                    replacement = "midi"
                elif hour == 0 and minute in {15, 30, 45}:
                    replacement = {
                        15: "minuit et quart",
                        30: "minuit et demi",
                        45: "une heure moins le quart",
                    }[minute]
                elif hour == 12 and minute in {15, 30, 45}:
                    replacement = {
                        15: "midi et quart",
                        30: "midi et demi",
                        45: "une heure moins le quart",
                    }[minute]
                else:
                    spoken_hour = hour % 12 or 12
                    next_hour = spoken_hour % 12 + 1
                    hour_word = "une" if spoken_hour == 1 else _cardinal(spoken_hour)
                    current = "midi" if spoken_hour == 12 else f"{hour_word} heure"
                    if spoken_hour != 12:
                        current += "s" if spoken_hour != 1 else ""
                    following = (
                        "midi"
                        if next_hour == 12
                        else (
                            "une heure"
                            if next_hour == 1
                            else f"{_cardinal(next_hour)} heures"
                        )
                    )
                    if hour == 23 and minute > 30:
                        following = "minuit"
                    if minute == 0:
                        replacement = current
                    elif minute == 15:
                        replacement = f"{current} et quart"
                    elif minute == 30:
                        replacement = (
                            f"{current} et demie"
                            if spoken_hour != 12
                            else "midi et demi"
                        )
                    elif minute == 45:
                        replacement = f"{following} moins le quart"
                    elif minute < 30:
                        minute_word = "une minute" if minute == 1 else _cardinal(minute)
                        replacement = f"{current} {minute_word}"
                    else:
                        minutes_to = 60 - minute
                        minute_word = (
                            "une minute" if minutes_to == 1 else _cardinal(minutes_to)
                        )
                        replacement = f"{following} moins {minute_word}"
            record_event(
                "numeric_expression_normalized",
                "french_digits_to_words",
                "clock_time",
                token,
                replacement,
                None,
                f"Read a supported French clock time using {self.time_mode} mode.",
            )
            return replacement

        return self._TIME_CANDIDATE_PATTERN.sub(replace, text)

    @staticmethod
    def _is_supported_range(token: str, range_mode: str) -> bool:
        """Check complete French range syntax and endpoint limits."""
        match = FrenchDigitsToWordsNumberNormalizer._RANGE_CANDIDATE_PATTERN.fullmatch(
            token
        )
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
            integer, _, fraction = normalized.lstrip("+−-").partition(",")
            integer = re.sub(r"[ \u00a0\u202f]", "", integer)
            if len(fraction) > 18 or int(integer) > _MAX_CARDINAL_VALUE:
                return False
        return True

    @staticmethod
    def _is_supported_fraction(token: str, fraction_mode: str) -> bool:
        match = (
            FrenchDigitsToWordsNumberNormalizer._FRACTION_CANDIDATE_PATTERN.fullmatch(
                token
            )
        )
        return (
            fraction_mode == "common"
            and match is not None
            and FrenchDigitsToWordsNumberNormalizer._fraction_values(match) is not None
        )

    @staticmethod
    def _is_supported_measurement(token: str, measurement_mode: str) -> bool:
        return (
            FrenchDigitsToWordsNumberNormalizer._measurement_components(
                token, measurement_mode
            )
            is not None
        )

    def _replace_ranges(self, text: str) -> str:
        """Read supported ranges with French ``de ... à ...`` composition."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_range(token, self.range_mode):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "french_digits_to_words",
                    "range_preserved",
                    token,
                    None,
                    None,
                    "The range is disabled, out of range, or has an unsupported unit.",
                )
                return token

            left = self._render_range_endpoint(match.group("left"))
            right = self._render_range_endpoint(match.group("right"))
            replacement = f"de {left} à {right}"
            record_event(
                "numeric_expression_normalized",
                "french_digits_to_words",
                "numeric_range",
                token,
                replacement,
                None,
                "Read a supported French numeric range.",
            )
            return replacement

        return self._RANGE_CANDIDATE_PATTERN.sub(replace, text)

    @staticmethod
    def _render_range_endpoint(endpoint: str) -> str:
        """Use the existing French number pipeline for one validated endpoint."""
        normalizer = FrenchDigitsToWordsNumberNormalizer(range_mode="preserve")
        return normalizer(endpoint)

    @staticmethod
    def _replace_ordinal_expressions(text: str) -> str:
        """Expand validated French ordinal abbreviations before number parsing."""

        def replace(match: regex.Match[str]) -> str:
            number_text = match.group("number")
            number_digits = "".join(
                str(unicodedata.decimal(char)) for char in number_text
            )
            if len(number_digits) > 1 and number_digits.startswith("0"):
                return match.group()
            number = int(number_digits)
            suffix = match.group("suffix").lower()
            plural = suffix.endswith("s")

            if number == 1 and suffix in {"er", "re", "ers", "res"}:
                word = "première" if suffix.startswith("re") else "premier"
            elif number == 2 and suffix in {"d", "de", "ds", "des"}:
                word = "seconde" if suffix.startswith("de") else "second"
            elif number > 1 and suffix in {"e", "es"}:
                word = _ordinal_under_hundred(number)
            else:
                return match.group()

            if word is None:
                return match.group()
            return word + "s" if plural else word

        return _FRENCH_ORDINAL_PATTERN.sub(replace, text)

    @staticmethod
    def _replace_scaled_euro_amounts(text: str) -> str:
        """Expand explicitly identified French million/milliard euro amounts."""

        def replace(match: regex.Match[str]) -> str:
            components = FrenchDigitsToWordsNumberNormalizer._scaled_euro_components(
                match.group()
            )
            if components is None:
                return match.group()
            parsed_match, value, fraction = components
            amount = parsed_match.group("amount")
            scale = parsed_match.group("scale").lower()
            coefficient = BaseNumberNormalizer._replace_decimal_percent_expressions(
                amount,
                _cardinal,
                max_value=_MAX_CARDINAL_VALUE,
                decimal_separator=",",
                decimal_word="virgule",
                negative_word="",
                percent_words="",
                fractional_reading="cardinal",
                grouping_separators=(" ", "\u00a0", "\u202f"),
            )
            if re.search(r"\d", coefficient):
                return match.group()
            if fraction is not None and not fraction:
                return match.group()
            currency = "d'euros"
            words = f"{coefficient} {scale} {currency}"
            return _with_french_sign(words, match.group("sign"))

        return _FRENCH_SCALED_EURO_PATTERN.sub(replace, text)

    @staticmethod
    def _scaled_euro_components(
        token: str,
    ) -> tuple[regex.Match[str], int, str | None] | None:
        """Validate a complete scaled-EUR literal and return exact parts."""
        match = _FRENCH_SCALED_EURO_PATTERN.fullmatch(token)
        if match is None:
            return None
        parsed = BaseNumberNormalizer._parse_euro_amount(
            match.group("amount"),
            max_value=_MAX_CARDINAL_VALUE,
            decimal_separator=",",
            grouping_separators=(" ", "\u00a0", "\u202f"),
        )
        if parsed is None:
            return None
        value, fraction = parsed
        plural = value >= 2
        if match.group("scale").lower().endswith("s") != plural:
            return None
        return match, value, fraction

    @staticmethod
    def _is_supported_currency_amount(token: str) -> bool:
        """Check supported scientific, currency, decimal, and percent literals."""
        return (
            BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=",", max_value=_MAX_CARDINAL_VALUE
            )
            is not None
            or BaseNumberNormalizer._is_supported_euro_amount(
                token,
                max_value=_MAX_CARDINAL_VALUE,
                decimal_separator=",",
                grouping_separators=(" ", "\u00a0", "\u202f"),
                allow_positive_sign=True,
            )
            or FrenchDigitsToWordsNumberNormalizer._is_supported_cad_amount(token)
            or FrenchDigitsToWordsNumberNormalizer._is_supported_chf_amount(token)
            or FrenchDigitsToWordsNumberNormalizer._is_supported_franc_amount(token)
            or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=_MAX_CARDINAL_VALUE,
                decimal_separators=(",",),
                grouping_separators=(" ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=False,
            )
        )

    @staticmethod
    def _replace_scientific(match: regex.Match[str]) -> str:
        """Render a validated French scientific-notation literal."""
        token = match.group()
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=_MAX_CARDINAL_VALUE
        )
        if parts is None:
            return token
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("," + fraction if fraction else "")
        mantissa_words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            _cardinal,
            max_value=_MAX_CARDINAL_VALUE,
            decimal_separator=",",
            decimal_word="virgule",
            negative_word="",
            percent_words="",
            fractional_reading="cardinal",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )
        exponent_words = _cardinal(int(exponent))
        if sign in {"-", "−"}:
            mantissa_words = "moins " + mantissa_words
        elif sign == "+":
            mantissa_words = "plus " + mantissa_words
        if exponent_sign in {"-", "−"}:
            exponent_words = "moins " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "plus " + exponent_words
        return f"{mantissa_words} fois dix puissance {exponent_words}"

    @staticmethod
    def _is_supported_scientific_percentage(token: str) -> bool:
        match = _FRENCH_SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        return (
            match is not None
            and BaseNumberNormalizer._parse_scientific_components(
                match.group("number"),
                decimal_separator=",",
                max_value=_MAX_CARDINAL_VALUE,
            )
            is not None
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render scientific percentages without evaluating their exponent."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_percentage(token):
                return token
            number = match.group("number")
            scientific = regex.fullmatch(rf"[+\-−]?{_FRENCH_SCIENTIFIC_NUMBER}", number)
            if scientific is None:
                return token
            return f"{self._replace_scientific(scientific)} pour cent"

        return _FRENCH_SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_cad_amount(cls, token: str) -> bool:
        """Check one explicitly marked Canadian-dollar amount."""
        match = cls._CAD_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return (
            BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=_MAX_CARDINAL_VALUE,
                decimal_separator=",",
                grouping_separators=(" ", "\u00a0", "\u202f"),
            )
            is not None
        )

    def _replace_cad_amounts(self, text: str) -> str:
        """Expand explicit CAD codes and qualified Canadian-dollar symbols."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_cad_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=_MAX_CARDINAL_VALUE,
                decimal_separator=",",
                grouping_separators=(" ", "\u00a0", "\u202f"),
            )
            sign = match.group("sign_before") or match.group("sign_after") or ""
            words = self._render_cad_amount(value, fraction, sign in {"-", "−"})
            return _with_french_sign(words, sign if sign == "+" else "")

        return self._CAD_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_chf_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse Swiss or French decimal notation for an explicit CHF amount."""
        for decimal_separator in (",", "."):
            parsed = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=_MAX_CARDINAL_VALUE,
                decimal_separator=decimal_separator,
                grouping_separators=(" ", "\u00a0", "\u202f"),
            )
            if parsed is not None:
                return parsed
        return None

    @classmethod
    def _is_supported_chf_amount(cls, token: str) -> bool:
        """Check one explicitly marked Swiss-franc amount."""
        match = cls._CHF_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_chf_amount(amount) is not None

    def _replace_chf_amounts(self, text: str) -> str:
        """Expand explicitly identified Swiss-franc amounts."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_chf_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = self._parse_chf_amount(amount)
            if value == 1:
                words = "un franc suisse"
            elif value:
                major = _cardinal(value)
                if value >= 1_000_000 and value % 1_000_000 == 0:
                    words = f"{major} de francs suisses"
                else:
                    words = f"{major} francs suisses"
            else:
                words = "zéro franc suisse"

            if fraction is not None:
                cents = int(fraction.ljust(2, "0"))
                if cents:
                    minor = (
                        "un centime" if cents == 1 else f"{_cardinal(cents)} centimes"
                    )
                    words = (
                        f"{words} et {minor}" if value else f"{minor} de franc suisse"
                    )
            sign = match.group("sign_before") or match.group("sign_after") or ""
            return _with_french_sign(words, sign)

        return self._CHF_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_franc_amount(cls, token: str) -> bool:
        """Check explicitly identified regional franc amounts.

        DZD, MAD, MUR, and HTG support comma decimals through two places;
        TND supports three places. Other regional currencies remain whole-unit
        only.
        """
        match = cls._FRANC_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        code = (match.group("prefix") or match.group("suffix")).upper()
        parsed = BaseNumberNormalizer._parse_euro_amount(
            amount,
            max_value=_MAX_CARDINAL_VALUE,
            decimal_separator=",",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            max_fraction_digits=3 if code == "TND" else 2,
        )
        return parsed is not None and (
            parsed[1] is None
            or code in {"DZD", "MAD", "MUR", "HTG", "TND", "SCR", "USD", "GBP"}
        )

    def _replace_franc_amounts(self, text: str) -> str:
        """Expand explicit ISO-coded currencies with French CLDR names."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_franc_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            code = (match.group("prefix") or match.group("suffix")).upper()
            value, fraction = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=_MAX_CARDINAL_VALUE,
                decimal_separator=",",
                grouping_separators=(" ", "\u00a0", "\u202f"),
                max_fraction_digits=3 if code == "TND" else 2,
            )
            if code == "MAD":
                return self._render_mad_amount(value, fraction, match)
            if code == "MUR":
                return self._render_mur_amount(value, fraction, match)
            if code == "HTG":
                return self._render_htg_amount(value, fraction, match)
            if code == "DZD":
                return self._render_dzd_amount(value, fraction, match)
            if code == "TND":
                return self._render_tnd_amount(value, fraction, match)
            if code == "SCR":
                return self._render_scr_amount(value, fraction, match)
            if code == "USD":
                return self._render_usd_amount(value, fraction, match)
            if code == "GBP":
                return self._render_gbp_amount(value, fraction, match)
            singular, plural = self._REGIONAL_CURRENCY_NAMES[code]
            if value == 0:
                words = "zéro " + singular
            elif value == 1:
                words = "un " + singular
            else:
                major = _cardinal(value)
                if value >= 1_000_000 and value % 1_000_000 == 0:
                    words = f"{major} de {plural}"
                else:
                    words = f"{major} {plural}"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            return _with_french_sign(words, sign)

        return self._FRANC_AMOUNT_PATTERN.sub(replace, text)

    @staticmethod
    def _render_scr_amount(
        value: int, fraction: str | None, match: regex.Match[str]
    ) -> str:
        """Render Seychelles rupees and their validated cent subdivision."""
        if value == 0:
            words = "zéro roupie des Seychelles"
        elif value == 1:
            words = "une roupie des Seychelles"
        else:
            major = _cardinal(value)
            if value >= 1_000_000 and value % 1_000_000 == 0:
                words = f"{major} de roupies des Seychelles"
            else:
                words = f"{major} roupies des Seychelles"

        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                minor = "un cent" if cents == 1 else f"{_cardinal(cents)} cents"
                words = (
                    f"{words} et {minor}"
                    if value
                    else f"{minor} de roupie des Seychelles"
                )
        sign = match.group("sign_before") or match.group("sign_after") or ""
        return _with_french_sign(words, sign)

    @staticmethod
    def _render_usd_amount(
        value: int, fraction: str | None, match: regex.Match[str]
    ) -> str:
        """Render USD using the French CLDR name and its cent subdivision."""
        if value == 0:
            words = "zéro dollar des États-Unis"
        elif value == 1:
            words = "un dollar des États-Unis"
        else:
            major = _cardinal(value)
            words = (
                f"{major} de dollars des États-Unis"
                if value >= 1_000_000 and value % 1_000_000 == 0
                else f"{major} dollars des États-Unis"
            )
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                minor = "un cent" if cents == 1 else f"{_cardinal(cents)} cents"
                words = (
                    f"{words} et {minor}"
                    if value
                    else f"{minor} de dollar des États-Unis"
                )
        sign = match.group("sign_before") or match.group("sign_after") or ""
        return _with_french_sign(words, sign)

    @staticmethod
    def _render_gbp_amount(
        value: int, fraction: str | None, match: regex.Match[str]
    ) -> str:
        """Render GBP using livre sterling, penny, and the sourced pence form."""
        if value == 0:
            words = "zéro livre sterling"
        elif value == 1:
            words = "une livre sterling"
        else:
            major = _cardinal(value)
            words = (
                f"{major} de livres sterling"
                if value >= 1_000_000 and value % 1_000_000 == 0
                else f"{major} livres sterling"
            )
        if fraction is not None:
            pence = int(fraction.ljust(2, "0"))
            if pence:
                minor = "un penny" if pence == 1 else f"{_cardinal(pence)} pence"
                words = f"{words} {minor}" if value else f"{minor} de livre sterling"
        sign = match.group("sign_before") or match.group("sign_after") or ""
        return _with_french_sign(words, sign)

    @staticmethod
    def _render_tnd_amount(
        value: int, fraction: str | None, match: regex.Match[str]
    ) -> str:
        """Render Tunisian dinars and their validated millime subdivision."""
        if value == 0:
            words = "zéro dinar tunisien"
        elif value == 1:
            words = "un dinar tunisien"
        else:
            major = _cardinal(value)
            if value >= 1_000_000 and value % 1_000_000 == 0:
                words = f"{major} de dinars tunisiens"
            else:
                words = f"{major} dinars tunisiens"

        if fraction is not None:
            millimes = int(fraction.ljust(3, "0"))
            if millimes:
                minor = (
                    "un millime" if millimes == 1 else f"{_cardinal(millimes)} millimes"
                )
                words = f"{words} et {minor}" if value else f"{minor} de dinar tunisien"
        sign = match.group("sign_before") or match.group("sign_after") or ""
        return _with_french_sign(words, sign)

    @staticmethod
    def _render_dzd_amount(
        value: int, fraction: str | None, match: regex.Match[str]
    ) -> str:
        """Render Algerian dinars and their validated centime subdivision."""
        if value == 0:
            words = "zéro dinar algérien"
        elif value == 1:
            words = "un dinar algérien"
        else:
            major = _cardinal(value)
            if value >= 1_000_000 and value % 1_000_000 == 0:
                words = f"{major} de dinars algériens"
            else:
                words = f"{major} dinars algériens"

        if fraction is not None:
            centimes = int(fraction.ljust(2, "0"))
            if centimes:
                minor = (
                    "un centime" if centimes == 1 else f"{_cardinal(centimes)} centimes"
                )
                words = f"{words} et {minor}" if value else f"{minor} de dinar algérien"
        sign = match.group("sign_before") or match.group("sign_after") or ""
        return _with_french_sign(words, sign)

    @staticmethod
    def _render_htg_amount(
        value: int, fraction: str | None, match: regex.Match[str]
    ) -> str:
        """Render Haitian gourdes and their validated centime subdivision."""
        if value == 0:
            words = "zéro gourde haïtienne"
        elif value == 1:
            words = "une gourde haïtienne"
        else:
            major = _cardinal(value)
            if value >= 1_000_000 and value % 1_000_000 == 0:
                words = f"{major} de gourdes haïtiennes"
            else:
                words = f"{major} gourdes haïtiennes"

        if fraction is not None:
            centimes = int(fraction.ljust(2, "0"))
            if centimes:
                minor = (
                    "un centime" if centimes == 1 else f"{_cardinal(centimes)} centimes"
                )
                words = (
                    f"{words} et {minor}" if value else f"{minor} de gourde haïtienne"
                )
        sign = match.group("sign_before") or match.group("sign_after") or ""
        return _with_french_sign(words, sign)

    @staticmethod
    def _render_mad_amount(
        value: int, fraction: str | None, match: regex.Match[str]
    ) -> str:
        """Render Moroccan dirhams and validated two-place centimes."""
        if value == 0:
            words = "zéro dirham marocain"
        elif value == 1:
            words = "un dirham marocain"
        else:
            major = _cardinal(value)
            if value >= 1_000_000 and value % 1_000_000 == 0:
                words = f"{major} de dirhams marocains"
            else:
                words = f"{major} dirhams marocains"

        if fraction is not None:
            centimes = int(fraction.ljust(2, "0"))
            if centimes:
                minor = (
                    "un centime" if centimes == 1 else f"{_cardinal(centimes)} centimes"
                )
                words = (
                    f"{words} et {minor}" if value else f"{minor} de dirham marocain"
                )
        sign = match.group("sign_before") or match.group("sign_after") or ""
        return _with_french_sign(words, sign)

    @staticmethod
    def _render_mur_amount(
        value: int, fraction: str | None, match: regex.Match[str]
    ) -> str:
        """Render Mauritian rupees with cents, as named in official French."""
        if value == 0:
            words = "zéro roupie mauricienne"
        elif value == 1:
            words = "une roupie mauricienne"
        else:
            major = _cardinal(value)
            if value >= 1_000_000 and value % 1_000_000 == 0:
                words = f"{major} de roupies mauriciennes"
            else:
                words = f"{major} roupies mauriciennes"

        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                minor = "un cent" if cents == 1 else f"{_cardinal(cents)} cents"
                words = (
                    f"{words} et {minor}" if value else f"{minor} de roupie mauricienne"
                )
        sign = match.group("sign_before") or match.group("sign_after") or ""
        return _with_french_sign(words, sign)

    @staticmethod
    def _render_cad_amount(value: int, fraction: str | None, negative: bool) -> str:
        """Render Canadian dollars and cents in Canadian French."""
        if value == 1:
            words = "un dollar canadien"
        elif value:
            major = _cardinal(value)
            if value >= 1_000_000 and value % 1_000_000 == 0:
                words = f"{major} de dollars canadiens"
            else:
                words = f"{major} dollars canadiens"
        else:
            words = "zéro dollar canadien"

        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                minor = "un cent" if cents == 1 else f"{_cardinal(cents)} cents"
                words = f"{words} et {minor}"
        return f"moins {words}" if negative else words

    @staticmethod
    def _render_euro_amount(value: int, fraction: str | None, negative: bool) -> str:
        """Render an explicitly identified euro amount in French."""
        words = "zéro euro" if value == 0 else ""
        if value:
            major = "un euro" if value == 1 else f"{_cardinal(value)} euros"
            words = major
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                minor = "un centime" if cents == 1 else f"{_cardinal(cents)} centimes"
                words = f"{words} et {minor}"
        return f"moins {words}" if negative else words

    @staticmethod
    def protect_unsupported_numbers(
        text: str,
        *,
        range_mode: str = "preserve",
        date_order: str | None = None,
        fraction_mode: str = "preserve",
        measurement_mode: str = "preserve",
        time_mode: str = "preserve",
    ) -> tuple[str, list[str]]:
        """Protect unsupported forms while allowing supported French literals."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=lambda token: (
                FrenchDigitsToWordsNumberNormalizer._is_supported_range(
                    token, range_mode
                )
                or FrenchDigitsToWordsNumberNormalizer._date_components(
                    token, date_order
                )
                is not None
                or FrenchDigitsToWordsNumberNormalizer._is_supported_fraction(
                    token, fraction_mode
                )
                or FrenchDigitsToWordsNumberNormalizer._is_supported_measurement(
                    token, measurement_mode
                )
                or FrenchDigitsToWordsNumberNormalizer._is_supported_time(
                    token, time_mode
                )
                or FrenchDigitsToWordsNumberNormalizer._is_supported_scientific_percentage(
                    token
                )
                or FrenchDigitsToWordsNumberNormalizer._scaled_euro_components(token)
                is not None
                or BaseNumberNormalizer._parse_scientific_components(
                    token, decimal_separator=",", max_value=_MAX_CARDINAL_VALUE
                )
                is not None
                or BaseNumberNormalizer._is_supported_euro_amount(
                    token,
                    max_value=_MAX_CARDINAL_VALUE,
                    decimal_separator=",",
                    grouping_separators=(" ", "\u00a0", "\u202f"),
                    allow_positive_sign=True,
                )
                or FrenchDigitsToWordsNumberNormalizer._is_supported_cad_amount(token)
                or FrenchDigitsToWordsNumberNormalizer._is_supported_chf_amount(token)
                or FrenchDigitsToWordsNumberNormalizer._is_supported_franc_amount(token)
                or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                    token,
                    max_value=_MAX_CARDINAL_VALUE,
                    decimal_separators=(",",),
                    grouping_separators=(" ", "\u00a0", "\u202f"),
                    ambiguous_three_digit_fraction=False,
                )
            ),
            additional_pattern=regex.compile(
                rf"(?:{FrenchDigitsToWordsNumberNormalizer._CAD_CANDIDATE_PATTERN.pattern}|"
                rf"{FrenchDigitsToWordsNumberNormalizer._CHF_CANDIDATE_PATTERN.pattern}|"
                rf"{FrenchDigitsToWordsNumberNormalizer._FRANC_CANDIDATE_PATTERN.pattern}|"
                rf"{_FRENCH_SCALED_EURO_CANDIDATE_PATTERN.pattern}|"
                rf"{_FRENCH_CURRENCY_ARITHMETIC_PATTERN.pattern}|"
                rf"{_FRENCH_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
                rf"{FrenchDigitsToWordsNumberNormalizer._RANGE_CANDIDATE_PATTERN.pattern}|"
                rf"{FrenchDigitsToWordsNumberNormalizer._DATE_CANDIDATE_PATTERN.pattern}|"
                rf"{FrenchDigitsToWordsNumberNormalizer._TIME_CANDIDATE_PATTERN.pattern}|"
                rf"{FrenchDigitsToWordsNumberNormalizer._TIME_RANGE_CANDIDATE_PATTERN.pattern}|"
                rf"{FrenchDigitsToWordsNumberNormalizer._FRACTION_CANDIDATE_PATTERN.pattern}|"
                rf"{FrenchDigitsToWordsNumberNormalizer._MEASUREMENT_CANDIDATE_PATTERN.pattern}|"
                rf"{FrenchDigitsToWordsNumberNormalizer._MIXED_FRACTION_CANDIDATE_PATTERN.pattern})",
                flags=FrenchDigitsToWordsNumberNormalizer._CAD_CANDIDATE_PATTERN.flags
                | FrenchDigitsToWordsNumberNormalizer._CHF_CANDIDATE_PATTERN.flags
                | FrenchDigitsToWordsNumberNormalizer._FRANC_CANDIDATE_PATTERN.flags
                | _FRENCH_SCALED_EURO_CANDIDATE_PATTERN.flags
                | _FRENCH_CURRENCY_ARITHMETIC_PATTERN.flags
                | _FRENCH_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags
                | FrenchDigitsToWordsNumberNormalizer._RANGE_CANDIDATE_PATTERN.flags
                | FrenchDigitsToWordsNumberNormalizer._DATE_CANDIDATE_PATTERN.flags
                | FrenchDigitsToWordsNumberNormalizer._TIME_CANDIDATE_PATTERN.flags
                | FrenchDigitsToWordsNumberNormalizer._TIME_RANGE_CANDIDATE_PATTERN.flags
                | FrenchDigitsToWordsNumberNormalizer._FRACTION_CANDIDATE_PATTERN.flags
                | FrenchDigitsToWordsNumberNormalizer._MEASUREMENT_CANDIDATE_PATTERN.flags
                | FrenchDigitsToWordsNumberNormalizer._MIXED_FRACTION_CANDIDATE_PATTERN.flags,
            ),
        )


class FrenchWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert French cardinal word expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words class for API metadata.
    """

    digits_to_words_normalizer_class = FrenchDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["zero", "zéro"])
    max_value = 999_999_999
    word_joiners = ("-", "‐", "‑")
    _unsupported_number_prefix_words = frozenset(
        {"moins", "négatif", "négative", "négatifs", "négatives"}
    )
    _unsupported_number_context_words = frozenset(
        {
            # Spoken arithmetic operators: retain the whole expression rather
            # than converting only one or more operands as cardinals.
            "plus",
            "moins",
            "fois",
            "multiplié",
            "multipliée",
            "multipliés",
            "multipliées",
            "divisé",
            "divisée",
            "divisés",
            "divisées",
            "par",
            "égal",
            "égale",
            "égaux",
            "égales",
            "font",
            "fait",
            "virgule",
            "point",
            "pour",
            "cent",
            "pourcent",
            "pourcentage",
            "tiers",
            "moitié",
            "demi",
            "demie",
            "quart",
            "quarts",
            "demis",
            "demies",
            "euro",
            "euros",
            "centime",
            "centimes",
            "dollar",
            "dollars",
            "franc",
            "francs",
            "heure",
            "heures",
            "minute",
            "minutes",
            "seconde",
            "secondes",
            "janvier",
            "février",
            "mars",
            "avril",
            "mai",
            "juin",
            "juillet",
            "août",
            "septembre",
            "octobre",
            "novembre",
            "décembre",
            # The forward parser intentionally stops below one billion.
            # Guard higher French scales so a supported coefficient is not
            # partially converted in expressions such as ``un milliard``.
            "milliard",
            "milliards",
            "billion",
            "billions",
            "billiard",
            "billiards",
            "trillion",
            "trillions",
            "trilliard",
            "trilliards",
            "quadrillion",
            "quadrillions",
            "quadrilliard",
            "quadrilliards",
            "quintillion",
            "quintillions",
            "quintilliard",
            "quintilliards",
            "sextillion",
            "sextillions",
            "sextilliard",
            "sextilliards",
            "septillion",
            "septillions",
            "septilliard",
            "septilliards",
            "octillion",
            "octillions",
            "octilliard",
            "octilliards",
            "nonillion",
            "nonillions",
            "nonilliard",
            "nonilliards",
            "décillion",
            "décillions",
            "décilliard",
            "décilliards",
        }
    )
    _SMALL = {word: value for value, word in enumerate(_ONES)}
    _SMALL.update({"zéro": 0, "zero": 0, "un": 1, "une": 1})
    _TENS_VALUES = {word: value for value, word in _TENS.items()}
    _TENS_VALUES.update({"soixante": 60, "quatre-vingt": 80, "quatre-vingts": 80})
    _TENS_VALUES.update(_REGIONAL_TENS)
    _HUNDRED_WORDS = {"cent", "cents"}
    _MILLION_WORDS = {"million", "millions"}
    _MONTH_WORDS = {
        "janvier",
        "février",
        "mars",
        "avril",
        "mai",
        "juin",
        "juillet",
        "août",
        "septembre",
        "octobre",
        "novembre",
        "décembre",
    }
    _ORDINAL_WORDS = {
        "premier",
        "première",
        "premiers",
        "premières",
        "second",
        "seconde",
        "seconds",
        "secondes",
    }
    _CURRENCY_WORDS = frozenset(
        {
            "centime",
            "centimes",
            "dollar",
            "dollars",
            "dinar",
            "dinars",
            "dirham",
            "dirhams",
            "euro",
            "euros",
            "franc",
            "francs",
            "livre",
            "livres",
            "peso",
            "pesos",
            "roupie",
            "roupies",
            "rouble",
            "roubles",
            "yen",
            "yens",
            "yuan",
            "yuans",
        }
    )
    _CURRENCY_QUALIFIERS = frozenset({"sterling", "suisse", "suisses"})

    @classmethod
    def _is_ordinal_word(cls, word: str) -> bool:
        """Identify ordinal forms that can follow a cardinal component."""
        return word in cls._ORDINAL_WORDS or word.endswith(("ième", "ièmes"))

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Avoid consuming cardinal prefixes of dates and ordinal numerals."""
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        if end < len(matches) and end > start:
            next_word = cls._normalize_word(matches[end].group())
            if next_word in {"huitante", "octante"} and end + 1 < len(matches):
                following = cls._normalize_word(matches[end + 1].group())
                gap = text[matches[end].end() : matches[end + 1].start()]
                if (
                    following in {"un", "une"}
                    and gap
                    and (gap.isspace() or gap in cls.word_joiners)
                ):
                    return False
        if end - start >= 2:
            previous = cls._normalize_word(matches[end - 2].group())
            final = cls._normalize_word(matches[end - 1].group())
            gap = text[matches[end - 2].end() : matches[end - 1].start()]
            if previous in {"huitante", "octante"} and final in {"un", "une"}:
                if gap and (gap.isspace() or gap in cls.word_joiners):
                    return False
        if cls._previous_word_in_sentence(text, matches, start) in cls._MONTH_WORDS:
            return False
        if end < len(matches) and cls._tokens_share_sentence(
            text, matches, end - 1, end
        ):
            next_word = cls._normalize_word(matches[end].group())
            if next_word in cls._MONTH_WORDS or cls._is_ordinal_word(next_word):
                return False
        return True

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Preserve complete unsupported currency amounts.

        Args:
            text: Original input text.
            matches: Original word tokens with source offsets.
            words: NFC-normalized word tokens.
            start: First token of the candidate cardinal.
            end: Exclusive token index after the candidate cardinal.

        Returns:
            Whether the candidate may be normalized independently.
        """
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False

        # French uses ``cent`` and ``mille`` without a preceding ``un``
        # (un million is valid). Preserve these noun-count expressions and
        # any candidate that would otherwise start at its scale word.
        if (
            start > 0
            and words[start - 1] in {"un", "une"}
            and words[start]
            in {
                "cent",
                "cents",
                "mille",
            }
        ):
            return False
        if (
            words[start] in {"un", "une"}
            and start + 1 < len(words)
            and words[start + 1] in {"cent", "cents", "mille"}
        ):
            return False

        # Do not partially consume the tens prefix in malformed regional
        # spellings such as ``huitante-un``; 81 is ``huitante et un``.
        if (
            start < len(words)
            and words[start] in {"huitante", "octante"}
            and end < len(words)
            and words[end] in {"un", "une"}
            and cls._tokens_share_sentence(text, matches, end - 1, end)
        ):
            return False
        if (
            start > 0
            and words[start] in {"un", "une"}
            and words[start - 1] in {"huitante", "octante"}
            and cls._tokens_share_sentence(text, matches, start - 1, start)
        ):
            gap = text[matches[start - 1].end() : matches[start].start()]
            if gap and (gap.isspace() or gap in cls.word_joiners):
                return False

        # Do not convert either side of colloquial compound amounts such as
        # ``deux livres cinquante`` or ``deux francs suisses cinquante``.
        # A single noun after a cardinal (``deux livres`` = two books) remains
        # eligible for ordinary number normalization.
        if (
            end < len(words)
            and cls._tokens_share_sentence(text, matches, end - 1, end)
            and words[end] in cls._CURRENCY_WORDS
        ):
            if (
                end + 1 < len(words)
                and words[end + 1] in cls._CURRENCY_QUALIFIERS
                and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
            ):
                return False
            next_number = end + 1
            while (
                next_number < len(words)
                and words[next_number] in cls._CURRENCY_QUALIFIERS
            ):
                next_number += 1
            if (
                next_number < len(words)
                and cls._parse_number_words(words, next_number) is not None
                and cls._tokens_share_sentence(text, matches, end, next_number)
            ):
                return False

        for currency_index in range(max(0, start - 3), start):
            if words[currency_index] not in cls._CURRENCY_WORDS:
                continue
            if any(
                word not in cls._CURRENCY_QUALIFIERS
                for word in words[currency_index + 1 : start]
            ):
                continue
            for previous_start in range(max(0, currency_index - 12), currency_index):
                previous_number = cls._parse_number_words(words, previous_start)
                if (
                    previous_number is not None
                    and previous_number[1] == currency_index
                    and cls._tokens_share_sentence(text, matches, previous_start, start)
                ):
                    return False
        return True

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if (
            word == "quatre"
            and start + 1 < len(words)
            and words[start + 1]
            in {
                "vingt",
                "vingts",
            }
        ):
            end = start + 2
            if end < len(words):
                remainder = cls._parse_under_hundred(words, end)
                if remainder is not None and 0 < remainder[0] < 20:
                    if words[start + 1] == "vingts":
                        # ``vingt`` loses its plural -s before another number:
                        # ``quatre-vingt-un``, not ``quatre-vingts-un``.
                        return None
                    return 80 + remainder[0], remainder[1]
            return 80, end
        if word == "dix" and start + 1 < len(words):
            unit = cls._SMALL.get(words[start + 1])
            if unit is not None and 7 <= unit <= 9:
                return 10 + unit, start + 2

        if word in cls._SMALL:
            return cls._SMALL[word], start + 1

        if word in cls._TENS_VALUES:
            tens = cls._TENS_VALUES[word]
            end = start + 1
            if tens == 80 and word not in {
                "quatre-vingt",
                "quatre-vingts",
                "huitante",
                "octante",
            }:
                return None
            if end < len(words) and words[end] == "et":
                if end + 1 < len(words) and words[end + 1] in {"un", "une"}:
                    return tens + 1, end + 2
                if tens == 60 and end + 1 < len(words) and words[end + 1] == "onze":
                    return 71, end + 2
                return None
            if end < len(words):
                next_word = words[end]
                if tens == 60 and next_word == "dix":
                    value, after = 70, end + 1
                    if (
                        after < len(words)
                        and words[after] in cls._SMALL
                        and 7 <= cls._SMALL[words[after]] <= 9
                    ):
                        value += cls._SMALL[words[after]]
                        after += 1
                    return value, after
                if (
                    tens == 60
                    and next_word in cls._SMALL
                    and 10 <= cls._SMALL[next_word] < 20
                ):
                    return tens + cls._SMALL[next_word], end + 1
                if (
                    20 <= tens <= 60
                    and next_word in cls._SMALL
                    and 2 <= cls._SMALL[next_word] <= 9
                ):
                    return tens + cls._SMALL[next_word], end + 1
                if (
                    tens == 80
                    and next_word in cls._SMALL
                    and 1 <= cls._SMALL[next_word] < 20
                ):
                    return tens + cls._SMALL[next_word], end + 1
                if (
                    tens in {70, 80, 90}
                    and next_word in cls._SMALL
                    and 2 <= cls._SMALL[next_word] <= 9
                ):
                    return tens + cls._SMALL[next_word], end + 1
            return tens, end

        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] in cls._HUNDRED_WORDS:
            if words[start] == "cents":
                # ``cent`` is the standalone cardinal; plural ``cents`` needs
                # a multiplier (``deux cents``) and cannot precede another
                # number without losing its plural marker.
                return None
            end = start + 1
            remainder = cls._parse_under_hundred(words, end)
            if remainder is not None and 0 < remainder[0] < 100:
                return 100 + remainder[0], remainder[1]
            return 100, end

        coefficient_result = cls._parse_under_hundred(words, start)
        if coefficient_result is None:
            return None
        coefficient, end = coefficient_result
        if end < len(words) and words[end] in cls._HUNDRED_WORDS:
            if coefficient < 1 or coefficient > 9:
                return None
            value = coefficient * 100
            if words[end] == "cents":
                remainder = cls._parse_under_hundred(words, end + 1)
                if remainder is not None and 0 < remainder[0] < 100:
                    # ``cent`` is invariable before another numeral.
                    return None
            end += 1
            remainder = cls._parse_under_hundred(words, end)
            if remainder is not None and 0 < remainder[0] < 100:
                return value + remainder[0], remainder[1]
            return value, end
        return coefficient_result

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        index = start
        total = 0
        previous_scale = 10**10
        used_scale = False
        while index < len(words):
            if words[index] == "mille":
                coefficient, scale, end = 1, 1000, index + 1
            else:
                parsed = cls._parse_under_thousand(words, index)
                if parsed is None:
                    # ``million`` is a noun and requires an expressed
                    # coefficient (``un million``); do not infer one from a
                    # bare singular or plural scale noun.
                    return None
                else:
                    coefficient, after_coefficient = parsed
                    if (
                        after_coefficient < len(words)
                        and words[after_coefficient] == "mille"
                    ):
                        # ``cent`` and ``vingt`` lose plural -s before another
                        # numeral, including ``mille``. Keep malformed spellings
                        # intact instead of interpreting their numeric value.
                        if after_coefficient and words[after_coefficient - 1] in {
                            "cents",
                            "vingts",
                        }:
                            return None
                        scale, end = 1000, after_coefficient + 1
                    elif (
                        after_coefficient < len(words)
                        and words[after_coefficient] in cls._MILLION_WORDS
                    ):
                        scale, end = 1_000_000, after_coefficient + 1
                    else:
                        if (
                            not used_scale
                            and coefficient == 1
                            and words[index] in {"un", "une"}
                        ):
                            # A following noun makes these ordinary articles;
                            # an isolated ``un`` remains usable as a numeral.
                            if (
                                after_coefficient < len(words)
                                and words[after_coefficient] not in cls._SMALL
                            ):
                                return None
                        if not used_scale:
                            return coefficient, after_coefficient
                        return total + coefficient, after_coefficient
            if coefficient < 1 or coefficient > 999 or scale >= previous_scale:
                return None
            total += coefficient * scale
            previous_scale = scale
            used_scale = True
            index = end
        return (total, index) if used_scale else None

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in cls._SMALL
            or word in cls._TENS_VALUES
            or word in cls._HUNDRED_WORDS
            or word in cls._MILLION_WORDS
            or word in {"mille", "quatre", "dix", "et", "vingt", "vingts"}
        )

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word != "et" and super()._can_start_number(word)

    @classmethod
    def _is_joinable_gap(cls, gap: str) -> bool:
        if cls._contains_sentence_boundary(gap):
            return False
        return bool(gap) and (gap.isspace() or gap in cls.word_joiners)
