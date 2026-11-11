"""
Copyright 2025 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import re
from collections.abc import Callable
from datetime import date
from fractions import Fraction
from typing import Iterator, List, Match, Optional, Union

import regex
from more_itertools import windowed

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
)
from .normalization_diagnostics import record_event

# English short scale: the largest supported reverse cardinal is 999 billion.
_MAX_REVERSE_INTEGER = 999_999_999_999
_MEASUREMENT_UNITS = {
    "mg": ("milligram", "milligrams"),
    "kg": ("kilogram", "kilograms"),
    "km": ("kilometer", "kilometers"),
    "m": ("meter", "meters"),
    "°C": ("degree Celsius", "degrees Celsius"),
    "°F": ("degree Fahrenheit", "degrees Fahrenheit"),
}
_MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_MULTIPLIERS = {
    "hundred": 100,
    "thousand": 1_000,
    **{
        name: 10 ** (6 + 3 * index)
        for index, name in enumerate(
            (
                "million",
                "billion",
                "trillion",
                "quadrillion",
                "quintillion",
                "sextillion",
                "septillion",
                "octillion",
                "nonillion",
                "decillion",
            )
        )
    },
}
_MAGNITUDE_PATTERN = (
    "(?i:" + "|".join(sorted(_MULTIPLIERS, key=len, reverse=True)) + ")"
)
# English major-unit names follow Unicode CLDR's English currency data:
# https://github.com/unicode-org/cldr/blob/main/common/main/en.xml
_CURRENCY_UNITS = {
    "$": ("dollar", "dollars"),
    "€": ("euro", "euros"),
    "£": ("pound", "pounds"),
    "¢": ("cent", "cents"),
    "¥": ("yen", "yen"),
    "₹": ("rupee", "rupees"),
    "₩": ("won", "won"),
    "₽": ("ruble", "rubles"),
    "₺": ("turkish lira", "turkish lira"),
    "CNY": ("yuan", "yuan"),
    "NOK": ("Norwegian krone", "Norwegian kroner"),
    "CHF": ("swiss franc", "swiss francs"),
    "CAD": ("canadian dollar", "canadian dollars"),
    "AUD": ("australian dollar", "australian dollars"),
    "NZD": ("new zealand dollar", "new zealand dollars"),
    "SGD": ("singapore dollar", "singapore dollars"),
    "HKD": ("hong kong dollar", "hong kong dollars"),
    "BRL": ("brazilian real", "brazilian reals"),
    "MXN": ("mexican peso", "mexican pesos"),
    "ZAR": ("south african rand", "south african rand"),
    "AED": ("uae dirham", "uae dirhams"),
    "SAR": ("saudi riyal", "saudi riyals"),
}
_CURRENCY_ALIASES = {key: key for key in _CURRENCY_UNITS}
_CURRENCY_ALIASES.update(
    {
        "USD": "$",
        "EUR": "€",
        "GBP": "£",
        "JPY": "¥",
        "INR": "₹",
        "KRW": "₩",
        "RUB": "₽",
        "TRY": "₺",
        "US$": "$",
        "C$": "CAD",
        "CA$": "CAD",
        "A$": "AUD",
        "AU$": "AUD",
        "NZ$": "NZD",
        "S$": "SGD",
        "SG$": "SGD",
        "HK$": "HKD",
        "R$": "BRL",
    }
)
_CURRENCY_WORD_ALIASES = {
    name: symbol for symbol, names in _CURRENCY_UNITS.items() for name in names
}
_CURRENCY_WORD_ALIASES.update(
    {
        "us dollar": "$",
        "us dollars": "$",
        "british pound": "£",
        "british pounds": "£",
        "japanese yen": "¥",
        "chinese yuan": "CNY",
        "indian rupee": "₹",
        "indian rupees": "₹",
        "south korean won": "₩",
        "russian ruble": "₽",
        "russian rubles": "₽",
    }
)

_CURRENCY_WORD_PATTERN = re.compile(
    r"(?<!\w)(?:"
    + "|".join(
        re.escape(name)
        for name in sorted(
            {*_CURRENCY_WORD_ALIASES, "penny", "pence"}, key=len, reverse=True
        )
    )
    + r")(?!\w)"
)

# Minor-unit phrasing is deliberately limited to explicitly supported units.
# Other currencies retain decimal "point" pronunciation without rounding.
_CURRENCY_MINOR_UNITS = {
    "$": ("cent", "cents"),
    "€": ("cent", "cents"),
    "£": ("penny", "pence"),
    **{code: ("cent", "cents") for code in ("CAD", "AUD", "NZD", "SGD", "HKD")},
    "NOK": ("øre", "øre"),
}
_CASE_SENSITIVE_CURRENCY_CODES = {"TRY", "RUB"}
_CURRENCY_PATTERN = (
    "(?:"
    + "|".join(
        (
            rf"(?-i:{re.escape(key)})"
            if key in _CASE_SENSITIVE_CURRENCY_CODES
            else rf"(?i:{re.escape(key)})"
        )
        for key in sorted(_CURRENCY_ALIASES, key=len, reverse=True)
    )
    + ")"
)
_CURRENCY_CODE_PATTERN = (
    "(?:"
    + "|".join(
        (
            rf"(?-i:{re.escape(key)})"
            if key in _CASE_SENSITIVE_CURRENCY_CODES
            else rf"(?i:{re.escape(key)})"
        )
        for key in sorted(_CURRENCY_ALIASES, key=len, reverse=True)
        if not regex.fullmatch(r"\p{Sc}", key)
    )
    + ")"
)
_DECIMAL_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
_SCIENTIFIC_EXPRESSION = (
    rf"(?<![\w.,])(?P<sign>[+\-−]?)(?P<currency_prefix>{_CURRENCY_PATTERN})?"
    rf"(?P<mantissa>[+\-−]?{_DECIMAL_NUMBER})"
    r"(?:[eE]|[ \t]*[×x*][ \t]*10(?:\^|\*\*))"
    rf"(?P<exponent>[+\-−]?\d+)(?P<currency_suffix>{_CURRENCY_PATTERN}|%)?"
    r"(?!\w|[.,/:\-−]\d)"
)
_SCIENTIFIC_PATTERN = re.compile(_SCIENTIFIC_EXPRESSION)
# Keep malformed scientific-looking tokens atomic rather than converting an
# isolated exponent fragment, such as the "4" in "1e3.4".
_SCIENTIFIC_CANDIDATE = (
    rf"(?<!\w)(?:[+\-−]?(?:{_CURRENCY_PATTERN})?|{_CURRENCY_PATTERN}[+\-−]?)"
    r"(?:\d+(?:[.,:/−-]\d+)*|\.\d+)"
    r"(?:[eE]|[ \t]*[×x*][ \t]*10(?:\^|\*\*))"
    rf"[+\-−]?(?:\d+(?:[.,:/−-]\d+)*)?(?:{_CURRENCY_PATTERN}|%)?(?!\w)"
)
_SCIENTIFIC_CANDIDATE_PATTERN = re.compile(_SCIENTIFIC_CANDIDATE)
# A strict supported literal, and a more permissive numeric envelope used to
# preserve malformed signs, unknown currency symbols, dates, and ranges atomically.
_VALID_NUMERIC_LITERAL = re.compile(
    rf"(?:[+\-−]?{_DECIMAL_NUMBER}(?:st|nd|rd|th|s)?"
    rf"|[+\-−]?{_DECIMAL_NUMBER}(?:%|{_CURRENCY_PATTERN})"
    rf"|(?:[+\-−]?{_CURRENCY_PATTERN}|{_CURRENCY_PATTERN}[+\-−]){_DECIMAL_NUMBER})"
)
_RANGE_NUMERIC_EXPRESSION = (
    rf"[+\-−]?{_DECIMAL_NUMBER}[ \t]*[\-‐‑‒–—―][ \t]*"
    rf"[+\-−]?{_DECIMAL_NUMBER}"
    r"(?:[ \t]*(?:°[cCfF]|mg|kg|km|m))?"
)
_DATE_NUMERIC_EXPRESSION = (
    r"(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}-\d{1,2}-\d{2,4}|"
    r"\d{4}/\d{1,2}/\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4})"
)
_TIME_NUMERIC_EXPRESSION = (
    # The candidate grammar is deliberately wider than the supported HH:MM
    # grammar: malformed seconds and offsets must never expose a digit fragment.
    r"\d{1,2}:\d+(?::\d+)*(?:\.\d+)?"
    r"(?:[ \t]*(?i:a\.?m\.?|p\.?m\.?))?"
    r"(?:[ \t]*(?i:UTC|GMT|[ECMP][SD]T|CEST|CET|BST|IST|JST|Z)"
    r"(?:[+\-]\d+(?::\d+)?)?|[+\-]\d+(?::\d+)?)?"
)
# Compound units are candidates for preservation, not supported verbalizations.
_MEASUREMENT_UNIT_EXPRESSION = (
    r"(?:°[cCfF]|mg|kg|km|m)(?:/[A-Za-z°][\w°]*(?:\^[+\-−]?\d+)?)*"
)
_NUMERIC_EXPRESSION = (
    rf"(?<!\w)(?:{_DATE_NUMERIC_EXPRESSION}|{_TIME_NUMERIC_EXPRESSION}|"
    rf"{_RANGE_NUMERIC_EXPRESSION}|[+\-−]?\d+[ \t]+\d+/\d+|"
    rf"(?:\p{{Sc}}[ \t]+)?(?:[+\-−%]|\p{{Sc}}|{_CURRENCY_CODE_PATTERN})*"
    r"(?:\d+(?:(?:[.,:/−\-‐‑‒–—―]+\d+)|(?:[ \u00a0]\d{3}))*|\.\d+)"
    r"(?:(?:[eE]|[ \t]*[×x*][ \t]*10(?:\^|\*\*))"
    r"[+\-−]*(?:\d+(?:[.,:/−-]+\d+)*)?)*"
    rf"(?:{_MAGNITUDE_PATTERN})?"
    rf"(?:st|nd|rd|th|s)?(?:%|\p{{Sc}}|{_CURRENCY_CODE_PATTERN})*"
    rf"(?:{_MAGNITUDE_PATTERN})?"
    r"(?:[ \t]+\p{Sc}(?![ \t]*[+\-−]?(?:\d|\.\d)))?"
    rf"(?:[ \t]*{_MEASUREMENT_UNIT_EXPRESSION})?"
    r")"
    # Keep malformed numeric identifiers atomic so character cleanup cannot
    # erase their separators or let a later stage convert only one component.
    r"(?:-[A-Za-z][\w-]*)?(?!\w|[.,:/−\-‐‑‒–—―]\d)"
)
_NUMERIC_EXPRESSION_PATTERN = regex.compile(_NUMERIC_EXPRESSION)
# Preserve case-folded currency syntax during character cleanup without
# interpreting lowercase verbs as monetary amounts during conversion.
_numeric_syntax = _NUMERIC_EXPRESSION
for _code in _CASE_SENSITIVE_CURRENCY_CODES:
    _numeric_syntax = _numeric_syntax.replace(rf"(?-i:{_code})", rf"(?i:{_code})")
_NUMERIC_SYNTAX_EXPRESSION_PATTERN = regex.compile(_numeric_syntax)
_NUMBER_OR_BOUNDARY_PATTERN = regex.compile(
    rf"(?P<number>{_NUMERIC_EXPRESSION})|(?P<boundary>[\p{{P}}\p{{S}}])"
)


def _structured_numeric_kind(expression: str) -> str | None:
    """Classify visible date, time, range, and fraction syntax for diagnostics."""
    if re.search(r"-[A-Za-z][\w-]*$", expression):
        return None
    if re.fullmatch(r"[+\-−]?\d+[ \t]+\d+/\d+", expression):
        return "fraction"
    if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", expression):
        return "date"
    if re.fullmatch(r"\d{1,2}-\d{1,2}-\d{2,4}", expression):
        return "date"
    if re.search(r"\d[ \t]*[\-‐‑‒–—―][ \t]*[+\-−]?\d", expression):
        return "range"
    if re.search(r"\d:\d", expression):
        return "time"
    if re.search(r"\d/\d", expression):
        if re.fullmatch(r"\d{4}/\d{1,2}/\d{1,2}", expression):
            return "date"
        if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", expression):
            return "date"
        return "fraction"
    if re.search(rf"{_MEASUREMENT_UNIT_EXPRESSION}$", expression):
        return "measurement"
    return None


class _EnglishNumberNormalizerCommonMixin(BaseNumberNormalizer):
    """
    A robust English number normalization utility that converts spelled-out numbers
    and numeric expressions into standard Arabic numeral forms.

    Features:
        - Converts written numbers (e.g., "twenty five") to digits ("25")
        - Handles suffixes like ordinals ("first", "101st") and decades ("1960s")
        - Converts currency expressions (e.g., "$20 million" to "$20000000")
        - Supports expressions like "one oh one" to "101"
        - Deals with multipliers (hundred, thousand, million, etc.)
        - Supports common filler modifiers like "double" and "triple"
        - Preserves and normalizes special symbols (%, ¢, $, £, €)
        - Configurable for integrating into ASR post-processing or NLP pipelines

    Attributes:
        zeros (set): Set of zero-word variants like 'o' and 'zero'.
        ones (dict): Mapping of one-to-nineteen words to their numeric values.
        ones_plural (dict): Plural forms of one-to-nineteen words.
        ones_ordinal (dict): Ordinal forms (e.g., 'first', 'second', etc.).
        ones_suffixed (dict): Combined plural and ordinal forms.
        tens (dict): Tens words (e.g., 'twenty', 'thirty') mapped to values.
        tens_plural (dict): Plural forms of tens.
        tens_ordinal (dict): Ordinal forms of tens (e.g., 'twentieth').
        tens_suffixed (dict): Combined plural and ordinal tens.
        multipliers (dict): Magnitude multipliers (e.g., 'million', 'billion').
        multipliers_plural (dict): Plural forms of multipliers.
        multipliers_ordinal (dict): Ordinal forms of multipliers.
        multipliers_suffixed (dict): Combined plural and ordinal multipliers.
        preceding_prefixers (dict): Words that act as numeric prefixes (e.g., 'minus').
        following_prefixers (dict): Words that follow numbers (e.g., 'dollars', 'cents').
        prefixes (set): All recognized prefix symbols.
        suffixers (dict): Postfix modifiers such as 'percent'.
        specials (set): Special control words like 'and', 'point', 'double'.
        decimals (set): Words allowed in decimal numbers.
        words (set): All valid words handled by the normalizer.
        literal_words (set): Words like 'one' or 'ones' that may be left unconverted.
    """

    def __init__(self) -> None:
        self._init_digits()
        self._init_tens()
        self._init_multipliers()
        self._init_prefix_suffix()
        self._init_specials()
        self._build_vocab()

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Leave text unchanged because English handles broader number forms.

        Args:
            text: Text to pass through unchanged.

        Returns:
            The input text and an empty list of protected expressions.
        """
        return text, []

    @staticmethod
    def restore_protected_numbers(text: str, originals: list[str]) -> str:
        """Leave text unchanged; English does not shield numeric expressions.

        Args:
            text: Text to pass through unchanged.
            originals: Unused list retained for the base-class interface.

        Returns:
            The input text unchanged.
        """
        return text

    @staticmethod
    def _ascii_decimal_digits(text: str) -> str:
        """Canonicalize decimal digit glyphs inside a recognized number.

        Args:
            text: A supported numeric value whose punctuation is retained.

        Returns:
            The value with Unicode decimal digits represented as ASCII digits.
        """
        return "".join(str(int(char)) if char.isdecimal() else char for char in text)

    @staticmethod
    def preserve_currency_codes_before_casefold(text: str) -> str:
        """Preserve explicit uppercase currency codes that are English words.

        Args:
            text: Text before lowercasing, with Unicode normalization applied.

        Returns:
            Text with uppercase TRY and RUB in numeric positions replaced by
            their unambiguous symbols. Lowercase verbs and unattached uppercase
            words remain ordinary text. Uppercase codes are a scoring convention
            and cannot disambiguate intent in fully uppercase transcripts.
        """
        codes = "|".join(sorted(_CASE_SENSITIVE_CURRENCY_CODES))
        text = re.sub(
            rf"(?<!\w)({codes})(?=[ \t]*[+\-−]?(?:\d|\.\d))",
            lambda match: _CURRENCY_ALIASES[match.group(1)],
            text,
        )
        text = re.sub(
            rf"(?<=\d)([ \t]*)({codes})(?!\w)",
            lambda match: match.group(1) + _CURRENCY_ALIASES[match.group(2)],
            text,
        )
        return re.sub(
            rf"(?<![A-Za-z_])({_MAGNITUDE_PATTERN})([ \t]*)({codes})(?!\w)",
            lambda match: match.group(1)
            + match.group(2)
            + _CURRENCY_ALIASES[match.group(3)],
            text,
        )

    @staticmethod
    def numeric_expression_spans(text: str) -> Iterator[tuple[int, int]]:
        """Locate numeral forms whose syntax must survive character cleanup.

        Args:
            text: Number-normalized text, potentially containing decimals,
                signs, currency, percentages, or ordinal and decade suffixes.

        Yields:
            Start and end offsets of numeric expressions, excluding surrounding
            punctuation such as a sentence-final period. This includes composite
            forms such as dates and times, so unsupported syntax is preserved.
        """
        for match in _NUMERIC_SYNTAX_EXPRESSION_PATTERN.finditer(text):
            yield match.span()

    @staticmethod
    def _map_structured_numeric_candidates(
        text: str,
        kind: str,
        pattern: re.Pattern[str],
        render: Callable[[re.Match[str]], str],
    ) -> str:
        """Parse only whole candidates, preserving unsupported enclosing syntax.

        Args:
            text: Transcript with numeric syntax intact.
            kind: Structured expression type handled by this stage.
            pattern: Strict grammar for supported forms of that type.
            render: Conversion or validation of a complete strict match.

        Returns:
            Text with supported candidates converted exactly once.
        """

        def replace(match: regex.Match[str]) -> str:
            expression = match.group()
            if _structured_numeric_kind(expression) != kind:
                return expression
            parsed = pattern.fullmatch(expression)
            if parsed is None:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    f"unsupported_{kind}",
                    expression,
                    None,
                    reason=f"The complete {kind} expression does not match a supported reading grammar.",
                )
                return expression
            return render(parsed)

        return _NUMERIC_EXPRESSION_PATTERN.sub(replace, text)

    @staticmethod
    def _map_number_phrases(text: str, convert: Callable[[str], str]) -> str:
        """Convert number phrases between punctuation and symbol boundaries.

        Args:
            text: Input text with punctuation and numeric syntax intact.
            convert: Conversion applied to each phrase between boundaries.

        Returns:
            Converted text retaining boundary characters and adjacent whitespace.
        """

        def convert_segment(segment: str) -> str:
            if not segment.strip():
                return segment
            leading = segment[: len(segment) - len(segment.lstrip())]
            trailing = segment[len(segment.rstrip()) :]
            return leading + convert(segment.strip()) + trailing

        pieces = []
        start = 0
        for match in _NUMBER_OR_BOUNDARY_PATTERN.finditer(text):
            if match.group("boundary") is None:
                if _SCIENTIFIC_CANDIDATE_PATTERN.fullmatch(match.group()) or re.search(
                    r"[ \u00a0]\d", match.group()
                ):
                    # Isolate grouped digits so phrase tokenization cannot
                    # split them into unrelated integer values.
                    pieces.append(convert_segment(text[start : match.start()]))
                    pieces.append(convert_segment(match.group()))
                    start = match.end()
                continue
            pieces.append(convert_segment(text[start : match.start()]))
            pieces.append(match.group())
            start = match.end()
        pieces.append(convert_segment(text[start:]))
        return "".join(pieces)

    def _init_digits(self) -> None:
        """Initializes mappings for zero, one-to-nineteen, plural, and ordinal forms."""
        self.zeros = {"o", "oh", "zero"}
        self.ones = {
            name: i
            for i, name in enumerate(
                [
                    "one",
                    "two",
                    "three",
                    "four",
                    "five",
                    "six",
                    "seven",
                    "eight",
                    "nine",
                    "ten",
                    "eleven",
                    "twelve",
                    "thirteen",
                    "fourteen",
                    "fifteen",
                    "sixteen",
                    "seventeen",
                    "eighteen",
                    "nineteen",
                ],
                start=1,
            )
        }
        self.ones_plural = {
            "sixes" if name == "six" else name + "s": (value, "s")
            for name, value in self.ones.items()
        }
        self.ones_ordinal = {
            "zeroth": (0, "th"),
            "first": (1, "st"),
            "second": (2, "nd"),
            "third": (3, "rd"),
            "fifth": (5, "th"),
            "ninth": (9, "th"),
            "twelfth": (12, "th"),
            **{
                name + ("h" if name.endswith("t") else "th"): (val, "th")
                for name, val in self.ones.items()
                if val > 3 and val not in {5, 9, 12}
            },
        }
        self.ones_suffixed = {**self.ones_plural, **self.ones_ordinal}

    def _init_tens(self) -> None:
        """Initializes mappings for tens (twenty, thirty, etc.), including plural and ordinal forms."""
        self.tens = {
            "twenty": 20,
            "thirty": 30,
            "forty": 40,
            "fifty": 50,
            "sixty": 60,
            "seventy": 70,
            "eighty": 80,
            "ninety": 90,
        }
        self.tens_plural = {
            name.replace("y", "ies"): (val, "s") for name, val in self.tens.items()
        }
        self.tens_ordinal = {
            name.replace("y", "ieth"): (val, "th") for name, val in self.tens.items()
        }
        self.tens_suffixed = {**self.tens_plural, **self.tens_ordinal}

    def _init_multipliers(self) -> None:
        """Initializes mappings for large number multipliers like thousand, million, etc., including plural and ordinal forms."""
        self.multipliers = _MULTIPLIERS.copy()
        self.multipliers_plural = {
            name + "s": (val, "s") for name, val in self.multipliers.items()
        }
        self.multipliers_ordinal = {
            name + "th": (val, "th") for name, val in self.multipliers.items()
        }
        self.multipliers_suffixed = {
            **self.multipliers_plural,
            **self.multipliers_ordinal,
        }

    def _init_prefix_suffix(self) -> None:
        """Initializes mappings for prefix symbols (positive, negative) and suffix terms (currency, percent)."""
        self.preceding_prefixers = {
            "minus": "-",
            "negative": "-",
            "plus": "+",
            "positive": "+",
        }
        self.following_prefixers = {
            "pound": "£",
            "pounds": "£",
            "euro": "€",
            "euros": "€",
            "dollar": "$",
            "dollars": "$",
            "cent": "¢",
            "cents": "¢",
        }
        self.following_prefixers.update(
            {
                word: symbol
                for symbol, names in _CURRENCY_UNITS.items()
                for word in names
                if " " not in word
            }
        )
        self.prefixes = set(self.preceding_prefixers.values()) | set(
            self.following_prefixers.values()
        )
        self.suffixers = {
            "per": {"cent": "%"},
            "percent": "%",
        }

    def _init_specials(self) -> None:
        """Initializes special control words such as 'and', 'double', 'point'."""
        self.specials = {"and", "double", "triple", "point"}
        self.literal_words = {"one", "ones"}

    def _build_vocab(self) -> None:
        """Builds the full set of recognized words from all category dictionaries."""
        self.decimals = {*self.ones, *self.tens, *self.zeros}
        self.words = set().union(
            self.zeros,
            self.ones,
            self.ones_suffixed,
            self.tens,
            self.tens_suffixed,
            self.multipliers,
            self.multipliers_suffixed,
            self.preceding_prefixers,
            self.following_prefixers,
            self.suffixers,
            self.specials,
        )

    def process_words(self, words: List[str]) -> Iterator[str]:
        """
        Process a list of tokenized words and convert recognized number patterns
        (e.g., 'twenty five', 'one oh one', 'ten thousand dollars') into numeric strings.

        Args:
            words (List[str]): A tokenized list of words from a text or transcript.

        Yields:
            Iterator[str]: Converted or unchanged word tokens, as normalized string values.
        """
        prefix: Optional[str] = None
        value: Optional[Union[str, int]] = None
        skip = False
        scaled_prefix = 0

        def to_fraction(s: str) -> Optional[Fraction]:
            try:
                return Fraction(s)
            except ValueError:
                return None

        def output(result: Union[str, int]) -> str:
            nonlocal prefix, value
            result = str(result)
            if result.startswith("."):
                result = "0" + result
            if prefix is not None:
                result = prefix + result
            value = None
            prefix = None
            return result

        if len(words) == 0:
            return

        for index, (prev, current, next) in enumerate(
            windowed([None] + words + [None], 3)
        ):
            if skip:
                skip = False
                continue

            next_is_numeric = next is not None and re.fullmatch(
                rf"(?:{_CURRENCY_PATTERN})?{_DECIMAL_NUMBER}", next
            )
            next_is_decimal = next is not None and re.fullmatch(_DECIMAL_NUMBER, next)
            literal = re.fullmatch(
                rf"(?P<prefix>(?:[+\-−]?(?:{_CURRENCY_PATTERN})?|{_CURRENCY_PATTERN}[+\-−]))"
                rf"(?P<value>{_DECIMAL_NUMBER})",
                current,
            )
            token_prefix = literal.group("prefix") if literal else ""
            has_prefix = bool(token_prefix)
            current_without_prefix = literal.group("value") if literal else current
            if literal:
                # arabic numbers (potentially with signs and fractions)
                f = to_fraction(current_without_prefix)
                if f is None:
                    if value is not None:
                        yield output(value)
                    yield output(current)
                    continue
                if (
                    isinstance(value, str)
                    and re.fullmatch(r"\d*\.\d*", value)
                    and not has_prefix
                    and current_without_prefix.isdecimal()
                ):
                    # Leading zeros belong to the fractional digit sequence.
                    value += self._ascii_decimal_digits(current_without_prefix)
                    continue
                integer_part = current_without_prefix.partition(".")[0]
                if len(integer_part) > 1 and int(integer_part[0]) == 0:
                    if value is not None:
                        yield output(value)
                    yield output(current)
                    continue

                current_without_prefix = self._ascii_decimal_digits(
                    current_without_prefix
                )
                if (
                    isinstance(value, int)
                    and not has_prefix
                    and current_without_prefix.isdecimal()
                    and prev in self.multipliers
                    and value % self.multipliers[prev] == 0
                    and 0 <= f.numerator < self.multipliers[prev]
                ):
                    # A smaller numeral can complete a preceding magnitude:
                    # "one hundred 23" and "two million 350 thousand".
                    value += f.numerator
                    continue

                if value is not None:
                    if (
                        isinstance(value, str)
                        and value.endswith(".")
                        and not has_prefix
                    ):
                        # concatenate decimals / ip address components
                        value = str(value) + str(current)
                        continue
                    else:
                        yield output(value)

                if has_prefix:
                    sign = (
                        "-"
                        if any(c in token_prefix for c in "-−")
                        else ("+" if "+" in token_prefix else "")
                    )
                    symbol = token_prefix.strip("+-−")
                    symbol = _CURRENCY_ALIASES.get(symbol.upper(), symbol)
                    if not sign and prefix in {"-", "+"}:
                        sign = prefix
                    prefix = sign + symbol
                if f.denominator == 1 and "." not in current_without_prefix:
                    value = f.numerator  # store integers as int
                else:
                    value = current_without_prefix
            elif re.fullmatch(r"\d+(?:st|nd|rd|th)", current):
                ordinal = re.fullmatch(r"(\d+)(st|nd|rd|th)", current)
                assert ordinal is not None
                digits, suffix = ordinal.groups()
                try:
                    number = int(digits)
                except ValueError:
                    number = None
                if (
                    isinstance(value, int)
                    and prev in self.multipliers
                    and value % self.multipliers[prev] == 0
                    and not (prefix or "").lstrip("+-−")
                    and number is not None
                    and 0 <= number < self.multipliers[prev]
                    and not (len(digits) > 1 and int(digits[0]) == 0)
                    and suffix == self._ordinal_suffix(number)
                ):
                    yield output(str(value + number) + suffix)
                else:
                    if value is not None:
                        yield output(value)
                    yield current
            elif current not in self.words:
                # non-numeric words
                if value is not None:
                    yield output(value)
                yield output(current)
            elif current in self.zeros:
                if (
                    current == "zero"
                    and isinstance(value, int)
                    and prev == "and"
                    and index >= 2
                    and words[index - 2] in self.multipliers
                ):
                    # Additive zero after a magnitude is not a digit appended
                    # to its coefficient: "one hundred and zero" is 100.
                    continue
                if (
                    current in {"o", "oh"}
                    and value is None
                    and prefix is None
                    and next not in self.ones
                    and next not in self.zeros
                    and not next_is_decimal
                ):
                    yield current
                else:
                    value = str(value or "") + "0"
            elif current in self.ones:
                ones = self.ones[current]

                if value is None:
                    value = ones
                elif isinstance(value, str) or prev in self.ones:
                    if (
                        prev in self.tens and ones < 10
                    ):  # replace the last zero with the digit
                        assert value[-1] == "0"
                        value = value[:-1] + str(ones)
                    else:
                        value = str(value) + str(ones)
                elif ones < 10:
                    if value % 10 == 0:
                        value += ones
                    else:
                        value = str(value) + str(ones)
                else:  # eleven to nineteen
                    if value % 100 == 0:
                        value += ones
                    else:
                        value = str(value) + str(ones)
            elif current in self.ones_suffixed:
                # ordinal or cardinal; yield the number right away
                ones, suffix = self.ones_suffixed[current]
                if value is None:
                    yield output(str(ones) + suffix)
                elif isinstance(value, str) or prev in self.ones:
                    if prev in self.tens and ones < 10:
                        assert value[-1] == "0"
                        yield output(value[:-1] + str(ones) + suffix)
                    else:
                        yield output(str(value) + str(ones) + suffix)
                elif ones < 10:
                    if value % 10 == 0:
                        yield output(str(value + ones) + suffix)
                    else:
                        yield output(str(value) + str(ones) + suffix)
                else:  # eleven to nineteen
                    if value % 100 == 0:
                        yield output(str(value + ones) + suffix)
                    else:
                        yield output(str(value) + str(ones) + suffix)
                value = None
            elif current in self.tens:
                tens = self.tens[current]
                if value is None:
                    value = tens
                elif isinstance(value, str):
                    value = str(value) + str(tens)
                else:
                    if value % 100 == 0:
                        value += tens
                    else:
                        value = str(value) + str(tens)
            elif current in self.tens_suffixed:
                # ordinal or cardinal; yield the number right away
                tens, suffix = self.tens_suffixed[current]
                if value is None:
                    yield output(str(tens) + suffix)
                elif isinstance(value, str):
                    yield output(str(value) + str(tens) + suffix)
                else:
                    if value % 100 == 0:
                        yield output(str(value + tens) + suffix)
                    else:
                        yield output(str(value) + str(tens) + suffix)
            elif current in self.multipliers:
                multiplier = self.multipliers[current]
                if value is None:
                    value = multiplier
                    scaled_prefix = 0
                elif isinstance(value, str) or value == 0:
                    f = to_fraction(value)
                    p = f * multiplier if f is not None else None
                    if f is not None and p.denominator == 1:
                        value = p.numerator
                    else:
                        yield output(value)
                        value = multiplier
                    scaled_prefix = 0
                else:
                    scale = max(1000, multiplier)
                    before = value // scale * scale
                    if prev in self.multipliers:
                        before = scaled_prefix if scaled_prefix >= multiplier else 0
                    residual = value - before
                    value = before + residual * multiplier
                    scaled_prefix = before
            elif current in self.multipliers_suffixed:
                multiplier, suffix = self.multipliers_suffixed[current]
                if value is None:
                    yield output(str(multiplier) + suffix)
                elif isinstance(value, str):
                    f = to_fraction(value)
                    p = f * multiplier if f is not None else None
                    if f is not None and p.denominator == 1:
                        yield output(str(p.numerator) + suffix)
                    else:
                        yield output(value)
                        yield output(str(multiplier) + suffix)
                else:  # int
                    scale = max(1000, multiplier)
                    before = value // scale * scale
                    if prev in self.multipliers:
                        before = scaled_prefix if scaled_prefix >= multiplier else 0
                    residual = value - before
                    value = before + residual * multiplier
                    yield output(str(value) + suffix)
                value = None
            elif current in self.preceding_prefixers:
                # apply prefix (positive, minus, etc.) if it precedes a number
                if value is not None:
                    yield output(value)

                after_next = words[index + 2] if index + 2 < len(words) else None
                point_number = next == "point" and (
                    after_next in self.decimals
                    or (after_next is not None and after_next.isdecimal())
                )
                repeated_number = next in {"double", "triple"} and (
                    after_next in self.ones or after_next in self.zeros
                )
                numeric_word = next in (
                    self.zeros
                    | self.ones.keys()
                    | self.tens.keys()
                    | self.multipliers.keys()
                    | self.ones_suffixed.keys()
                    | self.tens_suffixed.keys()
                    | self.multipliers_suffixed.keys()
                )
                if numeric_word or next_is_numeric or point_number or repeated_number:
                    prefix = self.preceding_prefixers[current]
                else:
                    yield output(current)
            elif current in self.following_prefixers:
                # apply prefix (dollars, cents, etc.) only after a number
                if value is not None:
                    existing_unit = (prefix or "").lstrip("+-−")
                    if (
                        existing_unit
                        and existing_unit != self.following_prefixers[current]
                    ):
                        yield output(value)
                        yield current
                        continue
                    sign = (prefix or "")[:1]
                    sign = sign if sign in {"-", "+"} else ""
                    prefix = sign + self.following_prefixers[current]
                    yield output(value)
                else:
                    yield output(current)
            elif current in self.suffixers:
                # apply suffix symbols (percent -> '%')
                if value is not None:
                    suffix = self.suffixers[current]
                    if isinstance(suffix, dict):
                        if next in suffix:
                            yield output(str(value) + suffix[next])
                            skip = True
                        else:
                            yield output(value)
                            yield output(current)
                    else:
                        yield output(str(value) + suffix)
                else:
                    yield output(current)
            elif current in self.specials:
                if next not in self.words and not next_is_numeric:
                    # apply special handling
                    # only if the next word can be numeric
                    if value is not None:
                        yield output(value)
                    yield output(current)
                elif current == "and":
                    # ignore "and" after hundreds, thousands, etc.
                    if prev not in self.multipliers:
                        if value is not None:
                            yield output(value)
                        yield output(current)
                elif current == "double" or current == "triple":
                    if next in self.ones or next in self.zeros:
                        repeats = 2 if current == "double" else 3
                        ones = self.ones.get(next, 0)
                        value = str(value or "") + str(ones) * repeats
                        skip = True
                    else:
                        if value is not None:
                            yield output(value)
                        yield output(current)
                elif current == "point":
                    if next in self.decimals or (next is not None and next.isdecimal()):
                        value = str(value or "") + "."
                    else:
                        if value is not None:
                            yield output(value)
                        yield current
                else:
                    # should all have been covered at this point
                    raise ValueError(f"Unexpected token: {current}")
            else:
                # all should have been covered at this point
                raise ValueError(f"Unexpected token: {current}")

        if value is not None:
            yield output(value)

    @staticmethod
    def _remove_commas_between_digits(text: str) -> str:
        """Remove valid English thousands separators before number conversion.

        Args:
            text: Text containing comma-separated digits, optionally with a sign,
                currency symbol, decimal fraction, or suffix.

        Returns:
            Text with valid grouping commas removed. Malformed or ambiguous
            groups and composite numeric expressions are preserved.
        """

        def remove_grouping(match: re.Match[str]) -> str:
            expression = match.group()
            if re.fullmatch(
                rf"(?:[+\-−]?(?:{_CURRENCY_PATTERN}|¢)?|(?:{_CURRENCY_PATTERN}|¢)[+\-−]?)"
                rf"\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?(?:st|nd|rd|th|s)?(?:%|¢|{_CURRENCY_PATTERN})?",
                expression,
            ):
                return expression.replace(",", "")
            return expression

        return _NUMERIC_EXPRESSION_PATTERN.sub(remove_grouping, text)

    @staticmethod
    def _normalize_currency_spacing(text: str) -> str:
        """Join currency symbols to an adjacent numeric amount.

        Args:
            text: Text containing supported currency symbols or ISO codes.

        Returns:
            Text with spaces inside currency expressions removed. A symbol that
            precedes the next amount is not attached to the preceding amount.
        """
        text = re.sub(
            rf"(?<!\w)({_CURRENCY_PATTERN})[ \t\u00a0\u202f]+(?=[+\-−]?(?:\d|\.\d))",
            r"\1",
            text,
        )
        text = re.sub(
            rf"(?<=\d)[ \t\u00a0\u202f]+({_CURRENCY_PATTERN})(?!\w|[ \t]*[+\-−]?(?:\d|\.\d))",
            r"\1",
            text,
        )

        def canonical_units(match: re.Match[str]) -> str:
            token = match.group()
            scientific = _SCIENTIFIC_PATTERN.fullmatch(token)
            if scientific is not None:
                if (
                    EnglishWordToDigitsNumberNormalizer._scientific_parts(scientific)
                    is None
                ):
                    return token
            elif not _VALID_NUMERIC_LITERAL.fullmatch(token):
                return token
            token = re.sub(
                rf"^([+\-−]?)({_CURRENCY_PATTERN})(?=[+\-−]?(?:\d|\.\d))",
                lambda unit: unit.group(1) + _CURRENCY_ALIASES[unit.group(2).upper()],
                token,
            )
            return re.sub(
                rf"(?<=\d)({_CURRENCY_PATTERN})$",
                lambda unit: _CURRENCY_ALIASES[unit.group(1).upper()],
                token,
            )

        return _NUMERIC_EXPRESSION_PATTERN.sub(canonical_units, text)

    def _normalize_halves(self, text: str) -> str:
        """Expand supported mixed halves before specialized number parsing.

        Args:
            text: Lowercase English text containing possible "and a half" forms.

        Returns:
            Text with recognized mixed halves rewritten using "point five".
        """

        def replace_half(match: re.Match[str]) -> str:
            word = match.group(1)
            if word in self.decimals or word in self.multipliers:
                return word + " point five"
            return match.group()

        return re.sub(r"\b(\w+)\s+and\s+a\s+half\b", replace_half, text)

    def preprocess(self, s: str) -> str:
        """
        Preprocess a string to normalize patterns that could affect numeric interpretation.

        This method performs the following:

        - Replaces patterns like "<number> and a half" with "<number> point five"
          if the preceding word is a recognized number or multiplier.
        - Inserts spaces between number-letter boundaries (e.g., "20th" → "20 th")
          to improve tokenization.
        - Removes spaces between numbers and suffixes (e.g., "20 th" → "20th").

        Args:
            s (str): The raw input string.

        Returns:
            str: A preprocessed string suitable for further normalization.
        """
        s = self._remove_commas_between_digits(s)

        s = self._normalize_halves(s)

        # put a space at number/letter boundary
        s = re.sub(r"([a-z])([0-9])", r"\1 \2", s)
        s = re.sub(r"([0-9])([a-z])", r"\1 \2", s)

        # but remove spaces which could be a suffix
        s = re.sub(r"([0-9])\s+(st|nd|rd|th|s)\b", r"\1\2", s)

        return s

    def postprocess(self, s: str) -> str:
        """
        Postprocess the normalized string to refine currency and singular word forms.

        This method applies the following transformations:
            - Converts patterns like "$2 and ¢7" into "$2.07" (combining integer and cent parts).
            - Converts "$0.xx" into "¢xx" when appropriate (extracting cents).
            - Replaces standalone "1" or "1s" with "one" or "ones" for improved readability.

        Args:
            s (str): The normalized string to be postprocessed.

        Returns:
            str: A cleaned-up string with currency and linguistic adjustments.
        """

        s = self._normalize_currency_spacing(s)
        numeric_spans = tuple(self.numeric_expression_spans(s))

        def combine_cents(m: Match) -> str:
            if any(
                left < m.start() < right or left < m.end() < right
                for left, right in numeric_spans
            ):
                return m.group()
            try:
                sign, currency, major, minor = m.groups()
                if not major.isdecimal() or int(minor) >= 100:
                    return m.group()
                if (len(major) > 1 and int(major[0]) == 0) or (
                    len(minor) > 1 and int(minor[0]) == 0
                ):
                    return m.group()
                return f"{sign}{currency}{major}.{int(minor):02d}"
            except ValueError:
                return m.group()

        def extract_cents(match: re.Match[str]) -> str:
            amount = re.fullmatch(r"([+\-]?)\$0\.(\d{1,2})", match.group())
            if amount is None:
                return match.group()
            return amount.group(1) + "¢" + str(int(amount.group(2).ljust(2, "0")))

        def canonical_amount(match: re.Match[str]) -> str:
            token = match.group()
            amount = re.fullmatch(
                rf"(?P<sign>[+\-−]?)(?P<unit>{_CURRENCY_PATTERN})"
                rf"(?P<inner_sign>[+\-−]?)(?P<value>{_DECIMAL_NUMBER})"
                rf"|(?P<suffix_sign>[+\-−]?)(?P<suffix_value>{_DECIMAL_NUMBER})"
                rf"(?P<suffix_unit>{_CURRENCY_PATTERN})",
                token,
            )
            if amount is None:
                return token
            if amount.group("sign") and amount.group("inner_sign"):
                return token
            sign = (
                amount.group("sign")
                or amount.group("inner_sign")
                or amount.group("suffix_sign")
                or ""
            )
            sign = sign.replace("−", "-")
            unit = _CURRENCY_ALIASES[
                (amount.group("unit") or amount.group("suffix_unit")).upper()
            ]
            value = amount.group("value") or amount.group("suffix_value")
            integer_part = value.partition(".")[0]
            if len(integer_part) > 1 and int(integer_part[0]) == 0:
                return token
            value = self._ascii_decimal_digits(value)
            if "." in value and unit in _CURRENCY_MINOR_UNITS:
                integer, fraction = value.split(".")
                integer = integer or "0"
                if len(fraction) <= 2:
                    value = integer
                    if int(fraction):
                        value += "." + fraction.ljust(2, "0")
            return sign + unit + value

        # apply currency postprocessing; "$2 and ¢7" -> "$2.07"
        cent_currencies = "|".join(
            re.escape(symbol)
            for symbol, units in _CURRENCY_MINOR_UNITS.items()
            if units == ("cent", "cents")
        )
        s = re.sub(
            rf"(?<!\w)([+\-]?)({cent_currencies})(\d+(?:\.\d+)?) (?:and )?¢(\d+)\b",
            combine_cents,
            s,
        )
        s = _NUMERIC_EXPRESSION_PATTERN.sub(canonical_amount, s)
        s = _NUMERIC_EXPRESSION_PATTERN.sub(extract_cents, s)

        # write "one(s)" instead of "1(s)", just for the readability
        s = _NUMERIC_EXPRESSION_PATTERN.sub(
            lambda match: (
                "one" + match.group()[1:]
                if match.group() in {"1", "1s"}
                else match.group()
            ),
            s,
        )
        return self._normalize_currency_spacing(s)

    def _number_phrase_pattern(
        self, ordinals: bool = False, *, hyphenated_cardinals: bool = False
    ) -> str:
        """Build a bounded vocabulary pattern for supported number phrases.

        Args:
            ordinals: Include ordinal words and numeric ordinal suffixes.
            hyphenated_cardinals: Recognize tens-unit cardinal compounds without
                rewriting the source text before successful validation.

        Returns:
            Regex matching a sequence of numeric tokens, without other words.
        """
        words = (
            self.zeros | self.ones.keys() | self.tens.keys() | self.multipliers.keys()
        )
        if ordinals:
            words |= self.ones_ordinal.keys() | self.tens_ordinal.keys()
            words |= self.multipliers_ordinal.keys()
        suffix = r"(?:st|nd|rd|th)?" if ordinals else ""
        hyphenated = ""
        if hyphenated_cardinals:
            units = "|".join(word for word, value in self.ones.items() if value < 10)
            hyphenated = rf"(?:{'|'.join(self.tens)})[-‐‑](?:{units})|"
        atom = (
            r"(?:"
            + hyphenated
            + "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))
            + rf"|[+\-−]?{_DECIMAL_NUMBER}{suffix})"
        )
        sign = r"(?:(?:minus|negative|plus|positive)[ \t]+)?"
        after_scale = (
            "(?:" + "|".join(rf"(?<={word})" for word in self.multipliers) + ")"
        )
        separator = rf"(?:{after_scale}[ \t]+and[ \t]+|[ \t]+point[ \t]+|[ \t]+)"
        return rf"{sign}{atom}(?:{separator}{atom})*"

    @staticmethod
    def _ordinal_suffix(value: int) -> str:
        """Return an English ordinal suffix, including the teen exception.

        Args:
            value: Nonnegative integer magnitude.

        Returns:
            The suffix st, nd, rd, or th.
        """
        return (
            "th"
            if 10 <= value % 100 <= 20
            else {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")
        )

    def _normalize_scientific_words(self, text: str) -> str:
        """Render supported spoken scientific expressions as mantissa-e-exponent.

        Args:
            text: Lowercase English text, before ordinary number conversion.

        Returns:
            Text with explicit scientific phrases converted without evaluating
            powers or rounding mantissas. Unsupported phrases remain unchanged.
        """
        if not re.search(r"\b(?:times|multiplied)\b", text):
            return text
        pattern = (
            rf"(?<!\w)(?:(?:(?P<currency_sign>minus|negative|plus|positive)[ \t]+)?"
            rf"(?P<prefix>{_CURRENCY_PATTERN}))?"
            rf"(?P<mantissa>{self._number_phrase_pattern()})[ \t]+"
            r"(?:times|multiplied[ \t]+by)[ \t]+ten[ \t]+to[ \t]+"
            r"(?:the[ \t]+)?(?:power[ \t]+of[ \t]+)?"
            rf"(?P<exponent>{self._number_phrase_pattern(ordinals=True)})(?!\w)"
        )

        units = "|".join(
            re.escape(name)
            for name in sorted(_CURRENCY_WORD_ALIASES, key=len, reverse=True)
        )
        pattern += rf"(?:[ \t]+(?P<unit>percent|{units})(?!\w))?"

        def convert(match: re.Match[str]) -> str:
            mantissa = self._normalize_numbers(match.group("mantissa"))
            exponent = self._normalize_numbers(match.group("exponent"))
            mantissa = "1" if mantissa == "one" else mantissa
            exponent = "1" if exponent == "one" else exponent
            ordinal = re.fullmatch(r"([+\-]?)(\d{1,12})(st|nd|rd|th)", exponent)
            if ordinal:
                if ordinal.group(3) != self._ordinal_suffix(int(ordinal.group(2))):
                    return match.group()
                exponent = ordinal.group(1) + ordinal.group(2)
            if not re.fullmatch(rf"[+\-]?{_DECIMAL_NUMBER}", mantissa):
                return match.group()
            if not re.fullmatch(r"[+\-]?\d{1,12}", exponent):
                return match.group()
            result = mantissa.lstrip("+-") + "e" + str(int(exponent))
            sign = mantissa[:1] if mantissa[:1] in {"-", "+"} else ""
            currency_sign = match.group("currency_sign")
            if currency_sign:
                if sign:
                    return match.group()
                sign = "-" if currency_sign in {"minus", "negative"} else "+"
            unit = match.group("unit")
            prefix = match.group("prefix")
            prefix = _CURRENCY_ALIASES[prefix.upper()] if prefix else ""
            if (
                prefix
                and unit
                and (unit == "percent" or _CURRENCY_WORD_ALIASES[unit] != prefix)
            ):
                return match.group()
            if unit == "percent":
                result += "%"
            elif unit:
                result = _CURRENCY_WORD_ALIASES[unit] + result
            elif prefix:
                result = prefix + result
            return sign + result

        return re.sub(pattern, convert, text)

    @staticmethod
    def _scientific_parts(match: re.Match[str]) -> tuple[str, str, str] | None:
        """Extract a scientific mantissa, exponent, and optional currency or percent.

        Args:
            match: A complete match of the scientific-expression pattern.

        Returns:
            Signed mantissa, signed exponent, and canonical unit prefix or
            percent suffix, or None for conflicting units or repeated signs.
        """
        sign = match.group("sign")
        mantissa = match.group("mantissa")
        prefix = match.group("currency_prefix") or ""
        suffix = match.group("currency_suffix") or ""
        if (sign and mantissa[:1] in {"+", "-", "−"}) or (prefix and suffix):
            return None
        unit = prefix or suffix
        if unit and unit != "%":
            unit = _CURRENCY_ALIASES[unit.upper()]
        return (
            (sign + mantissa).replace("−", "-"),
            match.group("exponent").replace("−", "-"),
            unit,
        )

    def _normalize_currency_words(self, text: str) -> str:
        """Convert major-unit names and supported matching minor-unit phrases.

        Args:
            text: Lowercase English text before word-level number conversion.

        Returns:
            Text with unambiguous currency phrases rendered using canonical
            symbols or ISO codes. Integer major units and 0–99 minor units
            are formatted as decimals; separate amounts are not summed.
            Unsupported minor-unit phrases are normalized independently.
        """
        if not _CURRENCY_WORD_PATTERN.search(text):
            return text
        numeric_spans = tuple(self.numeric_expression_spans(text))
        aliases = _CURRENCY_WORD_ALIASES
        units = "|".join(
            re.escape(name) for name in sorted(aliases, key=len, reverse=True)
        )
        number = self._number_phrase_pattern()
        pattern = rf"(?<!\w)(?P<major>{number})[ \t]+(?P<unit>{units})(?!\w)"
        minor_units = "|".join(
            sorted(
                {name for pair in _CURRENCY_MINOR_UNITS.values() for name in pair},
                key=len,
                reverse=True,
            )
        )
        pattern += (
            rf"(?:[ \t]+(?:and[ \t]+)?(?P<minor>{number})"
            rf"[ \t]+(?P<minor_unit>{minor_units})(?!\w))?"
        )

        def convert(match: re.Match[str]) -> str:
            if any(left < match.start() < right for left, right in numeric_spans):
                # Do not reinterpret the digits inside an existing amount:
                # "$12 dollars" must not become "$$12".
                return match.group()
            symbol = aliases[match.group("unit")]
            major = self._normalize_numbers(match.group("major"))
            major = "1" if major == "one" else major
            if not re.fullmatch(rf"[+\-]?{_DECIMAL_NUMBER}", major):
                return match.group()
            minor = match.group("minor")
            if minor is not None:
                sign = major[:1] if major[:1] in {"-", "+"} else ""
                separate = (
                    sign
                    + symbol
                    + major.lstrip("+-")
                    + text[match.end("unit") : match.end()]
                )
                if match.group("minor_unit") not in _CURRENCY_MINOR_UNITS.get(
                    symbol, ()
                ):
                    return separate
                minor = self._normalize_numbers(minor)
                minor = "1" if minor == "one" else minor
                if not re.fullmatch(r"\d+", minor):
                    return separate
                if len(minor) > 1 and int(minor[0]) == 0:
                    return separate
                if not major.lstrip("+-").isdecimal() or int(minor) >= 100:
                    return separate
                major += f".{int(minor):02d}"
            # Keep a leading minus before the currency prefix.
            sign = major[:1] if major[:1] in {"-", "+"} else ""
            return sign + symbol + major.lstrip("+-")

        text = re.sub(pattern, convert, text)
        numeric_spans = tuple(self.numeric_expression_spans(text))

        # Standalone pence has an unambiguous currency; generic cents does not.
        def convert_pence(match: re.Match[str]) -> str:
            if any(left < match.start() < right for left, right in numeric_spans):
                return match.group()
            value = self._normalize_numbers(match.group(1))
            value = "1" if value == "one" else value
            if not re.fullmatch(r"[+\-]?\d+", value):
                return match.group()
            sign = value[:1] if value[:1] in {"-", "+"} else ""
            digits = value.lstrip("+-")
            if len(digits) > 1 and int(digits[0]) == 0:
                return match.group()
            try:
                whole, pence = divmod(int(digits), 100)
            except ValueError:
                return match.group()
            return f"{sign}£{whole}" + (f".{pence:02d}" if pence else "")

        return re.sub(
            rf"(?<!\w)({number})[ \t]+(?:penny|pence)(?!\w)", convert_pence, text
        )

    @staticmethod
    def _normalize_magnitude_spacing(text: str) -> str:
        """Normalize magnitude spacing and currency placement without splitting decimals.

        Args:
            text: Text possibly containing forms such as "$1.5million".

        Returns:
            Text with a separated magnitude and any suffix currency placed
            before its coefficient. Numeric fragments inside malformed
            expressions and conflicting units are unchanged.
        """
        spans = tuple(
            EnglishWordToDigitsNumberNormalizer.numeric_expression_spans(text)
        )
        amount = (
            rf"(?:(?:[+\-−]?(?:{_CURRENCY_PATTERN})?|{_CURRENCY_PATTERN}[+\-−]){_DECIMAL_NUMBER}"
            rf"|[+\-−]?{_DECIMAL_NUMBER}{_CURRENCY_PATTERN})"
        )
        pattern = (
            rf"(?<![\w.,])(?P<amount>{amount})[ \t]*(?P<scale>{_MAGNITUDE_PATTERN})"
            rf"(?:[ \t]*(?P<unit>{_CURRENCY_PATTERN}))?(?!\w)"
        )

        def separate(match: re.Match[str]) -> str:
            if any(
                left < match.start() < right or left < match.end() < right
                for left, right in spans
            ):
                return match.group()
            amount = match.group("amount")
            unit = match.group("unit")
            existing_unit = re.search(_CURRENCY_PATTERN, amount)
            if unit and existing_unit:
                return match.group()
            if existing_unit and existing_unit.end() == len(amount):
                unit = existing_unit.group()
                amount = amount[: existing_unit.start()]
            if unit:
                sign = amount[:1] if amount[:1] in {"+", "-", "−"} else ""
                amount = sign + _CURRENCY_ALIASES[unit.upper()] + amount.lstrip("+-−")
            return amount + " " + match.group("scale").lower()

        return re.sub(pattern, separate, text)

    def __call__(self, s: str) -> str:
        """
        Normalize a string containing spelled-out English numbers into numeric form.

        This is the main entry point for using the normalizer. It applies:
            1. Preprocessing (e.g., handling "and a half", spacing around suffixes)
            2. Word-level normalization via `process_words`
            3. Postprocessing (e.g., combining "$2 and ¢7" into "$2.07", replacing "1" with "one")

        Args:
            s (str): The raw input string to normalize.

        Returns:
            str: The fully normalized string with numbers in standard Arabic format.
        """
        # Keep unsupported numeric envelopes intact before recognizing words.
        # This also prevents interpreting the final component of a date or
        # malformed amount as a separate currency quantity.
        s = self._normalize_currency_spacing(s)
        s = self._remove_commas_between_digits(s)
        s = self._normalize_magnitude_spacing(s)
        s, protected_ambiguous = self._protect_ambiguous_currency_words(s)
        invalid = []
        for match in _NUMERIC_EXPRESSION_PATTERN.finditer(s):
            token = match.group()
            structured_kind = _structured_numeric_kind(token)
            if structured_kind is not None:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_word_to_digits",
                    f"unsupported_{structured_kind}",
                    token,
                    None,
                    reason=f"{structured_kind.title()} expressions are preserved atomically because no explicit {structured_kind} reading convention is configured.",
                )
                invalid.append(match)
                continue
            scientific = _SCIENTIFIC_PATTERN.fullmatch(token)
            if scientific is not None:
                if self._scientific_parts(scientific) is not None:
                    continue
            elif _VALID_NUMERIC_LITERAL.fullmatch(token):
                continue
            invalid.append(match)
            record_event(
                "unsupported_numeric_expression_preserved",
                "english_word_to_digits",
                "unsupported_numeric_envelope",
                token,
                None,
                reason="The numeric expression failed the normalizer's supported-literal validation.",
            )
        if invalid:
            pieces = []
            start = 0
            for match in invalid:
                pieces.extend((self(s[start : match.start()]), match.group()))
                start = match.end()
            pieces.append(self(s[start:]))
            result = "".join(pieces)
            for marker, original in protected_ambiguous.items():
                result = result.replace(marker, original)
            return result
        s = self._normalize_currency_spacing(s)
        unit_words = [word for word, value in self.ones.items() if value < 10]
        unit_words += [
            word for word, (value, _) in self.ones_ordinal.items() if 0 < value < 10
        ]
        s = re.sub(
            rf"\b({'|'.join(self.tens)})[-‐‑]({'|'.join(unit_words)})\b",
            r"\1 \2",
            s,
        )
        s = self._normalize_halves(s)
        s = self._normalize_scientific_words(s)
        s = self._normalize_currency_words(s)
        s = self._map_number_phrases(s, self._normalize_numbers)
        for marker, original in protected_ambiguous.items():
            s = s.replace(marker, original)
        return s

    def _normalize_numbers(self, s: str) -> str:
        """Convert a phrase without surrounding punctuation boundaries.

        Args:
            s: Phrase containing spoken numbers and numeric expressions.

        Returns:
            Phrase with supported numbers converted to digits.
        """
        scientific = _SCIENTIFIC_PATTERN.fullmatch(s)
        if scientific:
            parts = self._scientific_parts(scientific)
            if parts is None:
                return s
            mantissa, exponent, unit = parts
            integer_part = mantissa.lstrip("+-").partition(".")[0]
            if len(integer_part) > 1 and int(integer_part[0]) == 0:
                return s
            mantissa = self._ascii_decimal_digits(mantissa)
            if len(exponent.lstrip("+-")) > 12:
                return s
            sign = mantissa[:1] if mantissa[:1] in {"-", "+"} else ""
            result = mantissa.lstrip("+-") + "e" + str(int(exponent))
            return sign + (result + "%" if unit == "%" else unit + result)
        if (
            _SCIENTIFIC_CANDIDATE_PATTERN.fullmatch(s)
            and _structured_numeric_kind(s) is None
        ):
            return s
        if (
            _NUMERIC_EXPRESSION_PATTERN.fullmatch(s)
            and re.search(r"[ \u00a0]\d", s)
            and (
                not _SCIENTIFIC_CANDIDATE_PATTERN.fullmatch(s)
                or _structured_numeric_kind(s) is not None
            )
        ):
            structured_kind = _structured_numeric_kind(s)
            if structured_kind is not None:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    f"unsupported_{structured_kind}",
                    s,
                    None,
                    reason=f"{structured_kind.title()} expressions are preserved atomically because no explicit {structured_kind} reading convention is configured.",
                )
            return s
        s = self.preprocess(s)
        s = " ".join(word for word in self.process_words(s.split()) if word is not None)
        s = self.postprocess(s)

        return s


class EnglishWordToDigitsNumberNormalizer(
    _EnglishNumberNormalizerCommonMixin, WordToDigitsNumberNormalizer
):
    """Convert English number words and supported numeric expressions to digits.

    ``currency_ambiguity_policy='conservative'`` preserves number phrases
    followed by mass contexts such as ``two pounds of flour``. The legacy
    policy retains the historical currency interpretation.
    """

    def __init__(self, currency_ambiguity_policy: str = "legacy") -> None:
        super().__init__()
        if currency_ambiguity_policy not in {"legacy", "conservative"}:
            raise ValueError(
                "currency_ambiguity_policy must be 'legacy' or 'conservative'"
            )
        self.currency_ambiguity_policy = currency_ambiguity_policy

    def _protect_ambiguous_currency_words(
        self, text: str
    ) -> tuple[str, dict[str, str]]:
        """Keep ambiguous currency/mass expressions intact in conservative mode."""
        if self.currency_ambiguity_policy != "conservative":
            return text, {}
        phrase = self._number_phrase_pattern()
        mass_units = r"pounds?|ounces?|stones?|tons?"
        pattern = re.compile(
            rf"(?<!\w)(?P<expression>{phrase}[ \t]+{mass_units})(?!\w)",
            flags=re.IGNORECASE,
        )
        protected: dict[str, str] = {}
        marker_codepoint = 0xF1000

        def replace(match: re.Match[str]) -> str:
            nonlocal marker_codepoint
            while chr(marker_codepoint) in text:
                marker_codepoint += 1
            marker = chr(marker_codepoint)
            marker_codepoint += 1
            original = match.group("expression")
            protected[marker] = original
            record_event(
                "ambiguous_expression_preserved",
                "english_word_to_digits",
                "currency_or_mass_context",
                original,
                original,
                reason="A spoken unit word without an explicit currency marker is ambiguous between money and quantity.",
            )
            return marker

        return pattern.sub(replace, text), protected

    def canonicalize_number_words(self, text: str) -> str:
        """Render recognized English cardinal phrases in one canonical form.

        This opt-in helper recognizes the same supported phrase vocabulary as
        the forward converter, parses each phrase to a numeric value, and
        renders that value with the reverse converter. It handles conjunction
        and hyphen variants plus ``zero``/``oh`` forms in recognized sequences.
        It leaves unrecognized surrounding words and unsupported values intact.

        Args:
            text: Text containing possible cardinal number phrases.

        Returns:
            Text with successfully parsed cardinals rendered canonically.
            Unsupported hyphenated values and ordinal compounds retain their
            source spelling. Numeric words are recognized without case sensitivity.
        """
        pattern = regex.compile(
            rf"(?<![\w\-‐‑])(?P<phrase>{self._number_phrase_pattern(hyphenated_cardinals=True)})(?![\w\-‐‑])",
            flags=regex.IGNORECASE,
        )
        reverse = EnglishDigitsToWordsNumberNormalizer()

        def canonicalize(match: re.Match[str]) -> str:
            phrase = match.group("phrase")
            if not re.search(r"[A-Za-z]", phrase):
                return phrase
            numeric = self._normalize_numbers(
                re.sub(r"(?<=[A-Za-z])[-‐‑](?=[A-Za-z])", " ", phrase.lower())
            )
            if not _VALID_NUMERIC_LITERAL.fullmatch(numeric):
                return phrase
            canonical = reverse._normalize_numbers(numeric)
            if re.search(r"\d", canonical):
                return phrase
            if canonical != phrase:
                record_event(
                    "numeric_words_canonicalized",
                    "english_number_words",
                    "equivalent_cardinal_expression",
                    phrase,
                    canonical,
                    reason="A recognized English number phrase was parsed and rendered canonically.",
                )
            return canonical

        return pattern.sub(canonicalize, text)


class EnglishDigitsToWordsNumberNormalizer(
    _EnglishNumberNormalizerCommonMixin, DigitsToWordsNumberNormalizer
):
    """
    A reverse number normalizer that approximates the inverse of EnglishWordToDigitsNumberNormalizer.

    Converts Arabic numerals (e.g., '365') back into spelled-out English forms (e.g., 'three hundred sixty five').
    This is useful for comparing Whisper's output to ASRs that cannot produce numerals directly.

    Motivation:
        Whisper outputs rich numeric expressions like "$20" or "50%", which many ASRs cannot generate.
        This class converts Whisper's output back into spoken-word forms to ensure fair comparison.

    Examples:
        - "365" -> "three hundred sixty five"
        - "$20" -> "twenty dollars"
        - "€20" -> "twenty euros"
        - "£1" -> "one pound"
        - "50%" -> "fifty percent"
        - "12th" -> "twelfth"
        - "21st" -> "twenty first"
        - "123rd" -> "one hundred twenty third"
        - "1000th" -> "one thousandth"
        - "12s" -> "twelves"
        - "90th" -> "ninetieth"
        - "90s" -> "nineties"
        - "70 000" -> "seventy thousand" (special case)

    Caveats:
        - Expands unsigned integer tokens through 999,999,999,999 using English
          short-scale thousand, million, and billion groups, with a legacy
          exception for groups such as "70 000". Other grouped digit forms and
          leading-zero sequences are preserved.
        - Expands unsigned decimals with a supported integer part using "point"
          followed by individual digits, retaining fractional trailing zeros.
        - Dollar and euro amounts with one or two fractional digits use cents;
          pound amounts use pence. Higher precision uses "point" without rounding.
        - Expands negative cardinals, decimals, percentages, and supported
          currencies using "minus" for either ASCII or Unicode minus signs.
          A currency symbol may precede or follow the minus sign.
        - Expands correctly suffixed ordinals through 999,999,999,999 and
          lookup-table decades. Leading-zero and malformed ordinal forms,
          explicit plus signs, and other currencies are unsupported.
          Unsupported values retain their currency and percentage notation;
          leading-zero integer parts are preserved in either direction.
        - Scientific notation (e/E or mantissa × 10^exponent) uses "times ten
          to the power of" without evaluating the power. Mantissas and exponents
          must be within supported ranges. Explicit plus signs are supported
          inside scientific expressions, but not standalone positive numbers.
        - Supported currencies are listed in the module's currency tables.
          Plain $ retains dollar semantics and ¥ denotes yen; explicit ISO
          codes distinguish other dollar currencies and Chinese yuan.
        - Exact 100 and 1000 include "one", including inside decimals and
          scientific notation. Unknown currency symbols and malformed numeric
          tokens are preserved rather than partially verbalized.
        - ``measurement_mode='verbalize'`` supports numeric quantities in
          mg, kg, m, km, °C, and °F, using US ``meter`` spelling. The unit
          names follow NIST SI references. Leading-point decimals and Unicode
          minus signs are supported. Malformed grouped values and division-unit
          constructions are preserved as complete quantities.
        - ``range_mode='to'`` interprets supported dash-separated endpoints
          as a range and says ``to``. The default preserves dashes, including
          expressions that could instead be subtraction.
        - ``date_order`` accepts YMD, MDY, or DMY input with four-digit years.
          It validates Gregorian dates and renders values from 1000 through
          2099 in the configured order. For example, YMD ``2024-02-29`` becomes
          ``twenty twenty four February twenty ninth``. The default preserves
          numeric dates.
        - ``time_mode`` supports valid HH:MM values, optional AM/PM suffixes,
          and explicit 12-hour or 24-hour readings. Seconds and time zones are
          preserved. For example, 24-hour ``12:30`` becomes ``twelve thirty``;
          ``00:05`` becomes ``zero oh five``.
        - ``fraction_mode='common'`` reads simple fractions with denominators
          1, 2, 3, 4, 5, 8, 10, and 16. Other denominators, mixed fractions,
          zero-padded fields, unsupported numerator magnitudes, and zero
          denominators are preserved. ``3/4`` becomes ``three
          quarters``.
        - ``year_mode='contextual'`` uses year pronunciation for values in
          explicit cues such as ``in 2024``; other four-digit values retain
          cardinal reading. Supported year readings are 1000–2099.
        - ``digit_sequence_mode='digits'`` reads isolated integer tokens one
          digit at a time and retains leading zeros. It does not infer that a
          number is a telephone number or identifier. For example, ``0012``
          becomes ``zero zero one two``. Unicode decimal digits are accepted;
          digits inside a larger numeric candidate are never read separately.

    Attributes:
        int_to_ones (dict[int, str]):
            Mapping from integer values (1–19) to their spelled-out word forms.
        int_to_tens (dict[int, str]):
            Mapping from tens values (20, 30, ..., 90) to their word forms.
        str_to_ones_suffixed (dict[str, str]):
            Mapping from numeric strings with suffixes (e.g., '12th', '12s') to their spoken equivalents.
        str_to_tens_suffixed (dict[str, str]):
            Mapping from suffixed tens (e.g., '90s', '90th') to spelled-out versions like 'nineties', 'ninetieth'.
        measurement_mode (str): Whether supported measurement units are spoken.
        range_mode (str): Whether numeric ranges are preserved or read with ``to``.
        date_order (str or None): Explicit input date order.
        time_mode (str): Explicit 12-hour or 24-hour time convention.
        fraction_mode (str): Whether supported simple fractions are spoken.
        year_mode (str): Whether contextual years receive year pronunciation.
        digit_sequence_mode (str): Cardinal or digit-by-digit integer reading.
        lowercase_generated_units (bool): Lowercase generated month and
            measurement names when requested by the text normalizer.
    """

    def __init__(
        self,
        measurement_mode: str = "preserve",
        range_mode: str = "preserve",
        date_order: str | None = None,
        time_mode: str = "preserve",
        fraction_mode: str = "preserve",
        year_mode: str = "preserve",
        digit_sequence_mode: str = "cardinal",
        lowercase_generated_units: bool = False,
    ) -> None:
        """Initialize explicit policies for structured English numeric forms.

        Args:
            measurement_mode: ``preserve`` or ``verbalize`` supported units.
            range_mode: ``preserve`` or ``to`` for dash-separated ranges.
            date_order: ``YMD``, ``MDY``, ``DMY``, or ``None``.
            time_mode: ``preserve``, ``12_hour``, or ``24_hour``.
            fraction_mode: ``preserve`` or ``common``.
            year_mode: ``preserve`` or ``contextual``.
            digit_sequence_mode: ``cardinal`` or ``digits``.
            lowercase_generated_units: Lowercase month and measurement names.
        """
        super().__init__()
        choices = {
            "measurement_mode": (measurement_mode, {"preserve", "verbalize"}),
            "range_mode": (range_mode, {"preserve", "to"}),
            "date_order": (date_order, {None, "YMD", "MDY", "DMY"}),
            "time_mode": (time_mode, {"preserve", "12_hour", "24_hour"}),
            "fraction_mode": (fraction_mode, {"preserve", "common"}),
            "year_mode": (year_mode, {"preserve", "contextual"}),
            "digit_sequence_mode": (digit_sequence_mode, {"cardinal", "digits"}),
            "lowercase_generated_units": (lowercase_generated_units, {True, False}),
        }
        for name, (value, valid) in choices.items():
            if value not in valid:
                raise ValueError(f"{name} must be one of {sorted(map(str, valid))}")
        self.measurement_mode = measurement_mode
        self.range_mode = range_mode
        self.date_order = date_order
        self.time_mode = time_mode
        self.fraction_mode = fraction_mode
        self.year_mode = year_mode
        self.digit_sequence_mode = digit_sequence_mode
        self.lowercase_generated_units = lowercase_generated_units
        # Reverse dictionaries
        self.int_to_ones = {v: k for k, v in self.ones.items()}
        self.int_to_tens = {v: k for k, v in self.tens.items()}

        # 11th -> eleventh etc.
        self.str_to_ones_suffixed = {
            str(n) + s: k for k, (n, s) in self.ones_suffixed.items()
        }
        # 20s -> twenties etc.
        self.str_to_tens_suffixed = {
            str(n) + s: k for k, (n, s) in self.tens_suffixed.items()
        }

    def _verbalize_scaled_currencies(self, text: str) -> str:
        """Keep a currency unit attached to its complete scaled quantity.

        Args:
            text: Text with currency aliases and grouping commas normalized.

        Returns:
            Verbalized text, including forms such as "$1.5 million" and
            "1.5 million GBP". Unsupported scaled amounts remain complete,
            instead of verbalizing only their coefficient's currency unit.
        """
        if self.measurement_mode == "verbalize":
            text = self._verbalize_measurements(text)
        scales = "|".join(sorted(self.multipliers, key=len, reverse=True))
        names = "|".join(
            re.escape(name)
            for name in sorted(_CURRENCY_WORD_ALIASES, key=len, reverse=True)
        )
        unit_pattern = rf"(?:{_CURRENCY_PATTERN}|{names})"
        leading_amount = (
            rf"(?:[+\-−]?{_CURRENCY_PATTERN}[+\-−]?{_DECIMAL_NUMBER}"
            rf"|[+\-−]?{_DECIMAL_NUMBER}{_CURRENCY_PATTERN})"
        )
        pattern = re.compile(
            rf"(?<!\w)(?:(?P<leading>{leading_amount})[ \t]*"
            rf"(?P<leading_scale>{scales})"
            rf"(?:[ \t]*(?P<trailing_unit>{unit_pattern}))?"
            rf"|(?P<value>[+\-−]?{_DECIMAL_NUMBER})[ \t]*"
            rf"(?P<scale>{scales})[ \t]*(?P<unit>{unit_pattern}))(?!\w)",
            flags=re.IGNORECASE,
        )
        numeric_spans = tuple(self.numeric_expression_spans(text))

        def unit_symbol(unit: str) -> str:
            return (
                _CURRENCY_ALIASES.get(unit.upper())
                or _CURRENCY_WORD_ALIASES[unit.lower()]
            )

        def scaled_literal(match: re.Match[str]) -> str | None:
            leading = match.group("leading")
            if leading:
                if not _VALID_NUMERIC_LITERAL.fullmatch(leading):
                    return None
                unit = re.search(_CURRENCY_PATTERN, leading)
                assert unit is not None
                symbol = unit_symbol(unit.group())
                value = leading[: unit.start()] + leading[unit.end() :]
                scale = match.group("leading_scale").lower()
                trailing = match.group("trailing_unit")
                if trailing and unit_symbol(trailing) != symbol:
                    return None
            else:
                value = match.group("value")
                symbol = unit_symbol(match.group("unit"))
                scale = match.group("scale").lower()
            sign = value[:1] if value[:1] in {"-", "−", "+"} else ""
            # Standalone explicit plus signs remain unsupported in reverse.
            if sign == "+":
                return None
            integer, _, fraction = value.lstrip("+-−").partition(".")
            integer = integer or "0"
            if len(integer) > 1 and int(integer[0]) == 0:
                return None
            # Every English magnitude in the table is a power of ten. Shift
            # the decimal string directly; no floats or rounding are involved.
            places = len(str(self.multipliers[scale])) - 1
            digits = "".join(str(int(digit)) for digit in integer + fraction)
            if places >= len(fraction):
                whole = (digits + "0" * (places - len(fraction))).lstrip("0") or "0"
                tail = ""
            else:
                cut = len(integer) + places
                whole = digits[:cut].lstrip("0") or "0"
                tail = digits[cut:]
            if len(whole) > 12 or int(whole) > _MAX_REVERSE_INTEGER:
                return None
            value = whole + ("." + tail if tail else "")
            return ("-" if sign else "") + symbol + value

        pieces = []
        start = 0

        def verbalize_segment(segment: str) -> str:
            segment = self._normalize_magnitude_spacing(segment)
            return self._map_number_phrases(segment, self._normalize_numbers)

        for match in pattern.finditer(text):
            if any(
                left < match.start() < right or left < match.end() < right
                for left, right in numeric_spans
            ):
                continue
            pieces.append(verbalize_segment(text[start : match.start()]))
            literal = scaled_literal(match)
            pieces.append(
                match.group() if literal is None else self._normalize_numbers(literal)
            )
            start = match.end()
        pieces.append(verbalize_segment(text[start:]))
        return "".join(pieces)

    def _verbalize_measurements(self, text: str) -> str:
        """Verbalize the explicitly supported English unit abbreviations.

        Supported forms are decimal or signed numeric values followed by
        ``mg``, ``kg``, ``m``, ``km``, ``°C``, or ``°F``, attached or
        separated by horizontal whitespace. Unit symbols are case-sensitive
        except that Celsius/Fahrenheit suffix letters may be uppercase or
        lowercase after text-level case folding. Output uses US ``meter``
        spelling. Other units remain untouched. Unit names
        follow the NIST Guide to the SI:
        https://www.nist.gov/pml/special-publication-811
        """
        pattern = re.compile(
            rf"(?<![\w£$€¥₹₽¢])(?P<amount>[+\-−]?(?:\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|{_DECIMAL_NUMBER}))[ \t]*"
            rf"(?P<unit>°[cCfF]|mg|kg|km|m)(?!\w)"
        )

        def render(match: re.Match[str]) -> str:
            amount = self._remove_commas_between_digits(match.group("amount"))
            unit = match.group("unit")
            canonical_unit = "°" + unit[-1].upper() if unit.startswith("°") else unit
            words = self._normalize_numbers(amount)
            if re.search(r"\d", words):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    "unsupported_measurement",
                    match.group(),
                    None,
                    reason="The measurement value is outside the supported number range.",
                )
                return match.group()
            try:
                singular = abs(Fraction(amount.replace("−", "-"))) == 1
            except (ValueError, ZeroDivisionError):
                return match.group()
            singular_unit, plural_unit = _MEASUREMENT_UNITS[canonical_unit]
            unit_words = singular_unit if singular else plural_unit
            if self.lowercase_generated_units:
                unit_words = unit_words.lower()
            record_event(
                "numeric_expression_normalized",
                "english_digits_to_words",
                "measurement_quantity",
                match.group(),
                words + " " + unit_words,
                reason="Converted a supported numeric quantity and unit.",
            )
            return words + " " + unit_words

        return self._map_structured_numeric_candidates(
            text, "measurement", pattern, render
        )

    @staticmethod
    def _report_preserved_measurements(text: str) -> None:
        """Report complete recognized quantities when measurement reading is off."""
        for match in _NUMERIC_EXPRESSION_PATTERN.finditer(text):
            if _structured_numeric_kind(match.group()) != "measurement":
                continue
            record_event(
                "unsupported_numeric_expression_preserved",
                "english_digits_to_words",
                "measurement_mode_required",
                match.group(),
                None,
                reason="A numeric quantity with a supported unit was preserved because measurement reading is disabled.",
            )

    def __call__(self, s: str) -> str:
        """
        Converts numeric expressions in a string back to their approximate spelled-out equivalents.

        Rewrites:
            - Currency symbols (e.g., "$20" → "twenty dollars")
            - Percent signs (e.g., "50%" → "fifty percent")
            - Ordinal suffixes (e.g., "12th" → "twelfth")
            - Plurals (e.g., "20s" → "twenties")

        Args:
            s (str): A string containing numeric expressions.

        Returns:
            str: The normalized string with numerals converted back to words.
        """
        s = self._normalize_currency_spacing(s)
        s = self._remove_commas_between_digits(s)
        for match in _NUMERIC_EXPRESSION_PATTERN.finditer(s):
            if re.search(r"-[A-Za-z][\w-]*$", match.group()):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    "malformed_numeric_identifier",
                    match.group(),
                    None,
                    reason="A numeric token with an unsupported attached hyphenated suffix was preserved atomically.",
                )
        if self.measurement_mode == "preserve":
            self._report_preserved_measurements(s)
        s = self._normalize_dates(s)
        s = self._normalize_times(s)
        s = self._normalize_fractions(s)
        s = self._normalize_ranges(s)
        s = self._normalize_years(s)
        s = self._normalize_digit_sequences(s)
        return self._verbalize_scaled_currencies(s)

    def _integer_words(self, value: int) -> str:
        """Render an already validated integer cardinal."""
        return self._normalize_numbers(str(value))

    def _year_words(self, year: int) -> str:
        """Render a year using the documented English year convention."""
        if 1000 <= year <= 1999:
            if year < 1100:
                return self._integer_words(year)
            century, remainder = divmod(year, 100)
            if remainder == 0:
                return self._integer_words(century) + " hundred"
            if remainder < 10:
                return (
                    self._integer_words(century)
                    + " oh "
                    + self._integer_words(remainder)
                )
            return self._integer_words(century) + " " + self._integer_words(remainder)
        if year == 2000:
            return "two thousand"
        if 2001 <= year <= 2009:
            return "two thousand " + self._integer_words(year - 2000)
        if 2010 <= year <= 2099:
            return "twenty " + self._integer_words(year - 2000)
        return self._integer_words(year)

    def _normalize_dates(self, text: str) -> str:
        """Read explicitly configured numeric dates; validate the calendar."""
        pattern = re.compile(
            r"(?<![\w/.-])(?:(?P<year_first>\d{4})[-/](?P<a>\d{1,2})[-/](?P<b>\d{1,2})"
            r"|(?P<first>\d{1,2})[-/](?P<second>\d{1,2})[-/](?P<year>\d{4}))(?![\w/.-])"
        )

        if self.date_order is None:
            for match in _NUMERIC_EXPRESSION_PATTERN.finditer(text):
                if _structured_numeric_kind(match.group()) != "date":
                    continue
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    "date_order_required",
                    match.group(),
                    None,
                    reason="A numeric date was preserved because no date order was configured.",
                )
            return text

        def render(match: re.Match[str]) -> str:
            if match.group("year_first") is not None:
                if self.date_order != "YMD":
                    record_event(
                        "unsupported_numeric_expression_preserved",
                        "english_digits_to_words",
                        "date_order_mismatch",
                        match.group(),
                        None,
                        reason="The date form does not match the configured date order.",
                    )
                    return match.group()
                year, month, day = (
                    int(match.group("year_first")),
                    int(match.group("a")),
                    int(match.group("b")),
                )
            else:
                if self.date_order not in {"MDY", "DMY"}:
                    record_event(
                        "unsupported_numeric_expression_preserved",
                        "english_digits_to_words",
                        "date_order_mismatch",
                        match.group(),
                        None,
                        reason="The date form does not match the configured date order.",
                    )
                    return match.group()
                year = int(match.group("year"))
                first, second = int(match.group("first")), int(match.group("second"))
                month, day = (
                    (first, second) if self.date_order == "MDY" else (second, first)
                )
            try:
                date(year, month, day)
            except ValueError:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    "invalid_calendar_date",
                    match.group(),
                    None,
                    reason="The date is not a valid Gregorian calendar date.",
                )
                return match.group()
            if not 1000 <= year <= 2099:
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    "unsupported_date_year",
                    match.group(),
                    None,
                    reason="The date year is outside the supported range 1000–2099.",
                )
                return match.group()
            month_words = _MONTH_NAMES[month - 1]
            day_words = self._normalize_numbers(str(day) + self._ordinal_suffix(day))
            year_words = self._year_words(year)
            if self.lowercase_generated_units:
                month_words = month_words.lower()
            if self.date_order == "YMD":
                output = f"{year_words} {month_words} {day_words}"
            elif self.date_order == "DMY":
                output = f"{day_words} {month_words} {year_words}"
            else:
                output = f"{month_words} {day_words} {year_words}"
            record_event(
                "numeric_expression_normalized",
                "english_digits_to_words",
                "calendar_date",
                match.group(),
                output,
                reason=f"Parsed a valid date using configured {self.date_order} order.",
            )
            return output

        return self._map_structured_numeric_candidates(text, "date", pattern, render)

    def _normalize_times(self, text: str) -> str:
        """Read validated HH:MM times with an explicit 12/24-hour policy."""
        pattern = re.compile(
            r"(?<![\w:])(?P<hour>\d{1,2}):(?P<minute>\d{2})"
            r"(?::(?P<second>\d{2}))?"
            r"(?P<suffix>[ \t]*(?:a\.?m\.?|p\.?m\.?))?"
            r"(?P<zone>[ \t]*(?:Z|UTC|GMT|[+\-]\d{2}:?\d{2}))?(?![\w:]|:\d)",
            flags=re.IGNORECASE,
        )

        if self.time_mode == "preserve":
            for match in _NUMERIC_EXPRESSION_PATTERN.finditer(text):
                if _structured_numeric_kind(match.group()) != "time":
                    continue
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    "time_mode_required",
                    match.group(),
                    None,
                    reason="A numeric time was preserved because no 12/24-hour reading mode was configured.",
                )
            return text

        def preserve(match: re.Match[str], rule: str, reason: str) -> str:
            record_event(
                "unsupported_numeric_expression_preserved",
                "english_digits_to_words",
                rule,
                match.group(),
                None,
                reason=reason,
            )
            return match.group()

        def render(match: re.Match[str]) -> str:
            hour, minute = int(match.group("hour")), int(match.group("minute"))
            suffix = (match.group("suffix") or "").strip().lower().replace(".", "")
            if match.group("zone") is not None:
                return preserve(
                    match,
                    "unsupported_time_zone",
                    "Times with time-zone syntax are recognized but are not verbalized.",
                )
            if match.group("second") is not None:
                return preserve(
                    match,
                    "unsupported_time_seconds",
                    "Times with seconds are recognized but are not verbalized.",
                )
            if minute > 59:
                return preserve(
                    match,
                    "invalid_clock_time",
                    "The minute field must be between 00 and 59.",
                )
            if suffix:
                if not 1 <= hour <= 12:
                    return preserve(
                        match,
                        "invalid_clock_time",
                        "A 12-hour time with AM/PM must have an hour from 1 through 12.",
                    )
                if self.time_mode == "24_hour":
                    hour = hour % 12 + (12 if suffix == "pm" else 0)
                elif self.time_mode == "12_hour":
                    hour = hour
            elif self.time_mode == "12_hour" and not 1 <= hour <= 12:
                return preserve(
                    match,
                    "invalid_clock_time",
                    "A 12-hour clock hour must be from 1 through 12.",
                )
            elif self.time_mode == "24_hour" and not 0 <= hour <= 23:
                return preserve(
                    match,
                    "invalid_clock_time",
                    "A 24-hour clock hour must be from 0 through 23.",
                )
            hour_words = self._integer_words(hour)
            minute_words = (
                "oh " + self._integer_words(minute)
                if minute < 10
                else self._integer_words(minute)
            )
            output = hour_words + " " + minute_words
            if self.time_mode == "12_hour" and suffix:
                output += " " + suffix
            record_event(
                "numeric_expression_normalized",
                "english_digits_to_words",
                "clock_time",
                match.group(),
                output,
                reason=f"Parsed a valid time using configured {self.time_mode} convention.",
            )
            return output

        return self._map_structured_numeric_candidates(text, "time", pattern, render)

    def _normalize_fractions(self, text: str) -> str:
        """Read simple fractions with explicitly listed denominator names."""
        names = {
            1: ("whole", "whole"),
            2: ("half", "halves"),
            3: ("third", "thirds"),
            4: ("quarter", "quarters"),
            5: ("fifth", "fifths"),
            8: ("eighth", "eighths"),
            10: ("tenth", "tenths"),
            16: ("sixteenth", "sixteenths"),
        }
        pattern = re.compile(
            r"(?<![\w/+])(?P<sign>[-−]?)(?P<n>\d+)/(?P<d>\d+)(?![\w/])"
        )
        if self.fraction_mode != "common":
            for match in _NUMERIC_EXPRESSION_PATTERN.finditer(text):
                if _structured_numeric_kind(match.group()) != "fraction":
                    continue
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    "fraction_mode_required",
                    match.group(),
                    None,
                    reason="A numeric fraction was preserved because fraction reading is disabled.",
                )
            return text

        def preserve(match: re.Match[str], rule: str, reason: str) -> str:
            record_event(
                "unsupported_numeric_expression_preserved",
                "english_digits_to_words",
                rule,
                match.group(),
                None,
                reason=reason,
            )
            return match.group()

        def render(match: re.Match[str]) -> str:
            n, d = match.group("n"), match.group("d")
            if (len(n) > 1 and int(n[0]) == 0) or (len(d) > 1 and int(d[0]) == 0):
                return preserve(
                    match,
                    "leading_zero_fraction",
                    "Zero-padded fraction fields may be identifiers and are preserved.",
                )
            if len(n) > 12 or len(d) > 2:
                return preserve(
                    match,
                    "unsupported_fraction_range",
                    "A fraction component exceeds the supported cardinal or denominator range.",
                )
            numerator, denominator = int(n), int(d)
            if denominator == 0:
                return preserve(
                    match,
                    "zero_fraction_denominator",
                    "A fraction with a zero denominator is unsupported.",
                )
            if denominator not in names:
                return preserve(
                    match,
                    "unsupported_fraction_denominator",
                    "The fraction denominator has no configured spoken form.",
                )
            numerator_words = self._integer_words(numerator)
            if match.group("sign"):
                numerator_words = "minus " + numerator_words
            unit = names[denominator][0 if numerator == 1 else 1]
            output = f"{numerator_words} {unit}"
            record_event(
                "numeric_expression_normalized",
                "english_digits_to_words",
                "simple_fraction",
                match.group(),
                output,
                reason="Parsed a fraction with a supported denominator.",
            )
            return output

        return self._map_structured_numeric_candidates(
            text, "fraction", pattern, render
        )

    def _normalize_ranges(self, text: str) -> str:
        """Read numeric ranges with ``to`` only when explicitly requested."""
        pattern = re.compile(
            rf"(?<![\w.$£€¥₹₽¢\-])(?P<left>[+\-−]?{_DECIMAL_NUMBER})[ \t]*"
            r"(?P<separator>[\-‐‑‒–—―])[ \t]*"
            rf"(?P<right>[+\-−]?{_DECIMAL_NUMBER})"
            r"(?P<unit>[ \t]*(?:°[cCfF]|mg|kg|km|m))?"
            r"(?![\w\-]|\.[0-9]|[ \t]*[‐‑‒–—―][ \t]*\d)"
        )

        if self.range_mode != "to":
            for match in _NUMERIC_EXPRESSION_PATTERN.finditer(text):
                if _structured_numeric_kind(match.group()) != "range":
                    continue
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    "range_mode_required",
                    match.group(),
                    None,
                    reason="A numeric range was preserved because range reading is disabled.",
                )
            return text

        def render(match: re.Match[str]) -> str:
            if match.group("unit"):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    "range_with_measurement_unit",
                    match.group(),
                    None,
                    reason="Ranges with measurement units are preserved because endpoint/unit agreement is not implemented.",
                )
                return match.group()
            left = self._normalize_numbers(match.group("left"))
            right = self._normalize_numbers(match.group("right"))
            if re.search(r"\d", left + right):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    "unsupported_range_endpoint",
                    match.group(),
                    None,
                    reason="At least one signed range endpoint is outside the supported endpoint convention.",
                )
                return match.group()
            output = left + " to " + right
            record_event(
                "numeric_expression_normalized",
                "english_digits_to_words",
                "numeric_range",
                match.group(),
                output,
                reason="Interpreted a dash-separated numeric expression as a range by configuration.",
            )
            return output

        return self._map_structured_numeric_candidates(text, "range", pattern, render)

    def _normalize_years(self, text: str) -> str:
        """Read years only in explicit year contexts, for 1000–2099."""
        if self.year_mode != "contextual":
            return text
        pattern = re.compile(
            r"(?i)(?P<context>\b(?:in|since|during|year(?: of)?|born(?: in)?))"
            r"(?P<space>[ \t]+)(?P<year>1\d{3}|20\d{2})\b"
        )
        numeric_spans = set(self.numeric_expression_spans(text))

        def render(match: re.Match[str]) -> str:
            if match.span("year") not in numeric_spans:
                return match.group()
            output = (
                match.group("context")
                + match.group("space")
                + self._year_words(int(match.group("year")))
            )
            record_event(
                "numeric_expression_normalized",
                "english_digits_to_words",
                "contextual_year",
                match.group(),
                output,
                reason="Read a four-digit value as a year in a configured year context.",
            )
            return output

        return pattern.sub(render, text)

    def _normalize_digit_sequences(self, text: str) -> str:
        """Read isolated integer strings digit by digit when configured."""
        if self.digit_sequence_mode != "digits":
            return text
        names = {
            "0": "zero",
            **{str(i): self.int_to_ones[i] for i in range(1, 10)},
        }
        pattern = re.compile(r"(?P<sign>[-−]?)(?P<digits>\d+)")

        def render(candidate: regex.Match[str]) -> str:
            match = pattern.fullmatch(candidate.group())
            if match is None:
                return candidate.group()
            output = " ".join(names[str(int(digit))] for digit in match.group("digits"))
            if match.group("sign"):
                output = "minus " + output
            record_event(
                "numeric_expression_normalized",
                "english_digits_to_words",
                "digit_sequence",
                match.group(),
                output,
                reason="Read an isolated integer as a configured digit sequence, retaining leading zeros.",
            )
            return output

        return _NUMERIC_EXPRESSION_PATTERN.sub(render, text)

    def _normalize_numbers(self, s: str) -> str:
        """Verbalize a phrase without surrounding punctuation boundaries.

        Args:
            s: Phrase containing numerals and numeric expressions.

        Returns:
            Phrase with supported numerals converted to words.
        """
        s = self._remove_commas_between_digits(s)

        def number_to_words(w: str) -> str:
            decimal = re.fullmatch(r"(\d*)\.(\d+)", w)
            if decimal:
                integer = decimal.group(1) or "0"
                spoken_integer = number_to_words(integer)
                if spoken_integer == integer:
                    return w
                fraction = " ".join(
                    number_to_words(digit) for digit in decimal.group(2)
                )
                return spoken_integer + " point " + fraction
            if w.isdigit():
                try:
                    num = int(w)
                except ValueError:
                    return w
                if len(w) > 1 and int(w[0]) == 0:
                    record_event(
                        "unsupported_numeric_expression_preserved",
                        "english_digits_to_words",
                        "leading_zero_number",
                        w,
                        None,
                        reason="Leading-zero digit sequences are preserved.",
                    )
                    return w
                if num == 0:
                    return "zero"
                elif 0 < num < 1000:
                    hundreds, remainder = divmod(num, 100)
                    tens, ones = divmod(remainder, 10)
                    h = (
                        [f"{self.int_to_ones[hundreds]} hundred"]
                        if hundreds > 0
                        else []
                    )
                    if 0 < remainder <= 19:
                        t = [self.int_to_ones[remainder]]
                        o = []
                    else:
                        t = [self.int_to_tens[tens * 10]] if tens > 0 else []
                        o = [self.int_to_ones[ones]] if ones > 0 else []
                    return " ".join(h + t + o)
                elif num == 1000:
                    return "one thousand"
                elif num <= _MAX_REVERSE_INTEGER:
                    for scale, name in (
                        (10**9, "billion"),
                        (10**6, "million"),
                        (1000, "thousand"),
                    ):
                        if num >= scale:
                            quotient, remainder = divmod(num, scale)
                            coefficient = number_to_words(str(quotient))
                            head = coefficient + " " + name
                            tail = number_to_words(str(remainder)) if remainder else ""
                            return head + (" " + tail if tail else "")
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "english_digits_to_words",
                    "unsupported_integer_range",
                    w,
                    None,
                    reason="The integer is outside the reverse normalizer's supported range.",
                )
                return w
            else:
                ordinal = re.fullmatch(r"(\d+)(st|nd|rd|th)", w)
                if ordinal:
                    digits, suffix = ordinal.groups()
                    if len(digits) > 1 and int(digits[0]) == 0:
                        record_event(
                            "unsupported_numeric_expression_preserved",
                            "english_digits_to_words",
                            "leading_zero_ordinal",
                            w,
                            None,
                            reason="Leading-zero ordinals are preserved.",
                        )
                        return w
                    try:
                        value = int(digits)
                    except ValueError:
                        return w
                    if not 0 <= value <= _MAX_REVERSE_INTEGER:
                        record_event(
                            "unsupported_numeric_expression_preserved",
                            "english_digits_to_words",
                            "unsupported_ordinal_range",
                            w,
                            None,
                            reason="The ordinal is outside the reverse normalizer's supported range.",
                        )
                        return w
                    expected_suffix = self._ordinal_suffix(value)
                    if suffix != expected_suffix:
                        record_event(
                            "unsupported_numeric_expression_preserved",
                            "english_digits_to_words",
                            "invalid_ordinal_suffix",
                            w,
                            None,
                            reason="The ordinal suffix does not match the number.",
                        )
                        return w
                    if value == 0:
                        return "zeroth"
                    cardinal = number_to_words(digits)
                    words = cardinal.split()
                    last = words[-1]
                    if last in {"hundred", "thousand", "million", "billion"}:
                        words[-1] = last + "th"
                    else:
                        last_value = self.ones.get(last, self.tens.get(last))
                        key = str(last_value) + suffix
                        words[-1] = self.str_to_ones_suffixed.get(
                            key, self.str_to_tens_suffixed.get(key, last)
                        )
                    return " ".join(words)
                # suffixed numbers
                w = self.str_to_ones_suffixed.get(w, w)
                w = self.str_to_tens_suffixed.get(w, w)
                return w

        if (
            _NUMERIC_EXPRESSION_PATTERN.fullmatch(s)
            and re.search(r"[ \u00a0]\d", s)
            and not _SCIENTIFIC_PATTERN.fullmatch(s)
        ):
            thousands = re.fullmatch(r"([1-9]\d{0,2})[ \u00a0]000", s)
            if thousands:
                return number_to_words(thousands.group(1)) + " thousand"
            return s

        def replace_expression(match: re.Match[str]) -> str:
            expression = match.group()
            structured_kind = _structured_numeric_kind(expression)
            if structured_kind is not None:
                # Structured-form handlers report their own successful or
                # unsupported decision. Reporting again here duplicated events.
                return expression
            scientific = _SCIENTIFIC_PATTERN.fullmatch(expression)
            if scientific:
                parts = self._scientific_parts(scientific)
                if parts is None:
                    record_event(
                        "unsupported_numeric_expression_preserved",
                        "english_digits_to_words",
                        "unsupported_scientific_notation",
                        expression,
                        None,
                        reason="The scientific expression is not supported by the number normalizer.",
                    )
                    return expression
                mantissa, exponent, unit = parts

                def signed_words(value: str, exponent: bool = False) -> str:
                    sign = {"-": "minus ", "+": "plus "}.get(value[:1], "")
                    magnitude = value.lstrip("+-")
                    if exponent:
                        # Exponent padding carries no identifier or fractional
                        # meaning. Keep the mantissa's leading-zero guard.
                        magnitude = self._ascii_decimal_digits(magnitude)
                        magnitude = magnitude.lstrip("0") or "0"
                    spoken = number_to_words(magnitude)
                    return value if re.search(r"\d", spoken) else sign + spoken

                spoken_mantissa = signed_words(mantissa)
                spoken_exponent = signed_words(exponent, exponent=True)
                if re.search(r"\d", spoken_mantissa + spoken_exponent):
                    record_event(
                        "unsupported_numeric_expression_preserved",
                        "english_digits_to_words",
                        "unsupported_scientific_component",
                        expression,
                        None,
                        reason="A scientific-notation component could not be verbalized.",
                    )
                    return expression
                spoken = (
                    spoken_mantissa + " times ten to the power of " + spoken_exponent
                )
                if unit == "%":
                    return spoken + " percent"
                if unit:
                    return spoken + " " + _CURRENCY_UNITS[unit][1]
                return spoken
            negative = re.fullmatch(
                rf"(?:[-−]({_CURRENCY_PATTERN}?)|({_CURRENCY_PATTERN})[-−])"
                rf"({_DECIMAL_NUMBER})((?:{_CURRENCY_PATTERN}|%)?)",
                expression,
            )
            if negative:
                prefix = negative.group(1) or negative.group(2) or ""
                suffix = negative.group(4)
                if prefix and suffix:
                    record_event(
                        "unsupported_numeric_expression_preserved",
                        "english_digits_to_words",
                        "conflicting_currency_signs",
                        expression,
                        None,
                        reason="A currency prefix and suffix occur together.",
                    )
                    return expression
                unsigned = prefix + negative.group(3) + suffix
                unsigned_match = _NUMERIC_EXPRESSION_PATTERN.fullmatch(unsigned)
                if unsigned_match is None:
                    record_event(
                        "unsupported_numeric_expression_preserved",
                        "english_digits_to_words",
                        "unsupported_signed_expression",
                        expression,
                        None,
                        reason="The unsigned numeric expression was not recognized.",
                    )
                    return expression
                spoken = replace_expression(unsigned_match)
                # Do not expand just the sign of an unsupported numeric value.
                if re.search(r"\d", spoken):
                    record_event(
                        "unsupported_numeric_expression_preserved",
                        "english_digits_to_words",
                        "unsupported_signed_value",
                        expression,
                        None,
                        reason="The signed value contains an unsupported numeric component.",
                    )
                    return expression
                return "minus " + spoken
            currency = re.fullmatch(
                rf"({_CURRENCY_PATTERN})({_DECIMAL_NUMBER})|({_DECIMAL_NUMBER})({_CURRENCY_PATTERN})",
                expression,
            )
            if currency:
                symbol = _CURRENCY_ALIASES[
                    (currency.group(1) or currency.group(4)).upper()
                ]
                value = currency.group(2) or currency.group(3)
                singular, plural = _CURRENCY_UNITS[symbol]
                if "." in value:
                    integer, fraction = value.split(".")
                    integer = integer or "0"
                    spoken_integer = number_to_words(integer)
                    if spoken_integer == integer:
                        record_event(
                            "unsupported_numeric_expression_preserved",
                            "english_digits_to_words",
                            "unsupported_currency_decimal",
                            expression,
                            None,
                            reason="The currency decimal integer part could not be verbalized.",
                        )
                        return expression
                    if len(fraction) <= 2 and symbol in _CURRENCY_MINOR_UNITS:
                        minor = int(fraction.ljust(2, "0"))
                        parts = []
                        if int(integer) or not minor or symbol not in {"$", "£"}:
                            # Bare "cents" would erase the currency of a
                            # sub-unit euro or non-US dollar amount.
                            unit = singular if int(integer) == 1 else plural
                            parts.append(spoken_integer + " " + unit)
                        if minor:
                            unit = _CURRENCY_MINOR_UNITS[symbol][minor != 1]
                            parts.append(number_to_words(str(minor)) + " " + unit)
                        return " and ".join(parts)
                    return number_to_words(value) + " " + plural
                try:
                    unit = singular if Fraction(value) == 1 else plural
                except ValueError:
                    unit = plural
                spoken = number_to_words(value)
                if re.search(r"\d", spoken):
                    record_event(
                        "unsupported_numeric_expression_preserved",
                        "english_digits_to_words",
                        "unsupported_currency_amount",
                        expression,
                        None,
                        reason="The currency amount contains an unsupported number.",
                    )
                    return expression
                return spoken + " " + unit
            percent = re.fullmatch(r"(\d+(?:\.\d+)?|\.\d+)%", expression)
            if percent:
                value = percent.group(1)
                spoken = number_to_words(value)
                if re.search(r"\d", spoken):
                    record_event(
                        "unsupported_numeric_expression_preserved",
                        "english_digits_to_words",
                        "unsupported_percentage",
                        expression,
                        None,
                        reason="The percentage value could not be verbalized.",
                    )
                    return expression
                return spoken + " percent"
            return number_to_words(expression)

        return _NUMERIC_EXPRESSION_PATTERN.sub(replace_expression, s)


EnglishWordToDigitsNumberNormalizer.digits_to_words_normalizer_class = (
    EnglishDigitsToWordsNumberNormalizer
)
