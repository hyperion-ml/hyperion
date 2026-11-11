"""Shared behavior for language-specific number normalizers."""

import re
import unicodedata
from collections.abc import Callable
from copy import copy, deepcopy
from functools import wraps
from inspect import Parameter, signature

import regex

from .normalization_diagnostics import record_event

_CURRENCY_SYMBOL_PATTERN = r"\p{Sc}"
# CLDR's regular currency identifiers are used here only to recognize and
# preserve currency expressions that a language normalizer may not support.
# They do not imply that every code has a validated spoken form:
# https://github.com/unicode-org/cldr/blob/main/common/validity/currency.xml
_COMMON_CURRENCY_CODES = (
    "AED|AFN|ALL|AMD|AOA|ARS|AUD|AWG|AZN|BAM|BBD|BDT|BHD|BIF|BGN|BMD|BND|BOB|BRL|BSD|BTN|BWP|BYN|BZD|"
    "CAD|CDF|CHF|CLP|CNY|COP|CRC|CUP|CVE|CZK|DJF|DKK|DOP|DZD|EGP|ERN|ETB|EUR|FJD|FKP|GBP|GEL|GHS|"
    "GIP|GMD|GNF|GTQ|GYD|HKD|HNL|HTG|HUF|IDR|ILS|INR|IQD|IRR|ISK|JMD|JOD|JPY|KES|KGS|KHR|KMF|KPW|"
    "KRW|KWD|KYD|KZT|LAK|LBP|LKR|LRD|LSL|LYD|MAD|MDL|MGA|MKD|MMK|MNT|MOP|MRU|MUR|MVR|MWK|MXN|MYR|"
    "MZN|NAD|NGN|NIO|NOK|NPR|NZD|OMR|PAB|PEN|PGK|PHP|PKR|PLN|PYG|QAR|RON|RSD|RUB|RWF|SAR|SBD|SCR|"
    "SDG|SEK|SGD|SHP|SLE|SOS|SRD|SSP|STN|SYP|SZL|THB|TJS|TMT|TND|TOP|TRY|TTD|TWD|TZS|UAH|UGX|USD|"
    "UYU|UZS|VES|VND|VUV|WST|XAF|XCD|XCG|XOF|XPF|YER|ZAR|ZMW|ZWG|ZWL"
)
# ``kr`` is a shared abbreviation for several Nordic currencies, not a unique
# ISO code. Recognize it only so ambiguous amounts are preserved atomically.
_AMBIGUOUS_CURRENCY_IDENTIFIERS = "kr"
_KNOWN_CURRENCY_IDENTIFIERS = (
    f"{_COMMON_CURRENCY_CODES}|{_AMBIGUOUS_CURRENCY_IDENTIFIERS}|TL|SLSH"
)

_UNSUPPORTED_NUMBER_BODY_PATTERN = (
    r"(?:\d+(?:(?:[.,:/\u2212\u066b\uFE50\uFE52\uFE55\uFE63"
    r"\uFF0C\uFF0E\uFF0D\uFF0F\uFF1A-]\d+)|"
    r"(?:[ \u00a0\u2009\u202f\u3000\u066c\uFF0C]\d{3}))*|"
    r"[.\uFE52\uFF0E]\d+)"
)

_UNSUPPORTED_RANGE_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/])"
    r"[+\-−]?(?:\p{Nd}{1,3}(?:[., \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    r"(?:[.,٫]\p{Nd}+)?[ \t]*[-‐‑‒–—―][ \t]*"
    r"[+\-−]?(?:\p{Nd}{1,3}(?:[., \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    r"(?:[.,٫]\p{Nd}+)?"
    r"(?:[ \t]*(?:%|‰|٪|؉|؊|％|°[cCfF]|(?i:mg|kg|km|m)))?"
    r"(?:[\p{L}\p{M}\p{N}_-]+|[.,:/]\p{Nd}[\p{Nd}.,:/+\-−]*)?"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})"
)
_UNSUPPORTED_MEASUREMENT_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}\p{Sc}.,:/+\-−])"
    r"[+\-−]?\p{Nd}+(?:[.,٫٬:/+\-−]\p{Nd}+|[ \u00a0\u202f]\p{Nd}{3})*"
    r"[ \t]*(?:(?:°[cCfF]|(?i:mg|kg|km))[\p{L}\p{M}\p{N}_/-]*|"
    r"(?i:m)(?:/(?:s|sec|second|秒))?)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    r"(?![.,]\p{Nd})"
)
_UNSUPPORTED_MIXED_FRACTION_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
    r"[+\-−]?\p{Nd}+[ \u00a0\u202f]+[+\-−]?\p{Nd}+[/⁄][+\-−]?\p{Nd}+"
    r"(?:[/⁄][+\-−]?\p{Nd}+)*(?:[ \t]*\p{Sc}|[\p{L}\p{M}_-]+)?"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
)

_EURO_AMOUNT_NUMBER_PATTERN = (
    r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)" r"(?:,\p{Nd}{1,2})?"
)

_UNSUPPORTED_ADJACENT_NUMBER_SYMBOLS = (
    frozenset("%‰٪؉؊％﹪$＄€£¥₹¢+-−＋－﹢﹣±=≠≤≥×÷*/·⋅")
    | frozenset(chr(codepoint) for codepoint in range(0x20A0, 0x20D0))
    | frozenset("\ufe69\uffe0\uffe1\uffe5\uffe6\ufe6a")
)

_SCIENTIFIC_NUMBER_PATTERN = (
    rf"(?<![\w.,])(?:[+\-−]?(?:{_CURRENCY_SYMBOL_PATTERN}\s*)?|"
    rf"{_CURRENCY_SYMBOL_PATTERN}\s*[+\-−]?)"
    r"(?:\p{Nd}+(?:[.,\u066b]\p{Nd}+)?|[.,\u066b]\p{Nd}+)"
    r"(?:[eE][+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?|"
    r"\s*(?:[xX×*·⋅])\s*\p{Nd}{2}(?:\^\s*|\*\*\s*)"
    r"[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?|"
    r"\s*(?:[xX×*·⋅])\s*\p{Nd}{2}[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
    r"(?:\s*[%\u066a\u0609\u060a\u2030\u2031\uFF05\uFE6A]|"
    rf"\s*{_CURRENCY_SYMBOL_PATTERN}(?!\s*[+\-−]?(?:\d|\.\d)))?"
    r"(?:(?!\w)|(?=[\uac00-\ud7a3]))"
)
_SCIENTIFIC_LITERAL_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    r"[+\-−]?(?:\p{Nd}+(?:[.,\u066b]\p{Nd}+)?|[.,\u066b]\p{Nd}+)"
    r"(?:[eE]|\s*[xX×*·⋅]\s*\p{Nd}{2}(?:\^|\*\*))"
    r"[+\-−]?\p{Nd}+"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰٪؉؊\p{Sc}](?![\uac00-\ud7a3])|"
    r"[.,:/+\-−]\p{Nd})"
)
_SCIENTIFIC_PERCENT_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    r"(?P<number>[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
    r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|"
    r"\*\*[+\-−]?\p{Nd}+)))\s*[%％]"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}%％]|[.,:/+\-−]\p{Nd})"
)
_SCIENTIFIC_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    r"[+\-−]?(?:\p{Nd}+(?:[.,\u066b]\p{Nd}+)?|[.,\u066b]\p{Nd}+)"
    r"(?:[eE][+\-−]?(?:\p{Nd}+(?:[.,\u066b]\p{Nd}+)?|)|"
    r"\s*[xX×*·⋅]\s*(?:10|\p{Nd}{2})(?:\^|\*\*)"
    r"[+\-−]?(?:\p{Nd}+(?:[.,\u066b]\p{Nd}+)?|))"
    r"(?:(?:[.,:/+\-−]\p{Nd}+)|(?:[eE][+\-−]?\p{Nd}+)|"
    r"(?:\s*[xX×*·⋅]\s*(?:10|\p{Nd}{2})(?:\^|\*\*)[+\-−]?\p{Nd}+))*"
    rf"(?:\s*(?:[%\u066a\u0609\u060a\u2030\u2031\uFF05\uFE6A]|\p{{Sc}}|(?i:{_KNOWN_CURRENCY_IDENTIFIERS})))?"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}](?![\uac00-\ud7a3]))"
)
_INVALID_NUMERIC_CANDIDATE_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
    rf"[+\-−]{{2,}}\s*(?:(?i:{_KNOWN_CURRENCY_IDENTIFIERS})\s*)?"
    r"\p{Nd}+(?:[.,]\p{Nd}+)?(?:[eE][+\-−]?\p{Nd}+)?|"
    rf"[+\-−]\s*(?:{_CURRENCY_SYMBOL_PATTERN}|(?i:{_KNOWN_CURRENCY_IDENTIFIERS}))"
    r"\s*[+\-−]\s*\p{Nd}+(?:[.,]\p{Nd}+)?|"
    rf"(?:{_CURRENCY_SYMBOL_PATTERN}|(?i:{_KNOWN_CURRENCY_IDENTIFIERS}))"
    r"\s*[+\-−]{2,}\s*\p{Nd}+(?:[.,]\p{Nd}+)?"
    r"|[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)*[.,]{2,}\p{Nd}+"
    r")(?![\p{L}\p{M}\p{N}\p{Pc}])"
)
_CURRENCY_MARKER = rf"(?:\p{{Sc}}|(?i:{_KNOWN_CURRENCY_IDENTIFIERS}|RMB))"
_CURRENCY_PAIR_CANDIDATE_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?P<prefix>{_CURRENCY_MARKER})"
    r"\s*[+\-−]?\s*(?P<number>[+\-−]?"
    r"(?:\p{Nd}+(?:[.,]\p{Nd}+)*)|[.,]\p{Nd}+)"
    r"(?:[eE][+\-−]?\p{Nd}+)?\s*(?P<suffix>"
    rf"{_CURRENCY_MARKER})(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|\s*[+\-−]?\p{{Nd}})"
)


def _parse_scientific_components(
    token: str, *, decimal_separator: str, max_value: int
) -> tuple[str, str, str, str, str] | None:
    """Parse a complete scientific literal without evaluating its exponent.

    The returned fields are mantissa sign, integer digits, fractional digits,
    exponent sign, and exponent digits. Language normalizers own the wording.
    """
    if len(decimal_separator) != 1:
        raise ValueError("decimal_separator must be one character")
    separator = regex.escape(decimal_separator)
    pattern = regex.compile(
        rf"(?P<sign>[+\-−]?)(?P<mantissa>(?:\p{{Nd}}+(?:{separator}\p{{Nd}}+)?|"
        rf"{separator}\p{{Nd}}+))(?:[eE]|\s*[xX×*·⋅]\s*(?P<base>10|\p{{Nd}}{{2}})(?:\^|\*\*))"
        r"(?P<exponent_sign>[+\-−]?)(?P<exponent>\p{Nd}+)"
    )
    match = pattern.fullmatch(token)
    if match is None:
        return None
    base = match.group("base")
    if (
        base is not None
        and "".join(str(unicodedata.decimal(char)) for char in base) != "10"
    ):
        return None
    mantissa = match.group("mantissa")
    integer, mark, fraction = mantissa.partition(decimal_separator)
    integer_digits = "".join(str(unicodedata.decimal(char)) for char in integer)
    fraction_digits = "".join(str(unicodedata.decimal(char)) for char in fraction)
    exponent_digits = "".join(
        str(unicodedata.decimal(char)) for char in match.group("exponent")
    )
    try:
        integer_value = int(integer_digits) if integer_digits else 0
        exponent_value = int(exponent_digits)
    except ValueError:
        return None
    if integer_value > max_value or exponent_value > max_value:
        return None
    if len(fraction_digits) > 18:
        return None
    return (
        match.group("sign"),
        integer_digits or "0",
        fraction_digits if mark else "",
        match.group("exponent_sign"),
        exponent_digits,
    )


_UNSUPPORTED_NUMBER_EXPRESSION_PATTERN = (
    rf"(?<!\w)(?:[+\-−]?(?:{_CURRENCY_SYMBOL_PATTERN}\s*)?|"
    rf"{_CURRENCY_SYMBOL_PATTERN}\s*[+\-−]?)"
    rf"{_UNSUPPORTED_NUMBER_BODY_PATTERN}"
    r"(?:\s*[%\u066a\u0609\u060a\u2030\u2031\uFF05\uFE6A]|"
    rf"\s*{_CURRENCY_SYMBOL_PATTERN}(?!\s*[+\-−]?(?:\d|\.\d)))?(?!\w)"
)

_UNSUPPORTED_CURRENCY_CODE_PATTERN = (
    rf"(?<!\w)(?:(?i:{_KNOWN_CURRENCY_IDENTIFIERS})\s*[+\-−]?"
    rf"{_UNSUPPORTED_NUMBER_BODY_PATTERN}|[+\-−]?"
    rf"{_UNSUPPORTED_NUMBER_BODY_PATTERN}\s*(?i:{_KNOWN_CURRENCY_IDENTIFIERS}))(?!\w)"
)

_UNSUPPORTED_SCIENTIFIC_CURRENCY_CODE_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
    rf"[+\-−]?\s*(?i:{_KNOWN_CURRENCY_IDENTIFIERS})\s*[+\-−]?\s*"
    rf"(?:\p{{Nd}}+(?:[.,]\p{{Nd}}+)?|[.,]\p{{Nd}}+)"
    rf"(?:[eE][+\-−]?\p{{Nd}}+|\s*[xX×*·⋅]\s*\p{{Nd}}{{2}}(?:\^\s*[+\-−]?\p{{Nd}}+|\*\*[+\-−]?\p{{Nd}}+))|"
    rf"[+\-−]?(?:\p{{Nd}}+(?:[.,]\p{{Nd}}+)?|[.,]\p{{Nd}}+)"
    rf"(?:[eE][+\-−]?\p{{Nd}}+|\s*[xX×*·⋅]\s*\p{{Nd}}{{2}}(?:\^\s*[+\-−]?\p{{Nd}}+|\*\*[+\-−]?\p{{Nd}}+))"
    rf"\s*(?i:{_KNOWN_CURRENCY_IDENTIFIERS}))"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
)

UNSUPPORTED_NUMBER_PATTERN = regex.compile(
    rf"(?:{_UNSUPPORTED_SCIENTIFIC_CURRENCY_CODE_PATTERN.pattern}|"
    rf"{_SCIENTIFIC_CANDIDATE_PATTERN.pattern}|"
    rf"{_UNSUPPORTED_CURRENCY_CODE_PATTERN}|{_SCIENTIFIC_NUMBER_PATTERN}|"
    rf"{_UNSUPPORTED_RANGE_CANDIDATE_PATTERN.pattern}|"
    rf"{_UNSUPPORTED_MEASUREMENT_CANDIDATE_PATTERN.pattern}|"
    rf"{_UNSUPPORTED_MIXED_FRACTION_CANDIDATE_PATTERN.pattern}|"
    rf"{_UNSUPPORTED_NUMBER_EXPRESSION_PATTERN})"
)


class _ProtectedNumbers(list[str]):
    """Original numeric expressions and their private-use placeholders.

    Attributes:
        markers: Single-character placeholders absent from the original text.
    """

    def __init__(self) -> None:
        super().__init__()
        self.markers: list[str] = []


def _extend_constructor_signature(
    normalizer_class: type,
    constructor: Callable,
    policies: dict[str, tuple[object, set[object]]],
) -> None:
    """Expose policies on the class signature, preserving legacy __init__ introspection."""
    try:
        original_signature = signature(constructor)
    except (TypeError, ValueError):
        return
    parameters = list(original_signature.parameters.values())
    if parameters and parameters[0].name in {"self", "cls"}:
        public_parameters = parameters[1:]
    else:
        public_parameters = parameters[:]
    existing = {parameter.name for parameter in public_parameters}
    additions = [
        Parameter(name, Parameter.KEYWORD_ONLY, default=default)
        for name, (default, _) in policies.items()
        if name not in existing
    ]
    insert_at = next(
        (
            index
            for index, parameter in enumerate(public_parameters)
            if parameter.kind == Parameter.VAR_KEYWORD
        ),
        len(public_parameters),
    )
    public_parameters[insert_at:insert_at] = additions
    normalizer_class.__signature__ = original_signature.replace(
        parameters=public_parameters
    )
    legacy_parameters = [
        parameter for parameter in parameters if parameter.name not in policies
    ]
    constructor.__signature__ = original_signature.replace(parameters=legacy_parameters)


def _verbalize_isolated_digit_runs(text: str, normalizer: object) -> str:
    """Read unstructured digit runs using the normalizer's own digit names.

    Punctuation that can join structured numeric expressions, currency and
    percent marks, and adjacent word characters are boundaries that prevent
    partial conversion. Sentence-final punctuation remains outside the run.
    """
    candidate = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−‐‑‒–—―%‰٪؉؊\p{Sc}"
        r"٫٬．，：／＋－⁄∕×÷*·⋅^])"
        r"(?P<digits>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−‐‑‒–—―%‰٪؉؊\p{Sc}"
        r"٫٬．，：／＋－⁄∕×÷*·⋅^])"
    )
    structured_patterns = (
        "_DATE_CANDIDATE_PATTERN",
        "_TIME_CANDIDATE_PATTERN",
        "_FRACTION_CANDIDATE_PATTERN",
        "_MIXED_FRACTION_CANDIDATE_PATTERN",
        "_RANGE_CANDIDATE_PATTERN",
        "_MEASUREMENT_CANDIDATE_PATTERN",
    )
    structured_spans = []
    for pattern in (
        _UNSUPPORTED_RANGE_CANDIDATE_PATTERN,
        _UNSUPPORTED_MEASUREMENT_CANDIDATE_PATTERN,
        _UNSUPPORTED_MIXED_FRACTION_CANDIDATE_PATTERN,
    ):
        structured_spans.extend(match.span() for match in pattern.finditer(text))
    for pattern_name in structured_patterns:
        pattern = getattr(type(normalizer), pattern_name, None)
        if pattern is not None and hasattr(pattern, "finditer"):
            structured_spans.extend(match.span() for match in pattern.finditer(text))
    cardinal_normalizer = copy(normalizer)
    cardinal_normalizer.digit_sequence_mode = "cardinal"

    def replace(match: regex.Match[str]) -> str:
        if any(
            start <= match.start() and match.end() <= end
            for start, end in structured_spans
        ):
            return match.group("digits")
        words = []
        for char in match.group("digits"):
            digit = str(unicodedata.decimal(char))
            word = cardinal_normalizer(digit)
            if regex.search(r"\p{Nd}", word):
                raise NotImplementedError(
                    f"{type(normalizer).__name__} cannot render digit {digit} "
                    "using its existing cardinal rules"
                )
            words.append(word)
        replacement = " ".join(words)
        language = type(normalizer).__name__.removesuffix(
            "DigitsToWordsNumberNormalizer"
        )
        stage = f"{language.lower()}_digits_to_words"
        record_event(
            "numeric_expression_normalized",
            stage,
            "digit_sequence",
            match.group("digits"),
            replacement,
            None,
            "Read an isolated digit run with the language's existing digit names.",
        )
        return replacement

    return candidate.sub(replace, text)


class BaseNumberNormalizer:
    """Base class for language-specific number normalizers.

    Provides shared protection for numeric expressions outside an individual
    normalizer's supported conversion rules, so a text normalizer can preserve
    those expressions while its number normalizer processes supported values.

    Attributes:
        max_value: Largest cardinal integer supported by this normalizer, or
            ``None`` when its range is not explicitly bounded.
    """

    max_value: int | None = None
    _parse_scientific_components = staticmethod(_parse_scientific_components)
    _SCIENTIFIC_LITERAL_PATTERN = _SCIENTIFIC_LITERAL_PATTERN
    _SCIENTIFIC_PERCENT_PATTERN = _SCIENTIFIC_PERCENT_PATTERN

    @staticmethod
    def scientific_currency_percent_candidate_pattern(
        currency_pattern: str, *, flags: int = regex.IGNORECASE
    ) -> regex.Pattern[str]:
        """Build a candidate pattern for unsupported currency-science-percent forms.

        Args:
            currency_pattern: Regex fragment matching this language's currency
                identifiers or symbols.
            flags: Regex flags applied to the compiled pattern.

        Returns:
            A pattern that matches a scientific expression attached to a
            currency marker before, between, or after its percent sign.
        """
        number = (
            r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
            r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
            r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        )
        currency = rf"(?:{currency_pattern})"
        return regex.compile(
            rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
            rf"[+\-−]?\s*{currency}\s*[+\-−]?\s*{number}\s*[%％]|"
            rf"{number}\s*{currency}\s*[%％]|"
            rf"{number}\s*[%％]\s*{currency})"
            rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
            flags=flags,
        )

    @staticmethod
    def protect_invalid_scientific_expressions(
        text: str, *, max_value: int
    ) -> tuple[str, list[str]]:
        """Shield malformed or out-of-range scientific expressions atomically.

        The language-specific converters have different scientific notation
        parsers, and some of them match a valid prefix of a malformed token.
        This shared check prevents those converters from partially rewriting
        malformed notation, leading-zero identifiers, or exponents beyond the
        converter's supported cardinal range.
        """

        def is_invalid(match: regex.Match[str]) -> bool:
            candidate = match.group()
            # ``2e`` is a valid French ordinal abbreviation, among other
            # language-specific forms, so leave a bare exponent marker to the
            # language converter instead of treating it as malformed science.
            if regex.fullmatch(r"[+\-−]?\p{Nd}+[eE]", candidate):
                return False

            suffix = regex.search(
                rf"\s*(?:[%\u066a\u0609\u060a\u2030\u2031\uFF05\uFE6A]|"
                rf"\p{{Sc}}|(?i:{_KNOWN_CURRENCY_IDENTIFIERS}))$",
                candidate,
            )
            core = candidate[: suffix.start()] if suffix else candidate
            literal = _SCIENTIFIC_LITERAL_PATTERN.fullmatch(core)
            if literal is None:
                return True

            components = None
            for separator in (".", ",", "٫"):
                components = _parse_scientific_components(
                    core,
                    decimal_separator=separator,
                    max_value=max_value,
                )
                if components is not None:
                    break
            if components is None:
                return True

            _, integer, _, _, _ = components
            return len(integer) > 1 and integer.startswith("0")

        protected = _ProtectedNumbers()

        def shield(match: regex.Match[str]) -> str:
            if not is_invalid(match):
                return match.group()
            marker = BaseNumberNormalizer._new_protection_marker(
                text, protected.markers
            )
            protected.append(match.group())
            protected.markers.append(marker)
            return marker

        return _SCIENTIFIC_CANDIDATE_PATTERN.sub(shield, text), protected

    @staticmethod
    def protect_invalid_numeric_candidates(text: str) -> tuple[str, list[str]]:
        """Shield malformed numeric expressions before partial conversion.

        Args:
            text: Text that may contain conflicting signs or repeated decimal
                separators around a number.

        Returns:
            Text with malformed signed expressions replaced by protected markers,
            and the corresponding original expressions.
        """
        protected = _ProtectedNumbers()

        def shield(match: regex.Match[str]) -> str:
            marker = BaseNumberNormalizer._new_protection_marker(
                text, protected.markers
            )
            protected.append(match.group())
            protected.markers.append(marker)
            return marker

        return _INVALID_NUMERIC_CANDIDATE_PATTERN.sub(shield, text), protected

    @staticmethod
    def protect_conflicting_currency_markers(text: str) -> tuple[str, list[str]]:
        """Preserve amounts marked with two different currencies.

        Args:
            text: Text that may contain a numeric amount between currency markers.

        Returns:
            Text with amounts carrying conflicting currency markers protected,
            and the original expressions.
        """
        protected = _ProtectedNumbers()

        def shield_conflicts(match: regex.Match[str]) -> str:
            if regex.search(r"\p{Nd}\s*$", text[: match.start("prefix")]):
                # The first marker may be the suffix of a preceding amount
                # and a prefix for the next one (``1 NPR 2 BTN``).
                return match.group()
            prefix = match.group("prefix")
            suffix = match.group("suffix")
            prefix_is_symbol = unicodedata.category(prefix[0]) == "Sc"
            suffix_is_symbol = unicodedata.category(suffix[0]) == "Sc"
            if prefix_is_symbol != suffix_is_symbol:
                return match.group()
            if prefix_is_symbol:
                conflicts = prefix != suffix
            else:
                aliases = {"CNY": "CNY", "RMB": "CNY"}
                conflicts = aliases.get(prefix.upper(), prefix.upper()) != aliases.get(
                    suffix.upper(), suffix.upper()
                )
            if not conflicts:
                return match.group()
            marker = BaseNumberNormalizer._new_protection_marker(
                text, protected.markers
            )
            protected.append(match.group())
            protected.markers.append(marker)
            return marker

        return _CURRENCY_PAIR_CANDIDATE_PATTERN.sub(shield_conflicts, text), protected

    @staticmethod
    def _new_protection_marker(text: str, existing: list[str]) -> str:
        """Return an unused private-use character for a protected expression."""
        occupied = set(text) | set(existing)
        for start, stop in (
            (0xE000, 0xF900),
            (0xF0000, 0xFFFFE),
            (0x100000, 0x10FFFE),
        ):
            for codepoint in range(start, stop):
                marker = chr(codepoint)
                if marker not in occupied:
                    return marker
        raise ValueError(
            "no unused private-use characters remain for number protection"
        )

    @staticmethod
    def _replace_scientific_expressions(text: str, replace: Callable) -> str:
        """Render standalone, in-range scientific literals atomically.

        A language callback receives only the scientific token, so a suffix
        such as a currency code would otherwise be left behind after partial
        conversion. Currency- or percent-attached forms are left to an earlier
        language-specific pass; if that pass does not support them, this method
        preserves the entire expression.
        """
        normalizer = getattr(replace, "__self__", None)
        max_value = getattr(normalizer, "max_value", None)
        if not isinstance(max_value, int):
            max_value = 999_999_999_999

        def replace_standalone(match: regex.Match[str]) -> str:
            token = match.group()
            before = text[: match.start()]
            after = text[match.end() :]
            currency_prefix = regex.search(
                rf"(?i)(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
                rf"(?:{_KNOWN_CURRENCY_IDENTIFIERS})\s*$",
                before,
            ) or regex.search(r"\p{Sc}\s*$", before)
            currency_suffix = regex.match(
                rf"(?i)\s*(?:{_KNOWN_CURRENCY_IDENTIFIERS})"
                r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
                after,
            ) or regex.match(r"\s*\p{Sc}", after)
            percent_suffix = regex.match(r"\s*[%‰٪؉؊％﹪﹫]", after)
            if currency_prefix or currency_suffix or percent_suffix:
                return token

            components = None
            for separator in (".", ",", "٫"):
                components = _parse_scientific_components(
                    token, decimal_separator=separator, max_value=max_value
                )
                if components is not None:
                    break
            if components is not None:
                _, integer, _, _, _ = components
                if len(integer) > 1 and integer.startswith("0"):
                    return token
            return replace(match)

        return _SCIENTIFIC_LITERAL_PATTERN.sub(replace_standalone, text)

    @staticmethod
    def _replace_scientific_percent_expressions(
        text: str,
        is_supported: Callable[[str], bool],
        render_scientific: Callable[[str], str],
        percent_words: str,
    ) -> str:
        """Compose validated scientific readings with a language's percent term.

        The shared pattern recognizes the written expression boundary. The
        caller validates locale-specific decimal syntax and supplies both the
        scientific renderer and the target-language percentage phrase.

        Args:
            text: Source text containing numeric expressions.
            is_supported: Predicate validating the complete numeric token,
                including its percent sign.
            render_scientific: Target-language renderer for the captured
                scientific number, without a percent sign.
            percent_words: Target-language percentage phrase, including any
                required leading whitespace.

        Returns:
            Text with supported scientific percentages rendered and other
            expressions preserved.
        """

        def replace(match: regex.Match[str]) -> str:
            before = text[: match.start()]
            after = text[match.end() :]
            currency_prefix = regex.search(
                rf"(?i)(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
                rf"(?:{_KNOWN_CURRENCY_IDENTIFIERS})\s*$",
                before,
            ) or regex.search(r"\p{Sc}\s*$", before)
            currency_suffix = regex.match(
                rf"(?i)\s*(?:{_KNOWN_CURRENCY_IDENTIFIERS})"
                r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
                after,
            ) or regex.match(r"\s*\p{Sc}", after)
            if currency_prefix or currency_suffix or not is_supported(match.group()):
                return match.group()
            return f"{render_scientific(match.group('number'))}{percent_words}"

        return _SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    _STANDALONE_CARDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d))"
    )
    _STRICT_STANDALONE_CARDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+" r"(?![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
    )

    @staticmethod
    def protect_pattern_matches(
        text: str, pattern: regex.Pattern[str]
    ) -> tuple[str, list[str]]:
        """Shield exact pattern matches with restorable private-use markers.

        This is useful when a language-specific preprocessing pass must keep
        certain complete expressions away from all later numeric replacers.
        """
        originals = _ProtectedNumbers()
        occupied = set(text)
        available = (
            chr(code)
            for start, stop in (
                (0xE000, 0xF900),
                (0xF0000, 0xFFFFE),
                (0x100000, 0x10FFFE),
            )
            for code in range(start, stop)
            if chr(code) not in occupied
        )

        def shield(match: regex.Match[str]) -> str:
            try:
                marker = next(available)
            except StopIteration as error:
                raise ValueError(
                    "no unused private-use characters remain for number protection"
                ) from error
            originals.append(match.group())
            originals.markers.append(marker)
            return marker

        return pattern.sub(shield, text), originals

    @staticmethod
    def protect_currency_arithmetic(
        text: str,
        currency_pattern: str,
        *,
        number_pattern: str = r"\p{Nd}+(?:[.,]\p{Nd}+)*",
        scale_pattern: str | None = None,
    ) -> tuple[str, list[str]]:
        """Shield arithmetic attached to explicit currency identifiers.

        Args:
            text: Input text.
            currency_pattern: Regex fragment for currency codes or symbols.
            number_pattern: Locale-specific numeric operand syntax.
            scale_pattern: Optional regex fragment for currency scale words.
        """
        scale = rf"(?:\s*(?:{scale_pattern}))?" if scale_pattern else ""
        operation = rf"(?:[+\-−]\s*{number_pattern}|\s+[+\-−]\s+{number_pattern})+"
        pattern = regex.compile(
            rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
            rf"[+\-−]?\s*(?:{currency_pattern})\s*[+\-−]?\s*"
            rf"{number_pattern}{scale}{operation}|"
            rf"[+\-−]?\s*{number_pattern}{operation}"
            rf"{scale}\s*(?:{currency_pattern})|"
            rf"[+\-−]?\s*{number_pattern}{scale}\s*(?:{currency_pattern})(?![+\-−]\p{{Nd}})"
            rf"{operation})"
            rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
            flags=regex.IGNORECASE,
        )
        return BaseNumberNormalizer.protect_pattern_matches(text, pattern)

    @staticmethod
    def merge_protected_numbers(*groups: list[str]) -> list[str]:
        """Combine protected-expression records while retaining marker links."""
        merged = _ProtectedNumbers()
        for group in groups:
            merged.extend(group)
            markers = getattr(group, "markers", None)
            if markers is None:
                raise TypeError("protected number records must retain marker metadata")
            merged.markers.extend(markers)
        return merged

    _EURO_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?<!\p{Nd}[.,])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>€|EUR)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_EURO_AMOUNT_NUMBER_PATTERN})|"
        rf"(?P<suffix_amount>{_EURO_AMOUNT_NUMBER_PATTERN})\s*"
        r"(?P<suffix>€|EUR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,][\p{Nd}])",
        flags=regex.IGNORECASE,
    )

    @staticmethod
    def _parse_euro_amount(
        amount: str,
        *,
        max_value: int,
        decimal_separator: str = ",",
        grouping_separators: tuple[str, ...] = (".", " ", "\u00a0", "\u202f"),
        max_fraction_digits: int = 2,
    ) -> tuple[int, str | None] | None:
        """Parse a locale-configured EUR amount without rounding."""
        decimal_marks = {decimal_separator}
        group_marks = set(grouping_separators)
        if any(len(mark) != 1 for mark in decimal_marks | group_marks):
            raise ValueError("currency separators must be one character each")

        separator_positions = [
            (index, char)
            for index, char in enumerate(amount)
            if char in decimal_marks | group_marks
        ]
        fractional: str | None = None
        integer_text = amount
        if separator_positions and separator_positions[-1][1] in decimal_marks:
            index, _ = separator_positions[-1]
            fraction_text = amount[index + 1 :]
            if not 1 <= len(fraction_text) <= max_fraction_digits:
                return None
            if sum(char in decimal_marks for _, char in separator_positions) != 1:
                return None
            integer_text = amount[:index]
            fractional = "".join(
                str(unicodedata.decimal(char)) for char in fraction_text
            )

        # Grouping marks must form correctly sized triplets. A decimal mark
        # cannot also occur in the integer part.
        used_group_marks = {char for char in integer_text if char in group_marks}
        if any(char in decimal_marks for char in integer_text):
            return None
        if len(used_group_marks) > 1:
            return None
        if used_group_marks:
            separator = next(iter(used_group_marks))
            groups = integer_text.split(separator)
            if not 1 <= len(groups[0]) <= 3 or any(
                len(group) != 3 for group in groups[1:]
            ):
                return None
            integer_text = "".join(groups)

        try:
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for char in integer_text
            )
            if not integer_digits or (
                len(integer_digits) > 1 and integer_digits[0] == "0"
            ):
                return None
            integer_value = int(integer_digits)
        except (ValueError, TypeError):
            return None
        if integer_value > max_value:
            return None
        return integer_value, fractional

    @classmethod
    def _replace_euro_amounts(
        cls,
        text: str,
        render: Callable[[int, str | None, bool], str],
        *,
        max_value: int,
        decimal_separator: str = ",",
        grouping_separators: tuple[str, ...] = (".", " ", "\u00a0", "\u202f"),
        allow_positive_sign: bool = False,
        positive_word: str | None = None,
    ) -> str:
        """Convert explicitly marked EUR amounts using a language renderer.

        Unqualified dollar, yen, and other ambiguous symbols are never inferred
        here. Only ``€`` and the explicit ISO code ``EUR`` identify the unit.
        """

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            sign = sign_before or sign_after
            if sign == "+" and not allow_positive_sign:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = cls._parse_euro_amount(
                amount,
                max_value=max_value,
                decimal_separator=decimal_separator,
                grouping_separators=grouping_separators,
            )
            if parsed is None:
                return match.group()
            value, fraction = parsed
            words = render(value, fraction, sign in {"-", "−"})
            if sign == "+" and positive_word is not None:
                words = f"{positive_word} {words}"
            return words

        return cls._EURO_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_euro_amount(
        cls,
        token: str,
        *,
        max_value: int,
        decimal_separator: str = ",",
        grouping_separators: tuple[str, ...] = (".", " ", "\u00a0", "\u202f"),
        allow_positive_sign: bool = False,
    ) -> bool:
        """Check whether one entire explicit EUR token is safely supported."""
        match = cls._EURO_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        before = match.group("sign_before") or ""
        after = match.group("sign_after") or ""
        if before and after:
            return False
        if not allow_positive_sign and (before == "+" or after == "+"):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return (
            cls._parse_euro_amount(
                amount,
                max_value=max_value,
                decimal_separator=decimal_separator,
                grouping_separators=grouping_separators,
            )
            is not None
        )

    @staticmethod
    def _decimal_percent_expression_pattern(
        decimal_separators: tuple[str, ...],
        grouping_separators: tuple[str, ...] = (),
        allow_positive_sign: bool = False,
    ) -> regex.Pattern[str]:
        """Build shared bounded syntax for decimal and percent literals."""
        group_chars = "".join(dict.fromkeys(grouping_separators))
        grouped_integer = (
            rf"\d{{1,3}}(?:[{re.escape(group_chars)}]\d{{3}})+"
            if group_chars
            else r"(?!)"
        )
        decimal = "[" + "".join(re.escape(mark) for mark in decimal_separators) + "]"
        sign_pattern = r"[+\-−]?" if allow_positive_sign else r"[\-−]?"
        return regex.compile(
            rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−\u066b\u066c"
            rf"\uFE50\uFE52\uFE55\uFE63\uFF0C\uFF0E\uFF0D\uFF0F\uFF1A"
            rf"\p{{Sc}}\p{{Sm}}])"
            rf"(?P<sign>{sign_pattern})(?P<integer>(?:{grouped_integer}|\d+))"
            rf"(?:(?P<decimal>{decimal})(?P<fraction>\d+))?"
            rf"(?:[ \u00a0\u202f]*(?P<percent>[%％]))?"
            rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}:/+\-−\u066b\u066c"
            rf"\uFE50\uFE52\uFE55\uFE63\uFF0C\uFF0E\uFF0D\uFF0F\uFF1A"
            rf"\p{{Sc}}\p{{Sm}}]|"
            rf"[.,]\d)"
        )

    @staticmethod
    def _is_supported_decimal_percent_expression(
        token: str,
        *,
        max_value: int,
        decimal_separators: tuple[str, ...],
        grouping_separators: tuple[str, ...] = (),
        ambiguous_three_digit_fraction: bool = True,
        ambiguous_single_grouping_separator: bool = False,
        allow_positive_sign: bool = False,
    ) -> bool:
        """Validate one complete decimal/percent token against shared rules."""
        pattern = BaseNumberNormalizer._decimal_percent_expression_pattern(
            decimal_separators,
            grouping_separators,
            allow_positive_sign=allow_positive_sign,
        )
        match = pattern.fullmatch(token)
        if match is None:
            return False
        integer = match.group("integer")
        fraction = match.group("fraction")
        decimal_mark = match.group("decimal")
        group_chars = "".join(dict.fromkeys(grouping_separators))
        if decimal_mark is not None and decimal_mark in group_chars:
            # A locale may use a mark for grouping or for decimals, but a
            # single token cannot safely use the same mark for both roles.
            # For example, ``1.234.56`` must not be read as grouped 1,234.56.
            if decimal_mark in integer:
                return False
        if (
            ambiguous_single_grouping_separator
            and fraction is None
            and group_chars
            and integer.count(group_chars[0]) == 1
        ):
            return False
        if (
            fraction is not None
            and ambiguous_three_digit_fraction
            and len(fraction) == 3
        ):
            return False
        for separator in group_chars:
            integer = integer.replace(separator, "")
        try:
            digits = "".join(str(unicodedata.decimal(char)) for char in integer)
            if len(digits) > 1 and digits.startswith("0"):
                return False
            return int(digits) <= max_value
        except (ValueError, TypeError):
            return False

    @staticmethod
    def _replace_decimal_percent_expressions(
        text: str,
        spell_integer: Callable[[int], str],
        *,
        max_value: int,
        decimal_separator: str,
        alternate_decimal_separator: str | None = None,
        decimal_word: str,
        negative_word: str,
        positive_word: str | None = None,
        percent_words: str | Callable[[int], str],
        grouping_separators: tuple[str, ...] = (),
        fractional_reading: str = "digits",
        word_separator: str = " ",
        ambiguous_three_digit_fraction: bool = True,
        ambiguous_single_grouping_separator: bool = False,
    ) -> str:
        """Expand locale-configured decimal, negative, and percent literals.

        The helper owns syntax and boundaries only. Callers provide the
        language's cardinal renderer and spoken decimal, sign, and percent
        words. The fractional reading policy is configurable. Unsupported
        syntax and ambiguous three-digit fractions are preserved as complete
        expressions.

        Args:
            text: Source text containing numeric expressions.
            spell_integer: Language-specific renderer for a supported integer.
            max_value: Largest integer cardinal the renderer can produce.
            decimal_separator: Locale's decimal mark.
            alternate_decimal_separator: Another accepted decimal mark, when
                the language's notation permits one.
            decimal_word: Spoken decimal separator.
            negative_word: Spoken negative sign.
            positive_word: Spoken positive sign. If omitted, explicit positive
                signs are preserved instead of being mislabeled as negative.
            percent_words: Spoken percentage suffix, including its spacing, or
                a callback that selects the suffix from the integer value.
            grouping_separators: Explicit locale grouping marks. Only correctly
                grouped triplets are recognized.
            fractional_reading: ``"digits"`` reads every fractional digit
                separately; ``"cardinal"`` reads a nonzero fractional part as
                a cardinal. Fractions containing zero are read digitwise so
                their exact written precision is retained.
            word_separator: Separator between the integer, decimal marker,
                fractional reading, and negative sign. Languages such as Thai
                can use an empty separator for these compact numeric phrases.
            ambiguous_three_digit_fraction: Preserve a decimal whose fraction
                has exactly three digits because it may be grouped notation.
            ambiguous_single_grouping_separator: Preserve a grouped-looking
                integer containing one separator when it may also be a decimal.

        Returns:
            Text with validated expressions verbalized and all other text
            retained unchanged.
        """
        decimal_separators = (decimal_separator,) + (
            (alternate_decimal_separator,) if alternate_decimal_separator else ()
        )
        if any(len(separator) != 1 for separator in decimal_separators):
            raise ValueError("decimal separators must be one character each")
        if fractional_reading not in {"digits", "cardinal"}:
            raise ValueError("fractional_reading must be 'digits' or 'cardinal'")

        group_chars = "".join(dict.fromkeys(grouping_separators))
        pattern = BaseNumberNormalizer._decimal_percent_expression_pattern(
            decimal_separators,
            grouping_separators,
            allow_positive_sign=positive_word is not None,
        )
        group_pattern = (
            re.compile(rf"[{re.escape(group_chars)}]") if group_chars else None
        )

        def verbalize(match: regex.Match[str]) -> str:
            original = match.group(0)
            integer = match.group("integer")
            fraction = match.group("fraction")
            if (
                ambiguous_single_grouping_separator
                and fraction is None
                and group_chars
                and integer.count(group_chars[0]) == 1
            ):
                return original
            if (
                fraction is not None
                and ambiguous_three_digit_fraction
                and len(fraction) == 3
            ):
                return original
            if group_pattern is not None:
                integer = group_pattern.sub("", integer)
            digits = "".join(str(unicodedata.decimal(char)) for char in integer)
            if len(digits) > 1 and digits.startswith("0"):
                return original
            try:
                value = int(digits)
            except ValueError:
                return original
            if value > max_value:
                return original

            words = spell_integer(value)
            if fraction is not None:
                fraction_digits = "".join(
                    str(unicodedata.decimal(char)) for char in fraction
                )
                if not fraction_digits:
                    return original
                if fractional_reading == "cardinal" and "0" not in fraction_digits:
                    fractional_words = spell_integer(int(fraction_digits))
                else:
                    fractional_words = word_separator.join(
                        spell_integer(int(digit)) for digit in fraction_digits
                    )
                words += (
                    word_separator + decimal_word + word_separator + fractional_words
                )
            if match.group("percent") is not None:
                words += (
                    percent_words(value) if callable(percent_words) else percent_words
                )
            sign = match.group("sign")
            if sign in {"-", "−"}:
                words = negative_word + word_separator + words
            elif sign == "+":
                if positive_word is None:
                    return original
                words = positive_word + word_separator + words
            return words

        pieces: list[str] = []
        start = 0
        for match in pattern.finditer(text):
            pieces.append(text[start : match.start()])
            pieces.append(verbalize(match))
            start = match.end()
        pieces.append(text[start:])
        return "".join(pieces)

    @staticmethod
    def _unicode_sub(
        pattern: str,
        replacement: Callable[[regex.Match[str]], str],
        text: str,
    ) -> str:
        """Apply a number pattern whose ``\\w`` boundaries include marks.

        This preserves each language's existing character classes and
        punctuation policy while avoiding Python ``re``'s treatment of
        combining marks as non-word characters.

        Args:
            pattern: Unicode-compatible regular expression.
            replacement: Callback that renders one match.
            text: Source text to process.

        Returns:
            Text with matched spans replaced.
        """
        return regex.sub(pattern, replacement, text)

    @staticmethod
    def _replace_standalone_cardinal_digits(
        text: str,
        replacement: Callable[[regex.Match[str]], str],
        *,
        strict_punctuation: bool = False,
    ) -> str:
        """Replace standalone digits without splitting Unicode words.

        Python's standard ``re`` treats combining marks as non-word
        characters. A digit run after a decomposed word can therefore look
        standalone even though the mark belongs to that word. This shared
        boundary pattern includes Unicode marks and letters while retaining
        the existing protections for punctuation, number separators, and
        connector punctuation.

        Args:
            text: Text containing digit sequences.
            replacement: Callback that renders one matched digit sequence.
            strict_punctuation: Preserve the stricter legacy policy where a
                digit run adjacent to any period or comma remains unchanged.

        Returns:
            Text with eligible digit sequences replaced.
        """
        pattern = (
            BaseNumberNormalizer._STRICT_STANDALONE_CARDINAL_PATTERN
            if strict_punctuation
            else BaseNumberNormalizer._STANDALONE_CARDINAL_PATTERN
        )
        return pattern.sub(replacement, text)

    @staticmethod
    def _contains_sentence_boundary(text: str) -> bool:
        """Return whether text contains sentence-ending punctuation or a break."""
        return (
            any(mark in text for mark in ";\r\n\v\f\x1c\x1d\x1e\x85")
            or regex.search(r"\p{Sentence_Terminal}|\p{Zl}|\p{Zp}", text) is not None
        )

    @staticmethod
    def _sentence_start_offset(text: str, offset: int) -> int:
        """Return the first character after the last sentence boundary."""
        start = 0
        for match in regex.finditer(
            r"\p{Sentence_Terminal}|\p{Zl}|\p{Zp}|[;\r\n\v\f\x1c-\x1e\x85]",
            text[:offset],
        ):
            start = match.end()
        return start

    @staticmethod
    def _is_unsupported_number_symbol(char: str) -> bool:
        """Return whether ``char`` is an unsupported numeric sign or symbol."""
        return char in _UNSUPPORTED_ADJACENT_NUMBER_SYMBOLS or (
            unicodedata.category(char) in {"Sc", "Sm"}
        )

    @staticmethod
    def _has_adjacent_unsupported_number_symbol(
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
        *,
        preserve_slash: bool = True,
    ) -> bool:
        """Check whether a word-number span touches a sign or number symbol.

        Language parsers that do not support signed, currency, percentage, or
        symbol-attached expressions can use this shared boundary check. It
        examines the original source around token offsets, allowing the parser
        to preserve the expression without rewriting punctuation or spacing.
        It recognizes Unicode currency and mathematical-symbol categories;
        slash handling remains configurable because a slash may be a
        language-specific list separator or ratio marker.

        Args:
            text: Original input text.
            matches: Original word-token matches.
            start: First token index in the parsed number span.
            end: Exclusive token index after the span.

        Returns:
            Whether the span is directly adjacent to a protected symbol,
            allowing intervening whitespace.
        """
        return BaseNumberNormalizer._has_adjacent_unsupported_number_symbol_at_offsets(
            text,
            matches[start].start(),
            matches[end - 1].end(),
            preserve_slash=preserve_slash,
        )

    @staticmethod
    def _has_adjacent_unsupported_number_symbol_at_offsets(
        text: str, start: int, end: int, *, preserve_slash: bool = True
    ) -> bool:
        """Check for unsupported numeric symbols around an original-text span.

        Args:
            text: Original input text.
            start: Start offset of the candidate number.
            end: End offset of the candidate number.

        Returns:
            Whether a supported boundary symbol directly adjoins the span,
            allowing intervening whitespace.
        """
        before = text[:start].rstrip()
        after = text[end:].lstrip()
        return bool(
            (
                before
                and (preserve_slash or before[-1] != "/")
                and BaseNumberNormalizer._is_unsupported_number_symbol(before[-1])
            )
            or (
                after
                and (preserve_slash or after[0] != "/")
                and BaseNumberNormalizer._is_unsupported_number_symbol(after[0])
            )
        )

    @staticmethod
    def _has_adjacent_numeric_character(text: str, start: int, end: int) -> bool:
        """Check whether a word-number span is fused with a numeric character.

        Args:
            text: Original input text.
            start: Start offset of the candidate number.
            end: End offset of the candidate number.

        Returns:
            Whether a Unicode number character directly adjoins the span.
        """
        before = start - 1
        while before >= 0 and unicodedata.category(text[before]).startswith("M"):
            before -= 1
        after = end
        while after < len(text) and unicodedata.category(text[after]).startswith("M"):
            after += 1
        return (before >= 0 and unicodedata.category(text[before]).startswith("N")) or (
            after < len(text) and unicodedata.category(text[after]).startswith("N")
        )

    @staticmethod
    def protect_unsupported_numbers(
        text: str,
        supported_pattern: regex.Pattern[str] | Callable[[str], bool] | None = None,
        currency_markers: tuple[str, ...] | None = None,
        additional_pattern: regex.Pattern[str] | None = None,
    ) -> tuple[str, list[str]]:
        """Shield numeric expressions outside the validated cardinal-integer scope.

        Args:
            text: Text that may contain decimals, dates, times, signed numbers,
                scientific notation, grouped numbers, or currency and percent
                expressions.
            supported_pattern: Optional full-token pattern or predicate for
                rich expressions that this number normalizer can process.
            currency_markers: Retained for API compatibility. Unsupported
                formatted expressions are shielded regardless of this value;
                plain integer tokens remain available to the language-specific
                cardinal scanner.
            additional_pattern: Optional language-specific pattern for
                unsupported expressions not covered by the shared syntax.

        Returns:
            Text with placeholders and the original-expression list to retain
            for restoration. The returned list carries placeholder metadata.

        Raises:
            ValueError: If no unused private-use character remains for a marker.
        """
        originals = _ProtectedNumbers()
        occupied = set(text)
        available = (
            chr(code)
            for start, stop in (
                (0xE000, 0xF900),
                (0xF0000, 0xFFFFE),
                (0x100000, 0x10FFFE),
            )
            for code in range(start, stop)
            if chr(code) not in occupied
        )

        def protect_token(token: str) -> str:
            try:
                marker = next(available)
            except StopIteration as error:
                raise ValueError(
                    "no unused private-use characters remain for number protection"
                ) from error
            originals.append(token)
            originals.markers.append(marker)
            return marker

        def shield(match: regex.Match[str]) -> str:
            token = match.group(0)
            # Ordinary spaces commonly separate successive spoken cardinals
            # in transcripts (for example, a list ``31 100``). Preserve the
            # individual runs for the language-specific cardinal scanner.
            # Nonbreaking and narrow spaces remain eligible locale grouping
            # separators and are protected when that grouped form is invalid.
            ordinary_spaced_sequence = regex.fullmatch(r"\p{Nd}+(?: \p{Nd}+)+", token)
            if token.isdigit():
                # Zero-padded runs can be identifiers, codes, or phone-number
                # fragments. Keep them intact instead of treating them as
                # ordinary cardinal integers.
                if (
                    len(token) > 1
                    and unicodedata.category(token[0]) == "Nd"
                    and unicodedata.decimal(token[0]) == 0
                ):
                    return protect_token(token)
                return token
            if (
                ordinary_spaced_sequence is not None
                and additional_pattern is not None
                and additional_pattern.fullmatch(token) is not None
            ):
                # Let language-specific syntax validators distinguish a
                # malformed grouped number from separate ordinary cardinals.
                if supported_pattern is not None:
                    is_supported = (
                        supported_pattern(token)
                        if callable(supported_pattern)
                        else supported_pattern.fullmatch(token) is not None
                    )
                    if is_supported:
                        return token
                return protect_token(token)
            if ordinary_spaced_sequence is not None:
                return token
            if supported_pattern is not None:
                is_supported = (
                    supported_pattern(token)
                    if callable(supported_pattern)
                    else supported_pattern.fullmatch(token) is not None
                )
                if is_supported:
                    return token
            return protect_token(token)

        pattern = UNSUPPORTED_NUMBER_PATTERN
        if additional_pattern is not None:
            pattern = regex.compile(
                rf"(?:{additional_pattern.pattern}|"
                rf"{_SCIENTIFIC_CANDIDATE_PATTERN.pattern}|{UNSUPPORTED_NUMBER_PATTERN.pattern})",
                flags=UNSUPPORTED_NUMBER_PATTERN.flags
                | additional_pattern.flags
                | regex.POSIX,
            )
        return pattern.sub(shield, text), originals

    @staticmethod
    def restore_protected_numbers(text: str, originals: list[str]) -> str:
        """Restore expressions shielded by :meth:`protect_unsupported_numbers`.

        Args:
            text: Text containing private-use number placeholders.
            originals: Original-expression list returned by the protection
                method. Retain the returned object, which carries placeholder
                metadata. Plain lists using the legacy markers are also accepted.

        Returns:
            Text with the original expressions restored.
        """
        if isinstance(originals, _ProtectedNumbers):
            return text.translate(
                {
                    ord(marker): original
                    for marker, original in zip(originals.markers, originals)
                }
            )

        def restore_legacy(match: re.Match[str]) -> str:
            index = ord(match.group(1)) - 0xE100
            return originals[index] if 0 <= index < len(originals) else match.group()

        return re.sub("\ue000(.)\ue001", restore_legacy, text, flags=re.DOTALL)


class WordToDigitsNumberNormalizer(BaseNumberNormalizer):
    """Base interface for converters that turn number words into digits.

    Attributes:
        max_value: Largest cardinal integer supported, if the range is bounded.
        currency_ambiguity_policy: ``legacy`` preserves existing currency
            parsing; ``conservative`` is accepted only by implementations that
            validate currency-versus-measurement ambiguity.
    """

    _COMMON_WORD_TO_DIGITS_POLICIES = {
        "currency_ambiguity_policy": ("legacy", {"legacy", "conservative"}),
    }

    def __init__(self, *, currency_ambiguity_policy: str = "legacy") -> None:
        if currency_ambiguity_policy not in {"legacy", "conservative"}:
            raise ValueError(
                "currency_ambiguity_policy must be 'legacy' or 'conservative'"
            )
        self.currency_ambiguity_policy = currency_ambiguity_policy

    def __init_subclass__(cls, **kwargs) -> None:
        """Expose common word-to-digit policies without changing old constructors.

        Concrete language classes have historically implemented constructors
        independently. This adapter consumes the new keyword-only policies,
        preserves every existing positional argument, and stores validated
        values on the instance. Language implementations can then opt into a
        policy without forcing unrelated languages to change their APIs.
        """
        super().__init_subclass__(**kwargs)
        if cls.__module__.endswith("english_number_normalizers"):
            return
        original_init = cls.__dict__.get("__init__", cls.__init__)
        if not getattr(original_init, "_common_policy_adapter", False):

            @wraps(original_init)
            def init_with_common_policies(self, *args, **init_kwargs):
                policies = {}
                for name, (
                    default,
                    choices,
                ) in self._COMMON_WORD_TO_DIGITS_POLICIES.items():
                    value = init_kwargs.pop(name, default)
                    if value not in choices:
                        raise ValueError(f"{name} must be one of {sorted(choices)}")
                    policies[name] = value
                original_init(self, *args, **init_kwargs)
                for name, value in policies.items():
                    setattr(self, name, value)

            init_with_common_policies._common_policy_adapter = True
            _extend_constructor_signature(
                cls,
                init_with_common_policies,
                cls._COMMON_WORD_TO_DIGITS_POLICIES,
            )
            cls.__init__ = init_with_common_policies

        original_call = cls.__dict__.get("__call__")
        if original_call is None or getattr(
            original_call, "_ambiguity_policy_guard", False
        ):
            return

        @wraps(original_call)
        def call_with_ambiguity_policy(self, text: str) -> str:
            if getattr(
                self, "currency_ambiguity_policy", "legacy"
            ) == "conservative" and not getattr(
                self, "_supports_conservative_currency_ambiguity", False
            ):
                raise NotImplementedError(
                    f"{type(self).__name__} does not implement conservative "
                    "currency-versus-measurement disambiguation"
                )
            return original_call(self, text)

        call_with_ambiguity_policy._ambiguity_policy_guard = True
        cls.__call__ = call_with_ambiguity_policy

    def canonicalize_number_words(self, text: str) -> str:
        """Canonicalize supported number-word variants when implemented.

        This explicit operation is kept separate from ordinary conversion.
        Concrete language classes must override it when they have a validated
        canonical renderer; the base method fails clearly rather than silently
        returning text that was not canonicalized.

        Args:
            text: Text containing number words.

        Raises:
            NotImplementedError: When the language has no canonicalizer yet.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement number-word canonicalization"
        )

    def __call__(self, text: str) -> str:
        """Convert supported number words to digits.

        Args:
            text: Text that may contain number words.

        Returns:
            Text with supported number expressions converted to digits.
        """
        raise NotImplementedError


class DigitsToWordsNumberNormalizer(BaseNumberNormalizer):
    """Base interface for converters that turn digits into number words.

    Attributes:
        max_value: Largest cardinal integer supported, if the range is bounded.
        measurement_mode: ``preserve`` or ``verbalize``.
        range_mode: ``preserve`` or the language's configured range reading.
        date_order: Input date interpretation, or ``None`` when unspecified.
        time_mode: ``preserve``, ``12_hour``, or ``24_hour``.
        fraction_mode: ``preserve`` or ``common``.
        year_mode: ``preserve`` or ``contextual``.
        digit_sequence_mode: ``cardinal`` or ``digits``.
        lowercase_generated_units: Whether generated lexical unit names use
            lowercase where appropriate.
    """

    _COMMON_DIGITS_TO_WORDS_POLICIES = {
        "measurement_mode": ("preserve", {"preserve", "verbalize"}),
        "range_mode": ("preserve", {"preserve", "to"}),
        "date_order": (None, {None, "YMD", "MDY", "DMY"}),
        "time_mode": ("preserve", {"preserve", "12_hour", "24_hour"}),
        "fraction_mode": ("preserve", {"preserve", "common"}),
        "year_mode": ("preserve", {"preserve", "contextual"}),
        "digit_sequence_mode": ("cardinal", {"cardinal", "digits"}),
        "lowercase_generated_units": (False, {True, False}),
    }

    # A language class opts in only after implementing the corresponding
    # language-specific renderer. Defaults make enabled options fail clearly.
    _implemented_structured_modes: frozenset[str] = frozenset()

    def __init__(
        self,
        *,
        measurement_mode: str = "preserve",
        range_mode: str = "preserve",
        date_order: str | None = None,
        time_mode: str = "preserve",
        fraction_mode: str = "preserve",
        year_mode: str = "preserve",
        digit_sequence_mode: str = "cardinal",
        lowercase_generated_units: bool = False,
    ) -> None:
        policies = {
            "measurement_mode": measurement_mode,
            "range_mode": range_mode,
            "date_order": date_order,
            "time_mode": time_mode,
            "fraction_mode": fraction_mode,
            "year_mode": year_mode,
            "digit_sequence_mode": digit_sequence_mode,
            "lowercase_generated_units": lowercase_generated_units,
        }
        for name, value in policies.items():
            default, choices = self._COMMON_DIGITS_TO_WORDS_POLICIES[name]
            if value not in choices:
                raise ValueError(f"{name} must be one of {sorted(map(str, choices))}")
            setattr(self, name, value)

    def __init_subclass__(cls, **kwargs) -> None:
        """Preserve currency arithmetic before language-specific conversion.

        Currency amount renderers run before their language-specific unsupported
        expression checks in some implementations. Guarding the public call at
        this shared boundary prevents those renderers from partially converting
        an arithmetic expression such as ``EUR 1+2``.
        """
        super().__init_subclass__(**kwargs)
        if not cls.__module__.endswith("english_number_normalizers"):
            original_init = cls.__dict__.get("__init__", cls.__init__)
            if not getattr(original_init, "_common_policy_adapter", False):

                @wraps(original_init)
                def init_with_common_policies(self, *args, **init_kwargs):
                    policies = {}
                    for name, (
                        default,
                        choices,
                    ) in self._COMMON_DIGITS_TO_WORDS_POLICIES.items():
                        value = init_kwargs.pop(name, default)
                        if value not in choices:
                            raise ValueError(
                                f"{name} must be one of {sorted(map(str, choices))}"
                            )
                        policies[name] = value
                    original_init(self, *args, **init_kwargs)
                    for name, value in policies.items():
                        setattr(self, name, value)

                init_with_common_policies._common_policy_adapter = True
                _extend_constructor_signature(
                    cls,
                    init_with_common_policies,
                    cls._COMMON_DIGITS_TO_WORDS_POLICIES,
                )
                cls.__init__ = init_with_common_policies

            original_policy_call = cls.__dict__.get("__call__")
            if original_policy_call is not None and not getattr(
                original_policy_call, "_structured_policy_guard", False
            ):

                @wraps(original_policy_call)
                def call_with_policy_guard(self, text: str) -> str:
                    for name, (
                        default,
                        _,
                    ) in self._COMMON_DIGITS_TO_WORDS_POLICIES.items():
                        value = getattr(self, name, default)
                        mode_key = name if name != "date_order" else "date"
                        if name == "digit_sequence_mode":
                            continue
                        if (
                            value != default
                            and mode_key not in self._implemented_structured_modes
                        ):
                            raise NotImplementedError(
                                f"{type(self).__name__} does not implement "
                                f"{name}={value!r}"
                            )
                    if getattr(self, "digit_sequence_mode", "cardinal") == "digits":
                        text = _verbalize_isolated_digit_runs(text, self)
                    return original_policy_call(self, text)

                call_with_policy_guard._structured_policy_guard = True
                cls.__call__ = call_with_policy_guard

        converter = cls.__dict__.get("__call__")
        if converter is None or getattr(converter, "_currency_arithmetic_guard", False):
            return

        @wraps(converter)
        def guarded_call(self, text: str) -> str:
            text, protected = BaseNumberNormalizer.protect_currency_arithmetic(
                text,
                rf"(?:{_KNOWN_CURRENCY_IDENTIFIERS}|{_CURRENCY_SYMBOL_PATTERN})",
            )
            text, conflicting_signs = (
                BaseNumberNormalizer.protect_invalid_numeric_candidates(text)
            )
            protected = BaseNumberNormalizer.merge_protected_numbers(
                protected, conflicting_signs
            )
            text, conflicting_currencies = (
                BaseNumberNormalizer.protect_conflicting_currency_markers(text)
            )
            protected = BaseNumberNormalizer.merge_protected_numbers(
                protected, conflicting_currencies
            )
            max_value = getattr(self, "max_value", None)
            if not isinstance(max_value, int):
                max_value = 999_999_999_999
            text, scientific_protected = (
                BaseNumberNormalizer.protect_invalid_scientific_expressions(
                    text, max_value=max_value
                )
            )
            protected = BaseNumberNormalizer.merge_protected_numbers(
                protected, scientific_protected
            )
            result = converter(self, text)
            return BaseNumberNormalizer.restore_protected_numbers(result, protected)

        guarded_call._currency_arithmetic_guard = True
        cls.__call__ = guarded_call

    def __call__(self, text: str) -> str:
        """Convert supported digits to number words.

        Args:
            text: Text that may contain numeric expressions.

        Returns:
            Text with supported numeric expressions converted to words.
        """
        raise NotImplementedError


class WordTokenToDigitsNumberNormalizer(WordToDigitsNumberNormalizer):
    """Shared span replacement for forward converters with explicit grammars.

    Language subclasses implement :meth:`_parse_number_words` with their own
    lexical and compositional rules. This class does not inspect or instantiate
    the paired reverse normalizer.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words class for API metadata.
        max_value: Largest integer the language parser accepts, if bounded.
        _unsupported_number_prefix_words: Language-specific words that signal
            a number outside the supported cardinal scope before the number.
        _unsupported_number_context_words: Language-specific words that signal
            an unsupported numeric construction before or after the number.
        _preserve_slash_in_number_context: Whether slash-adjacent cardinals
            remain unchanged as potentially unsupported fractions or ratios.
        _WORD_PATTERN: Unicode word tokenizer used to preserve source offsets.
    """

    digits_to_words_normalizer_class: type[BaseNumberNormalizer] | None = None
    max_value: int | None = None
    _zero_words: frozenset[str] = frozenset()
    _unsupported_number_prefix_words: frozenset[str] = frozenset()
    _unsupported_number_context_words: frozenset[str] = frozenset()
    _preserve_slash_in_number_context = True
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+")

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one number expression beginning at ``start``.

        Args:
            words: Case-folded word tokens from a punctuation-delimited span.
            start: Index of the first token to parse.

        Returns:
            The parsed integer and index after the final consumed token, or
            ``None`` when the token at ``start`` cannot begin a number.
        """
        raise NotImplementedError

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether ``word`` belongs to a numeric expression.

        Subclasses use this to prevent malformed adjacent number words from
        being partially converted as separate valid values.
        """
        return False

    @classmethod
    def _is_number_linker(cls, word: str) -> bool:
        """Return whether ``word`` can link components of a number expression.

        Most parsers include permitted conjunctions in ``_is_number_word``.
        Languages whose productive linker is not itself a number word may
        override this hook so malformed expressions are not partially parsed.
        """
        return False

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        """Return whether ``word`` can begin a number expression."""
        return cls._is_number_word(word)

    @classmethod
    def _can_start_number_at(cls, words: list[str], start: int) -> bool:
        """Check number-start eligibility with the following tokens available.

        Languages with ambiguous standalone numeral words may override this
        hook to control malformed-token skipping without losing compound forms.
        """
        return start < len(words) and cls._can_start_number(words[start])

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        """Allow a parsed span whose first token is contextually ambiguous."""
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
        """Reject spans adjacent to language-specific unsupported contexts.

        Subclasses declare exact prefix and context words for unsupported
        constructions; this shared check keeps both sides of an expression
        unchanged without imposing one language's grammar on another.

        Args:
            text: Original input text.
            matches: Original token matches with source offsets.
            words: Normalized word tokens.
            start: First token index of the parsed number.
            end: Exclusive token index after the parsed number.

        Returns:
            Whether this parsed span is safe to normalize in context.
        """
        if not cls._accept_number_span_at(words, start):
            return False
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if previous in cls._unsupported_number_prefix_words:
            return False
        if previous in cls._unsupported_number_context_words:
            return False
        if following in cls._unsupported_number_context_words:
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
        """Return whether a parsed span has an ambiguous currency/unit context."""
        return False

    @classmethod
    def _previous_word_in_sentence(
        cls, text: str, matches: list[re.Match[str]], start: int
    ) -> str | None:
        """Return the preceding token unless sentence punctuation separates it.

        Args:
            text: Original input text.
            matches: Original word-token matches with source offsets.
            start: Index of the first token in the candidate number span.

        Returns:
            The normalized immediately preceding word, or ``None`` when there
            is no preceding word in the same sentence.
        """
        if not start:
            return None
        gap = text[matches[start - 1].end() : matches[start].start()]
        if cls._contains_sentence_boundary(gap):
            return None
        return cls._normalize_word(matches[start - 1].group())

    @classmethod
    def _following_word_in_sentence(
        cls, text: str, matches: list[re.Match[str]], end: int
    ) -> str | None:
        """Return the following token unless sentence punctuation separates it.

        Args:
            text: Original input text.
            matches: Original word-token matches with source offsets.
            end: Exclusive end index of the candidate number span.

        Returns:
            The normalized immediately following word, or ``None`` when there
            is no following word in the same sentence.
        """
        if end >= len(matches):
            return None
        gap = text[matches[end - 1].end() : matches[end].start()]
        if cls._contains_sentence_boundary(gap):
            return None
        return cls._normalize_word(matches[end].group())

    @staticmethod
    def _tokens_share_sentence(
        text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Return whether tokens from ``start`` through ``end`` share a sentence.

        Args:
            text: Original input text.
            matches: Original word-token matches with source offsets.
            start: Index of the first token in the interval.
            end: Index of the last token in the interval.

        Returns:
            Whether no sentence-ending punctuation occurs between the tokens.
        """
        if start < 0 or end >= len(matches) or end < start:
            return False
        if start == end:
            return True
        gap = text[matches[start].end() : matches[end].start()]
        return not BaseNumberNormalizer._contains_sentence_boundary(gap)

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        """Check whether a language-specific token separates adjacent numbers.

        Args:
            words: Normalized tokens from the input text.
            start: First token index of the parsed number.
            end: Index of the next token after the parsed number.

        Returns:
            Whether the next number-word token begins an independent expression.
        """
        return False

    @classmethod
    def _is_number_boundary_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Check a token boundary when the original separator is available."""
        return cls._is_number_boundary(words, start, end)

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Normalize one token for language-specific grammar matching."""
        return unicodedata.normalize("NFC", word.lower())

    @classmethod
    def _is_joinable_gap(cls, gap: str) -> bool:
        """Return whether adjacent tokens may belong to one expression."""
        return bool(gap) and gap.isspace() and not cls._contains_sentence_boundary(gap)

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Validate source separators in a parsed span.

        Most language grammars can be expressed over word tokens alone. A
        language whose orthography assigns meaning to the separators between
        those tokens can override this hook while the framework retains the
        original source offsets.

        Args:
            text: Original input text.
            matches: Original word-token matches.
            start: First token index in the parsed span.
            end: Exclusive token index in the parsed span.

        Returns:
            Whether the source spelling is valid for this parsed expression.
        """
        return True

    @classmethod
    def _replacement_offsets(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> tuple[int, int]:
        """Return the original-text slice replaced by a parsed number span.

        Args:
            text: Original input text.
            matches: Original word-token matches.
            start: First token index in the parsed span.
            end: Exclusive token index in the parsed span.

        Returns:
            Start and end character offsets for the replacement.
        """
        return matches[start].start(), matches[end - 1].end()

    def _has_embedded_number_fragment(
        self,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
        stop: int,
    ) -> int | None:
        """Detect a parsed span that is only part of a larger embedded numeral.

        A mixed-script token can hide the first or last number word from the
        scanner (for example, ``x twenty and three`` or ``twenty threex``).
        Reparse the connected words with the numeric edge of that token exposed;
        if the language grammar accepts the complete expression, preserve it
        instead of converting only the visible middle or end.
        """
        # The token before the candidate may have a nonnumeric prefix, followed
        # by number words and language-specific linkers.
        previous = start - 1
        while previous >= 0:
            gap = text[matches[previous].end() : matches[previous + 1].start()]
            if not self._is_joinable_gap(gap):
                break
            word = words[previous]
            for split in range(1, len(word)):
                fragment = word[split:]
                if not self._is_number_word(fragment):
                    continue
                expression = [fragment, *words[previous + 1 : end]]
                parsed = self._parse_number_words(expression, 0)
                if parsed is not None and parsed[1] == len(expression):
                    return end
            if not (self._is_number_word(word) or self._is_number_linker(word)):
                break
            previous -= 1

        # The token after the candidate may contain a nonnumeric suffix after
        # the remaining number word. Check the full connected expression.
        following = end
        while following < stop:
            for split in range(1, len(words[following])):
                fragment = words[following][:split]
                if not self._is_number_word(fragment):
                    continue
                expression = [*words[start:end], *words[end:following], fragment]
                parsed = self._parse_number_words(expression, 0)
                if parsed is not None and parsed[1] == len(expression):
                    return following + 1
            if not (
                self._is_number_word(words[following])
                or self._is_number_linker(words[following])
            ):
                break
            if following + 1 >= stop:
                break
            gap = text[matches[following].end() : matches[following + 1].start()]
            if not self._is_joinable_gap(gap):
                break
            following += 1
        return None

    def _canonical_digits_to_words_renderer(self) -> DigitsToWordsNumberNormalizer:
        """Build the paired renderer with settings shared by both directions."""
        renderer_class = self.digits_to_words_normalizer_class
        if renderer_class is None:
            raise NotImplementedError(
                f"{type(self).__name__} has no paired digits-to-words normalizer"
            )
        kwargs = {}
        for name, parameter in signature(renderer_class).parameters.items():
            if parameter.kind in {
                Parameter.VAR_POSITIONAL,
                Parameter.VAR_KEYWORD,
            }:
                continue
            if hasattr(self, name):
                kwargs[name] = deepcopy(getattr(self, name))
            elif parameter.default is Parameter.empty:
                raise NotImplementedError(
                    f"{type(self).__name__} cannot preserve required renderer "
                    f"setting {name!r} during number-word canonicalization"
                )
        return renderer_class(**kwargs)

    def canonicalize_number_words(self, text: str) -> str:
        """Render each validated number-word span in the paired canonical form.

        The parser is the same language-specific grammar used by ordinary
        word-to-digit conversion. Each parsed value is rendered independently
        by its paired digit-to-word normalizer; surrounding text is never sent
        through either converter.

        Args:
            text: Text containing number words and ordinary surrounding text.

        Returns:
            Text with supported numeric word spans rendered canonically.
        """
        renderer = self._canonical_digits_to_words_renderer()
        matches = list(self._WORD_PATTERN.finditer(text))
        words = [self._normalize_word(match.group()) for match in matches]
        span_ends = [len(matches)] * len(matches)
        for index in range(len(matches) - 2, -1, -1):
            gap = text[matches[index].end() : matches[index + 1].start()]
            span_ends[index] = (
                span_ends[index + 1] if self._is_joinable_gap(gap) else index + 1
            )

        replacements = []
        start = 0
        while start < len(matches):
            stop = span_ends[start]
            parsed = self._parse_number_words(words[:stop], start)
            if parsed is None:
                start += 1
                continue
            value, end = parsed
            if end <= start or end > stop:
                raise ValueError(
                    f"{type(self).__name__} returned an invalid token span"
                )
            if self._preserve_conservative_currency_ambiguity(
                text, matches, words[:stop], start, end
            ):
                record_event(
                    "ambiguous_expression_preserved",
                    "non_english_word_canonicalization",
                    "currency_measurement_ambiguity",
                    " ".join(match.group() for match in matches[start:end]),
                    reason="Preserved a number word with unresolved currency/unit meaning.",
                )
                start = end
                continue
            if not self._accept_number_span_in_text(
                text, matches, words[:stop], start, end
            ):
                start = end
                continue
            if self._has_adjacent_unsupported_number_symbol(
                text,
                matches,
                start,
                end,
                preserve_slash=self._preserve_slash_in_number_context,
            ) or self._has_adjacent_numeric_character(
                text,
                matches[start].start(),
                matches[end - 1].end(),
            ):
                start = end
                continue
            embedded_end = self._has_embedded_number_fragment(
                text, matches, words, start, end, stop
            )
            if embedded_end is not None:
                start = embedded_end
                continue
            if end - start > 1 and any(
                words[index] in type(self)._zero_words for index in range(start, end)
            ):
                start = end
                continue
            if not self._is_valid_number_span(text, matches, start, end):
                start = end
                continue
            if (
                end < stop
                and self._is_number_word(words[end])
                and not self._is_number_boundary_in_text(
                    text, matches, words, start, end
                )
            ):
                start = end + 1
                continue
            if value < 0 or (self.max_value is not None and value > self.max_value):
                start = end
                continue
            replace_start, replace_end = self._replacement_offsets(
                text, matches, start, end
            )
            if (
                replace_start < 0
                or replace_start > matches[start].end()
                or replace_end < matches[end - 1].end()
                or replace_end > len(text)
                or replace_start > replace_end
            ):
                raise ValueError(
                    f"{type(self).__name__} returned invalid replacement offsets"
                )
            source = text[replace_start:replace_end]
            canonical = renderer(str(value))
            if regex.search(r"\p{Nd}", canonical):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "non_english_word_canonicalization",
                    "canonical_renderer_unsupported_value",
                    source,
                    reason="The paired renderer did not verbalize the parsed value.",
                )
                start = end
                continue
            replacements.append((replace_start, replace_end, canonical))
            record_event(
                "numeric_expression_normalized",
                "non_english_word_canonicalization",
                "number_word_canonicalization",
                source,
                canonical,
                reason="Canonicalized a parsed number-word span with its paired renderer.",
            )
            start = end

        for begin, end, canonical in reversed(replacements):
            text = text[:begin] + canonical + text[end:]
        return text

    def __call__(self, text: str) -> str:
        """Replace recognized number-word spans and preserve surrounding text.

        Args:
            text: Text containing number words and ordinary surrounding text.

        Returns:
            Text with recognized number expressions replaced by digits.
        """
        matches = list(self._WORD_PATTERN.finditer(text))
        # Lowercase without Unicode casefolding: casefold can merge meaningful
        # letter distinctions (for example German ß and ss).
        # Normalize parser tokens while retaining the original match offsets
        # and slices. This lets composed/decomposed spellings match the same
        # language vocabulary without rewriting surrounding source text.
        words = [self._normalize_word(match.group()) for match in matches]
        span_ends = [len(matches)] * len(matches)
        for index in range(len(matches) - 2, -1, -1):
            gap = text[matches[index].end() : matches[index + 1].start()]
            span_ends[index] = (
                span_ends[index + 1] if self._is_joinable_gap(gap) else index + 1
            )

        replacements = []
        start = 0
        cached_stop = -1
        cached_words: list[str] = []
        while start < len(matches):
            # A parser may join words separated by whitespace only. Punctuation,
            # hyphens, and symbols delimit separate expressions. Cache the
            # prefix for this span because multiple numeric tokens may be tried
            # before the scan reaches its boundary.
            stop = span_ends[start]
            if stop != cached_stop:
                cached_words = words[:stop]
                cached_stop = stop
            span_words = cached_words
            parsed = self._parse_number_words(span_words, start)
            if parsed is not None:
                candidate_end = parsed[1]
                if self._preserve_conservative_currency_ambiguity(
                    text, matches, span_words, start, candidate_end
                ) or not self._accept_number_span_in_text(
                    text, matches, span_words, start, candidate_end
                ):
                    parsed = None
                elif (
                    start < candidate_end <= stop
                    and self._has_adjacent_unsupported_number_symbol(
                        text,
                        matches,
                        start,
                        candidate_end,
                        preserve_slash=self._preserve_slash_in_number_context,
                    )
                ):
                    # The parser has identified the full numeric expression,
                    # but a surrounding context makes it unsupported. Advance
                    # past that expression so a suffix cannot be converted as
                    # a misleading partial value.
                    start = candidate_end
                    continue
                elif (
                    start < candidate_end <= stop
                    and self._has_adjacent_numeric_character(
                        text, matches[start].start(), matches[candidate_end - 1].end()
                    )
                ):
                    # Do not partially rewrite a fused word-and-digit sequence
                    # as if the two scripts formed an ordinary text boundary.
                    start = candidate_end
                    continue
            if parsed is None:
                if self._is_number_word(words[start]) and self._can_start_number_at(
                    span_words, start
                ):
                    while (
                        start + 1 < stop
                        and self._is_number_word(words[start + 1])
                        and not self._is_number_boundary_in_text(
                            text, matches, words, start, start + 1
                        )
                    ):
                        start += 1
                    start += 1
                    continue
                start += 1
                continue
            value, end = parsed
            if end <= start or end > stop:
                raise ValueError(
                    f"{type(self).__name__} returned an invalid token span"
                )
            embedded_end = self._has_embedded_number_fragment(
                text, matches, words, start, end, stop
            )
            if embedded_end is not None:
                start = embedded_end
                continue
            if end - start > 1 and any(
                words[index] in type(self)._zero_words for index in range(start, end)
            ):
                # A language can opt in with its explicitly supported zero
                # lexemes. A zero within a multiword cardinal is not treated
                # as an empty remainder; preserve the complete adjacent number
                # run rather than rewriting only one of its components.
                skip_end = end
                while (
                    skip_end < stop
                    and type(self)._is_number_word(words[skip_end])
                    and not type(self)._is_number_boundary_in_text(
                        text, matches, words, start, skip_end
                    )
                ):
                    skip_end += 1
                start = skip_end
                continue
            if not self._is_valid_number_span(text, matches, start, end):
                start = end
                continue
            if (
                end < stop
                and self._is_number_word(words[end])
                and not self._is_number_boundary_in_text(
                    text, matches, words, start, end
                )
            ):
                while end < stop and self._is_number_word(words[end]):
                    end += 1
                start = end
                continue
            if value < 0 or (self.max_value is not None and value > self.max_value):
                start = end
                continue
            replace_start, replace_end = self._replacement_offsets(
                text, matches, start, end
            )
            if (
                replace_start < 0
                or replace_start > matches[start].end()
                or replace_end < matches[end - 1].end()
                or replace_end > len(text)
                or replace_start > replace_end
            ):
                raise ValueError(
                    f"{type(self).__name__} returned invalid replacement offsets"
                )
            replacements.append((replace_start, replace_end, str(value)))
            start = end

        for begin, end, value in reversed(replacements):
            text = text[:begin] + value + text[end:]
        return text


class CharacterToDigitsNumberNormalizer(WordToDigitsNumberNormalizer):
    """Shared span replacement for numerals written without word spaces.

    This framework is intended for scripts whose numeric expressions run
    directly into surrounding text. Subclasses define candidate characters,
    the language grammar for one maximal candidate span, and safe boundaries.

    Attributes:
        max_value: Largest integer the language parser accepts, if bounded.
    """

    max_value: int | None = None

    @classmethod
    def _is_number_character(cls, char: str) -> bool:
        """Return whether a character can occur in a number expression."""
        return False

    @classmethod
    def _is_number_joiner(cls, char: str) -> bool:
        """Return whether a character can join adjacent number characters.

        Some scripts use an invisible character between components of one
        numeric expression. Subclasses may opt in to such a character; the
        scanner accepts it only when number characters surround it.
        """
        return False

    @classmethod
    def _parse_number_characters(cls, text: str, start: int, end: int) -> int | None:
        """Parse one maximal number-character span, returning its value."""
        raise NotImplementedError

    @classmethod
    def _is_valid_number_span(cls, text: str, start: int, end: int) -> bool:
        """Check the original-text context around a candidate numeric span."""
        return True

    def __call__(self, text: str) -> str:
        """Replace supported character-level numeric expressions in text.

        Args:
            text: Text containing compact number expressions.

        Returns:
            Text with supported numeric expressions replaced by digits.
        """
        replacements = []
        position = 0
        while position < len(text):
            if not self._is_number_character(text[position]):
                position += 1
                continue
            start = position
            position += 1
            while position < len(text):
                if self._is_number_character(text[position]):
                    position += 1
                    continue
                if self._is_number_joiner(text[position]) and position > start:
                    joiner_end = position + 1
                    while joiner_end < len(text) and self._is_number_joiner(
                        text[joiner_end]
                    ):
                        joiner_end += 1
                    if joiner_end < len(text) and self._is_number_character(
                        text[joiner_end]
                    ):
                        position = joiner_end
                        continue
                break
            end = position
            value = self._parse_number_characters(text, start, end)
            if (
                value is None
                or value < 0
                or (self.max_value is not None and value > self.max_value)
                or not self._is_valid_number_span(text, start, end)
                or self._has_adjacent_numeric_character(text, start, end)
                or self._has_adjacent_unsupported_number_symbol_at_offsets(
                    text, start, end, preserve_slash=False
                )
            ):
                continue
            replacements.append((start, end, str(value)))

        for start, end, value in reversed(replacements):
            text = text[:start] + value + text[end:]
        return text

    def canonicalize_number_words(self, text: str) -> str:
        """Canonicalize compact script numerals with the paired renderer.

        Args:
            text: Text containing compact number expressions.

        Returns:
            Text with validated number expressions rendered canonically.
        """
        renderer_class = self.digits_to_words_normalizer_class
        if renderer_class is None:
            raise NotImplementedError(
                f"{type(self).__name__} has no paired digits-to-words normalizer"
            )
        kwargs = {}
        for name, parameter in signature(renderer_class).parameters.items():
            if parameter.kind in {
                Parameter.VAR_POSITIONAL,
                Parameter.VAR_KEYWORD,
            }:
                continue
            if hasattr(self, name):
                kwargs[name] = deepcopy(getattr(self, name))
            elif parameter.default is Parameter.empty:
                raise NotImplementedError(
                    f"{type(self).__name__} cannot preserve required renderer "
                    f"setting {name!r} during number-word canonicalization"
                )
        renderer = renderer_class(**kwargs)

        replacements = []
        position = 0
        while position < len(text):
            if not self._is_number_character(text[position]):
                position += 1
                continue
            start = position
            position += 1
            while position < len(text):
                if self._is_number_character(text[position]):
                    position += 1
                    continue
                if self._is_number_joiner(text[position]) and position > start:
                    joiner_end = position + 1
                    while joiner_end < len(text) and self._is_number_joiner(
                        text[joiner_end]
                    ):
                        joiner_end += 1
                    if joiner_end < len(text) and self._is_number_character(
                        text[joiner_end]
                    ):
                        position = joiner_end
                        continue
                break
            end = position
            value = self._parse_number_characters(text, start, end)
            if value is None:
                position = end
                continue
            if (
                value < 0
                or (self.max_value is not None and value > self.max_value)
                or not self._is_valid_number_span(text, start, end)
                or self._has_adjacent_numeric_character(text, start, end)
                or self._has_adjacent_unsupported_number_symbol_at_offsets(
                    text, start, end, preserve_slash=False
                )
            ):
                record_event(
                    "ambiguous_expression_preserved",
                    "non_english_word_canonicalization",
                    "unsupported_compact_numeric_context",
                    text[start:end],
                    reason="Preserved a compact numeral in unsupported context.",
                )
                continue
            canonical = renderer(str(value))
            if regex.search(r"\p{Nd}", canonical):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "non_english_word_canonicalization",
                    "canonical_renderer_unsupported_value",
                    text[start:end],
                    reason="The paired renderer did not verbalize the parsed value.",
                )
                continue
            replacements.append((start, end, canonical))
            record_event(
                "numeric_expression_normalized",
                "non_english_word_canonicalization",
                "number_word_canonicalization",
                text[start:end],
                canonical,
                reason="Canonicalized a compact numeral with its paired renderer.",
            )

        for start, end, canonical in reversed(replacements):
            text = text[:start] + canonical + text[end:]
        return text
