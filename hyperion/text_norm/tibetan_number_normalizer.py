"""Tibetan cardinal normalization for explicitly attested forms."""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
)
from .normalization_diagnostics import record_event

_TIBETAN_FORMS = {
    0: "ཀླད་ཀོར",
    1: "གཅིག",
    2: "གཉིས",
    3: "གསུམ",
    4: "བཞི",
    5: "ལྔ",
    6: "དྲུག",
    7: "བདུན",
    8: "བརྒྱད",
    9: "དགུ",
    10: "བཅུ",
    11: "བཅུ་གཅིག",
    12: "བཅུ་གཉིས",
    13: "བཅུ་གསུམ",
    14: "བཅུ་བཞི",
    15: "བཅོ་ལྔ",
    16: "བཅུ་དྲུག",
    17: "བཅུ་བདུན",
    18: "བཅུ་བརྒྱད",
    19: "བཅུ་དགུ",
    20: "ཉི་ཤུ",
    30: "སུམ་ཅུ",
    40: "བཞི་བཅུ",
    50: "ལྔ་བཅུ",
    60: "དྲུག་ཅུ",
    70: "བདུན་ཅུ",
    80: "བརྒྱད་ཅུ",
    90: "དགུ་བཅུ",
    100: "བརྒྱ",
    200: "ཉི་བརྒྱ",
    300: "སུམ་བརྒྱ",
    400: "བཞི་བརྒྱ",
    # Omniglot's Tibetan cardinal table lists these round hundreds; Jäschke
    # independently attests the hundred construction through 400.
    500: "བརྒྱ་ལྔ",
    600: "བརྒྱ་དྲུག",
    700: "བརྒྱ་བདུན",
    800: "བརྒྱ་པརྒྱད",
    900: "བརྒྱ་དགུ",
    1_000: "སྟོང",
    10_000: "ཁྲི",
    100_000: "འབུམ",
    1_000_000: "ས་ཡ",
    10_000_000: "བྱེ་བ",
}

_TIBETAN_FORM_VALUES = {form: value for value, form in _TIBETAN_FORMS.items()}

# Jäschke §18 gives the productive unit–tens connector and several alternate
# forms explicitly. Keep this grammar local to Tibetan rather than inferring
# it from reverse-renderer output.
_TIBETAN_UNIT_FORMS = {value: _TIBETAN_FORMS[value] for value in range(1, 10)}
_TIBETAN_TENS_FORMS = {value: _TIBETAN_FORMS[value] for value in range(20, 100, 10)}
for tens, tens_form in _TIBETAN_TENS_FORMS.items():
    for unit, unit_form in _TIBETAN_UNIT_FORMS.items():
        _TIBETAN_FORM_VALUES[f"{tens_form}་རྩ་{unit_form}"] = tens + unit
_TIBETAN_FORM_VALUES.update(
    {
        # Jäschke §18 lists this 18 form alongside the regular composition
        # used by the reverse renderer.
        "བཅོ་བརྒྱད": 18,
        "ཉེར་གཅིག": 21,
        "སོ་གཅིག": 31,
        "ཞེ་གཅིག": 41,
        "ང་གཅིག": 51,
        "རེ་གཅིག": 61,
        "དོན་གཅིག": 71,
        "གྱ་གཅིག": 81,
        "གོ་གཅིག": 91,
        "བརྒྱ་དང་གཅིག": 101,
        "བརྒྱ་རྩ་གཅིག": 101,
    }
)
# Jäschke §20 explicitly gives ``རྩ་གཉིས་`` as an alternative for 22, noting
# that ``རྩ་`` can stand for ``ཉི་ཤུ་རྩ་``. Keep this exact sourced form rather
# than extrapolating a complete shortened series from the single example. The
# context guard below preserves the ambiguous ``སྟོང་དང་རྩ་གཉིས`` phrase.
_TIBETAN_FORM_VALUES["རྩ་གཉིས"] = 22
_TIBETAN_FORM_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}])(?P<form>"
    + "|".join(
        regex.escape(form)
        for form in sorted(_TIBETAN_FORM_VALUES, key=len, reverse=True)
    )
    + r")(?![\p{L}\p{M}\p{N}])"
)
_TIBETAN_DECIMAL_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}.,:/+\-])"
    r"(?P<integer>\p{Nd}+)[.](?P<fraction>\p{Nd}+)"
    r"(?![\p{L}\p{M}\p{N}.,:/+\-]|[ \u00a0\u202f]*[%％])"
)
_TIBETAN_PERCENT_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}.,:/+\-])(?P<amount>\p{Nd}+)\s*%" r"(?![\p{L}\p{M}\p{N}])"
)
_TIBETAN_HALF_PERCENT_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}.,:/+\-])0[.]5\s*%" r"(?![\p{L}\p{M}\p{N}])"
)


class TibetanDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Tibetan values with explicit lexical forms in the source tables.

    Attributes:
        max_value: Largest explicitly listed value supported by this table.
    """

    max_value = 10_000_000
    _forms = _TIBETAN_FORMS
    # The Manual of Authentic Tibetan identifies these currencies and their
    # Tibetan names. Accept only explicit ISO codes because the same language
    # is used across several currency areas. BTN and NPR have no validated
    # Tibetan sentence-level names here; for those codes, spell only the
    # listed cardinal and retain the explicit ISO code.
    _RETAIN_CURRENCY_CODES = {"BTN", "NPR"}
    _CURRENCY_WORDS = {
        "CNY": "ཡུན",
        "RMB": "ཡུན",
        "INR": "རྒྱ་སྒོར",
        "USD": "ཨ་སྒོར",
        "EUR": "ཡུ་རོ",
    }
    _CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:(?P<prefix>CNY|RMB|INR|USD|EUR|BTN|NPR)\s*(?P<prefix_amount>\p{Nd}+)|"
        r"(?P<suffix_amount>\p{Nd}+)\s*(?P<suffix>CNY|RMB|INR|USD|EUR|BTN|NPR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _CNY_DECIMAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?:(?P<prefix>CNY|RMB)\s*(?P<prefix_integer>\p{Nd}+)\.(?P<prefix_fraction>\p{Nd}{1,2})|"
        r"(?P<suffix_integer>\p{Nd}+)\.(?P<suffix_fraction>\p{Nd}{1,2})\s*(?P<suffix>CNY|RMB))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Replace integers whose values have an explicit table form.

        Args:
            text: Tibetan text containing numeric tokens.

        Returns:
            Text with listed cardinal values spelled out.
        """
        text = self._replace_fractional_cny_amounts(text)
        text = self._replace_currency_amounts(text)
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text, supported_pattern=self._is_supported_numeric_expression
        )
        text = self._replace_decimals(text)
        text = self._replace_percentages(text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            lambda match: self._forms.get(int(match.group()), match.group()),
            text,
        )
        return BaseNumberNormalizer.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Allow only numeric forms this Tibetan renderer can complete."""
        currency = cls._CURRENCY_PATTERN.fullmatch(token)
        if currency is not None:
            amount = currency.group("prefix_amount") or currency.group("suffix_amount")
            digits = "".join(str(unicodedata.decimal(char)) for char in amount)
            return cls._has_listed_cardinal(digits)

        cny_decimal = cls._CNY_DECIMAL_PATTERN.fullmatch(token)
        if cny_decimal is not None:
            integer = cny_decimal.group("prefix_integer") or cny_decimal.group(
                "suffix_integer"
            )
            fraction = cny_decimal.group("prefix_fraction") or cny_decimal.group(
                "suffix_fraction"
            )
            integer_digits = "".join(str(unicodedata.decimal(char)) for char in integer)
            fraction_digits = "".join(
                str(unicodedata.decimal(char)) for char in fraction
            )
            return (
                cls._has_listed_cardinal(integer_digits)
                and len(fraction_digits) <= 8
                and not (len(integer_digits) > 1 and integer_digits.startswith("0"))
                and (len(fraction_digits) == 1 or fraction_digits[1] == "0")
                and (integer_digits != "0" or int(fraction_digits[0]) == 0)
            )

        if _TIBETAN_HALF_PERCENT_PATTERN.fullmatch(token) is not None:
            return True
        percentage = _TIBETAN_PERCENT_PATTERN.fullmatch(token)
        if percentage is not None:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in percentage.group("amount")
            )
            return cls._has_listed_cardinal(digits)

        decimal = _TIBETAN_DECIMAL_PATTERN.fullmatch(token)
        if decimal is not None:
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for char in decimal.group("integer")
            )
            fraction_digits = "".join(
                str(unicodedata.decimal(char)) for char in decimal.group("fraction")
            )
            return (
                cls._has_listed_cardinal(integer_digits)
                and not (len(integer_digits) > 1 and integer_digits.startswith("0"))
                and not (len(fraction_digits) > 1 and fraction_digits.startswith("0"))
                and not (len(fraction_digits) > 1 and set(fraction_digits) == {"0"})
                and cls._spell_decimal_component(int(fraction_digits)) is not None
            )
        return False

    @classmethod
    def _has_listed_cardinal(cls, digits: str) -> bool:
        """Check table membership without converting arbitrarily long input."""
        return len(digits) <= 8 and int(digits) in cls._forms

    @classmethod
    def _spell_decimal_component(cls, value: int) -> str | None:
        """Render a decimal component with an independently supported form.

        The COLING number-identification paper describes the digits after the
        decimal marker as a cardinal numeral. Reuse the explicit lexical table
        and the sourced tens-linker-unit construction; do not infer hundreds
        or scale composition that the renderer does not otherwise support.
        """
        if value in cls._forms:
            return cls._forms[value]
        if 20 < value < 100 and value % 10:
            tens = value // 10 * 10
            units = value % 10
            if tens in cls._forms and units in cls._forms:
                return f"{cls._forms[tens]}་རྩ་{cls._forms[units]}"
        return None

    @classmethod
    def _replace_fractional_cny_amounts(cls, text: str) -> str:
        """Render sourced one-jiao CNY amounts without guessing fen wording.

        Bartee and Nyima Droma give a Lhasa Tibetan price of 33 yuan and 30
        mao (33.30) and list ``ཇའོ`` for jiao. The converter therefore accepts
        one decimal digit, or two digits when the hundredths place is zero;
        amounts requiring a fen term remain unchanged.
        """

        def replace(match: regex.Match[str]) -> str:
            integer_text = match.group("prefix_integer") or match.group(
                "suffix_integer"
            )
            fraction_text = match.group("prefix_fraction") or match.group(
                "suffix_fraction"
            )
            digits = "".join(str(unicodedata.decimal(char)) for char in integer_text)
            if len(digits) > 1 and digits.startswith("0"):
                return match.group()
            try:
                value = int(digits)
            except ValueError:
                return match.group()
            number = cls._forms.get(value)
            fraction_digits = "".join(
                str(unicodedata.decimal(char)) for char in fraction_text
            )
            if number is None or (
                len(fraction_digits) == 2 and fraction_digits[1] != "0"
            ):
                return match.group()
            jiao = int(fraction_digits[0])
            if value == 0 and jiao:
                return match.group()
            currency = "ཡུན"
            words = f"{number}་{currency}"
            if jiao:
                jiao_words = cls._forms.get(jiao)
                if jiao_words is None:
                    return match.group()
                words += f"་དང་{jiao_words}་ཇའོ"
            return words

        return cls._CNY_DECIMAL_PATTERN.sub(replace, text)

    @classmethod
    def _replace_decimals(cls, text: str) -> str:
        """Spell supported decimals using the attested Tibetan construction.

        The source describes decimals as cardinal + ``དང་`` + decimal-point
        term + cardinal. Fractional groups are read as cardinals only when
        their exact written form has a supported Tibetan cardinal reading.
        Groups with leading zeros, repeated zero precision, or unsupported
        cardinal composition remain unchanged.
        """
        pattern = _TIBETAN_DECIMAL_PATTERN

        def replace(match: regex.Match[str]) -> str:
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("integer")
            )
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return match.group()
            integer = cls._forms.get(int(integer_digits))
            fraction_digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("fraction")
            )
            fraction = cls._spell_decimal_component(int(fraction_digits))
            if integer is None or fraction is None:
                return match.group()
            return f"{integer}་དང་ཚེག་{fraction}"

        return pattern.sub(replace, text)

    @classmethod
    def _replace_percentages(cls, text: str) -> str:
        """Spell sourced Tibetan integer and one-place decimal percentages.

        The COLING number-identification paper gives the construction
        ``བརྒྱ་ཆ་གྲངས་ཆུང་ལྔ`` for 0.5%. Other decimal percentages and
        signed percentages remain intact because their canonical rendering
        has not been independently validated.
        """
        decimal_pattern = regex.compile(
            r"(?<![\p{L}\p{M}\p{N}.,:/+-])"
            r"(?P<integer>\p{Nd}+)[.](?P<fraction>\p{Nd})\s*"
            r"%(?![\p{L}\p{M}\p{N}])"
        )

        def replace_decimal(match: regex.Match[str]) -> str:
            integer = "".join(
                str(unicodedata.decimal(char)) for char in match.group("integer")
            )
            if int(integer) != 0 or (len(integer) > 1 and integer.startswith("0")):
                return match.group()
            fraction = cls._forms.get(unicodedata.decimal(match.group("fraction")))
            if fraction is None:
                return match.group()
            return f"བརྒྱ་ཆ་གྲངས་ཆུང་{fraction}"

        text = decimal_pattern.sub(replace_decimal, text)
        pattern = regex.compile(
            r"(?<![\p{L}\p{M}\p{N}.,:/+-])(?P<amount>\p{Nd}+)\s*%(?![\p{L}\p{M}\p{N}])"
        )

        def replace(match: regex.Match[str]) -> str:
            try:
                value = int(
                    "".join(
                        str(unicodedata.decimal(char)) for char in match.group("amount")
                    )
                )
            except (TypeError, ValueError):
                return match.group()
            number = cls._forms.get(value)
            if number is None:
                return match.group()
            return f"བརྒྱ་ཆ་{number}"

        return pattern.sub(replace, text)

    @classmethod
    def _replace_currency_amounts(cls, text: str) -> str:
        """Spell explicit whole-unit currencies for attested Tibetan integers."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            try:
                value = int("".join(str(unicodedata.decimal(char)) for char in amount))
            except (TypeError, ValueError):
                return match.group()
            number = cls._forms.get(value)
            if number is None:
                return match.group()
            currency = (match.group("prefix") or match.group("suffix")).upper()
            if currency in cls._RETAIN_CURRENCY_CODES:
                return f"{number} {currency}"
            return f"{number}་{cls._CURRENCY_WORDS[currency]}"

        return cls._CURRENCY_PATTERN.sub(replace, text)


class TibetanWordToDigitsNumberNormalizer(WordToDigitsNumberNormalizer):
    """Convert the explicitly listed Tibetan cardinal forms to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        digits_to_words_normalizer: Paired renderer retained for API compatibility.
        max_value: Largest value with an explicitly listed reverse form.
    """

    digits_to_words_normalizer_class = TibetanDigitsToWordsNumberNormalizer
    max_value = TibetanDigitsToWordsNumberNormalizer.max_value

    def __init__(self) -> None:
        """Retain the paired renderer without deriving a parser from it."""
        self.digits_to_words_normalizer = self.digits_to_words_normalizer_class()

    @staticmethod
    def _is_unsupported_context(text: str, start: int, end: int) -> bool:
        """Detect Tibetan constructions outside the supported cardinal list."""
        prefix = text[:start]
        suffix = text[end:]
        if prefix.endswith("ལན་"):
            return True
        if prefix.endswith("སྟོང་ཕྲག་"):
            # Jäschke §18 gives ``སྟོང་ཕྲག་ཉི་ཤུ`` as 20,000. The
            # final listed number is a multiplier in this construction, not
            # an independent cardinal span.
            return True
        if prefix.endswith(("རྩ་", "དང་")):
            return True
        if re.match(r"^་(?:པ|པོ|ཀ|ཕྲག|རྩ་|དང་)", suffix):
            return True
        if re.match(r"^་", suffix):
            next_start = end + 1
            if any(text.startswith(form, next_start) for form in _TIBETAN_FORM_VALUES):
                return True
        previous_start = max(0, start - 24)
        previous = text[previous_start:start]
        if previous.endswith("་") and any(
            previous.endswith(form + "་") for form in _TIBETAN_FORM_VALUES
        ):
            return True
        return False

    def __call__(self, text: str) -> str:
        """Convert isolated listed cardinals, preserving larger constructions.

        Args:
            text: Tibetan text containing independently listed number forms.

        Returns:
            Text with only unambiguous, explicitly listed cardinals converted.
        """

        def replace(match: regex.Match[str]) -> str:
            start, end = match.span()
            if self._is_unsupported_context(text, start, end):
                return match.group()
            if BaseNumberNormalizer._has_adjacent_unsupported_number_symbol_at_offsets(
                text, start, end
            ):
                return match.group()
            return str(_TIBETAN_FORM_VALUES[match.group("form")])

        return _TIBETAN_FORM_PATTERN.sub(replace, text)

    def canonicalize_number_words(self, text: str) -> str:
        """Canonicalize listed Tibetan cardinal variants by value.

        Args:
            text: Tibetan text containing explicitly listed cardinal forms.

        Returns:
            Text with supported values rendered by the paired Tibetan table.
        """
        renderer = self.digits_to_words_normalizer_class()

        def replace(match: regex.Match[str]) -> str:
            start, end = match.span()
            source = match.group("form")
            if self._is_unsupported_context(text, start, end):
                return source
            if BaseNumberNormalizer._has_adjacent_unsupported_number_symbol_at_offsets(
                text, start, end
            ):
                return source
            value = _TIBETAN_FORM_VALUES[source]
            canonical = renderer(str(value))
            if regex.search(r"\p{Nd}", canonical):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "tibetan_word_canonicalization",
                    "canonical_renderer_unsupported_value",
                    source,
                    reason="The paired Tibetan table has no canonical form for this value.",
                )
                return source
            record_event(
                "numeric_expression_normalized",
                "tibetan_word_canonicalization",
                "number_word_canonicalization",
                source,
                canonical,
                reason="Canonicalized a listed Tibetan cardinal with its paired renderer.",
            )
            return canonical

        return _TIBETAN_FORM_PATTERN.sub(replace, text)
