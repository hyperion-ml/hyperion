"""Lao cardinal number normalization using formal scale words.

Number-system examples are sourced from Lao Lessons and the SEAsite Lao
grammar notes (Grammar Notes 13, §7), which gives ``ພັນເອັດ`` for 1,001.
"""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
)
from .normalization_diagnostics import record_event

_LAO_UNITS = {
    0: "ສູນ",
    1: "ໜຶ່ງ",
    2: "ສອງ",
    3: "ສາມ",
    4: "ສີ່",
    5: "ຫ້າ",
    6: "ຫົກ",
    7: "ເຈັດ",
    8: "ແປດ",
    9: "ເກົ້າ",
}
_LAO_TENS = {
    3: "ສາມສິບ",
    4: "ສີ່ສິບ",
    5: "ຫ້າສິບ",
    6: "ຫົກສິບ",
    7: "ເຈັດສິບ",
    8: "ແປດສິບ",
    9: "ເກົ້າສິບ",
}
_LAO_UNIT_VALUES = {word: value for value, word in _LAO_UNITS.items()}
_LAO_UNIT_VALUES["ຫນຶ່ງ"] = 1
_LAO_TENS_VALUES = {word: value * 10 for value, word in _LAO_TENS.items()}
_LAO_TENS_VALUES.update({"ສິບ": 10, "ຊາວ": 20})


class LaoDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Lao cardinal and decimal numbers and explicit whole-kip amounts.

    Attributes:
        max_value: Largest supported nonnegative cardinal value.
    """

    max_value = 999_999_999_999
    _units = _LAO_UNITS
    _tens = _LAO_TENS
    _GROUPED_INTEGER = r"(?:\p{Nd}{1,3}(?:\.\p{Nd}{3})+|\p{Nd}+)"
    _DECIMAL = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}.,:/+\-−])"
        rf"(?P<sign>[\-−]?)(?P<integer>{_GROUPED_INTEGER}),"
        rf"(?P<fraction>\p{{Nd}}+)"
        r"(?![\p{L}\p{M}\p{N}:/'\-+]|[.,]\p{Nd})"
    )
    _PERCENT = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}.,:/+\-−])"
        rf"(?P<sign>[\-−]?)(?P<integer>{_GROUPED_INTEGER})"
        rf"(?:,(?P<fraction>\p{{Nd}}+))?\s*%"
        r"(?![\p{L}\p{M}\p{N}:/'\-+]|[.,]\p{Nd})"
    )
    _GROUPED_CARDINAL = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}.,:/+\-−])"
        r"(?P<integer>\p{Nd}{1,3}(?:\.\p{Nd}{3})+)"
        r"(?![\p{L}\p{M}\p{N}:/'\-+]|[.,]\p{Nd})"
    )
    _SIGNED_INTEGER = regex.compile(
        r"(?<![\w.,:/+−])(?P<sign>[-−])(?P<integer>\p{Nd}+)"
        r"(?![\w:/+-]|[.,](?=\p{Nd}))"
    )
    _LAK_AMOUNT = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)\s*(?:(?P<code>(?i:LAK))\s*"
        rf"(?P<prefix_amount>{_GROUPED_INTEGER})|(?P<symbol>₭)\s*"
        rf"(?P<symbol_amount>{_GROUPED_INTEGER})|"
        rf"(?P<suffix_amount>{_GROUPED_INTEGER})\s*(?:ກີບ|(?i:LAK)))"
        r"(?![\p{L}\p{M}\p{N}%％]|[.,]\p{Nd})"
    )
    _LAK_DECIMAL_AMOUNT = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)\s*(?:(?P<prefix_currency>(?i:LAK)|₭)\s*"
        rf"(?P<prefix_integer>{_GROUPED_INTEGER}),(?P<prefix_fraction>\p{{Nd}}+)|"
        rf"(?P<suffix_integer>{_GROUPED_INTEGER}),(?P<suffix_fraction>\p{{Nd}}+)\s*"
        rf"(?P<suffix_currency>ກີບ|(?i:LAK)))"
        r"(?![\p{L}\p{M}\p{N}%％]|[.,]\p{Nd})"
    )
    _UNSUPPORTED_LAK_DECIMAL = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}.,:/+\-−])"
        rf"(?:LAK\s*[+\-−]?\s*{_GROUPED_INTEGER},\p{{Nd}}+|"
        rf"[+\-−]?\s*{_GROUPED_INTEGER},\p{{Nd}}+\s*ກີບ)"
        r"(?![\p{L}\p{M}\p{N}])",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_LAK_PERCENT = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}])(?:"
        rf"(?i:LAK)\s*[+\-−]?\s*{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?\s*%|"
        rf"[+\-−]?\s*{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?\s*%\s*(?i:LAK))"
        r"(?![\p{L}\p{M}\p{N}])"
    )

    def __call__(self, text: str) -> str:
        """Expand supported Lao integers, decimals, signs, and kip amounts.

        Args:
            text: Lao text containing integer tokens.

        Returns:
            Text with supported numeric expressions spelled in Lao.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._LAK_DECIMAL_AMOUNT.sub(self._replace_lak_decimal_amount, text)
        text = self._LAK_AMOUNT.sub(self._replace_lak_amount, text)
        text = self._PERCENT.sub(self._replace_percent, text)
        text = self._DECIMAL.sub(self._replace_decimal, text)
        text = self._GROUPED_CARDINAL.sub(self._replace_grouped_integer, text)
        text = self._SIGNED_INTEGER.sub(self._replace_signed_integer, text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    def protect_unsupported_numbers(
        self,
        text: str,
        supported_pattern=None,
        currency_markers=None,
        additional_pattern=None,
    ):
        """Preserve unsupported forms while allowing Lao decimals and kip."""
        if additional_pattern is None:
            additional_pattern = regex.compile(
                rf"(?:{self._LAK_AMOUNT.pattern}|"
                rf"{self._UNSUPPORTED_LAK_DECIMAL.pattern}|"
                rf"{self._UNSUPPORTED_LAK_PERCENT.pattern})",
                flags=(
                    self._LAK_AMOUNT.flags
                    | self._UNSUPPORTED_LAK_DECIMAL.flags
                    | self._UNSUPPORTED_LAK_PERCENT.flags
                ),
            )
        else:
            additional_pattern = regex.compile(
                rf"(?:{self._LAK_AMOUNT.pattern}|"
                rf"{self._UNSUPPORTED_LAK_DECIMAL.pattern}|"
                rf"{self._UNSUPPORTED_LAK_PERCENT.pattern}|"
                rf"{additional_pattern.pattern})",
                flags=(
                    self._LAK_AMOUNT.flags
                    | self._UNSUPPORTED_LAK_DECIMAL.flags
                    | self._UNSUPPORTED_LAK_PERCENT.flags
                    | additional_pattern.flags
                ),
            )
        return super().protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_rich_expression,
            currency_markers=currency_markers,
            additional_pattern=additional_pattern,
        )

    def _is_supported_rich_expression(self, token: str) -> bool:
        """Check whether a protected Lao numeric expression is supported."""
        scientific = self._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            return not (len(integer_digits) > 1 and integer_digits.startswith("0"))
        lak_decimal_match = self._LAK_DECIMAL_AMOUNT.fullmatch(token)
        if lak_decimal_match is not None:
            integer_raw = lak_decimal_match.group(
                "prefix_integer"
            ) or lak_decimal_match.group("suffix_integer")
            fraction_raw = lak_decimal_match.group(
                "prefix_fraction"
            ) or lak_decimal_match.group("suffix_fraction")
            value = self._parse_integer(integer_raw)
            return (
                value is not None
                and value <= self.max_value
                and len(self._digits_to_ascii(fraction_raw)) <= 18
            )
        lak_match = self._LAK_AMOUNT.fullmatch(token)
        if lak_match is not None:
            value = self._parse_integer(
                lak_match.group("prefix_amount")
                or lak_match.group("symbol_amount")
                or lak_match.group("suffix_amount")
            )
            return value is not None and value <= self.max_value
        decimal_match = self._DECIMAL.fullmatch(token)
        if decimal_match is not None:
            value = self._parse_integer(decimal_match.group("integer"))
            fraction = self._digits_to_ascii(decimal_match.group("fraction"))
            return value is not None and value <= self.max_value and len(fraction) <= 18
        percent_match = self._PERCENT.fullmatch(token)
        if percent_match is not None:
            value = self._parse_integer(percent_match.group("integer"))
            fraction = percent_match.group("fraction")
            return (
                percent_match.group("sign") != "+"
                and value is not None
                and value <= self.max_value
                and (fraction is None or len(self._digits_to_ascii(fraction)) <= 18)
            )
        grouped_match = self._GROUPED_CARDINAL.fullmatch(token)
        if grouped_match is not None:
            value = self._parse_integer(grouped_match.group("integer"))
            return value is not None and value <= self.max_value
        signed_match = self._SIGNED_INTEGER.fullmatch(token)
        if signed_match is not None:
            value = self._parse_integer(signed_match.group("integer"))
            return value is not None and value <= self.max_value
        return False

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Lao scientific notation without evaluating its exponent."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation using sourced Lao mathematical terms."""
        token = match.group()
        parts = self._scientific_components(token)
        if parts is None:
            return token
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return token

        mantissa_words = self._spell(int(integer_digits or "0"))
        if fraction_digits:
            mantissa_words += "ຈຸດ"
            if "0" in fraction_digits:
                mantissa_words += "".join(
                    self._units[int(digit)] for digit in fraction_digits
                )
            else:
                mantissa_words += self._spell(int(fraction_digits))
        if sign in {"-", "−"}:
            mantissa_words = f"ລົບ {mantissa_words}"
        elif sign == "+":
            mantissa_words = f"ບວກ {mantissa_words}"

        exponent_words = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent_words = f"ລົບ {exponent_words}"
        elif exponent_sign == "+":
            exponent_words = f"ບວກ {exponent_words}"
        return f"{mantissa_words} ຄູນ ສິບກຳລັງ {exponent_words}"

    @staticmethod
    def _digits_to_ascii(digits: str) -> str:
        """Convert Unicode decimal digits to their ASCII equivalents."""
        return "".join(str(unicodedata.decimal(char)) for char in digits)

    @classmethod
    def _parse_integer(cls, digits: str) -> int | None:
        """Parse an ungrouped or dot-grouped Lao-locale integer."""
        groups = digits.split(".")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        ascii_digits = cls._digits_to_ascii("".join(groups))
        if len(ascii_digits) > 1 and ascii_digits.startswith("0"):
            return None
        return int(ascii_digits)

    def _replace_lak_amount(self, match: regex.Match[str]) -> str:
        """Render explicitly identified Lao kip amounts in whole kip."""
        raw = (
            match.group("prefix_amount")
            or match.group("symbol_amount")
            or match.group("suffix_amount")
        )
        value = self._parse_integer(raw)
        if value is None or value > self.max_value:
            return match.group()
        words = f"{self._spell(value)}ກີບ"
        sign = match.group("sign")
        if sign in {"-", "−"}:
            return f"ລົບ{words}"
        return f"ບວກ{words}" if sign == "+" else words

    def _replace_lak_decimal_amount(self, match: regex.Match[str]) -> str:
        """Render a kip decimal using Lao decimal wording, not obsolete att."""
        integer_raw = match.group("prefix_integer") or match.group("suffix_integer")
        fraction_raw = match.group("prefix_fraction") or match.group("suffix_fraction")
        integer = self._parse_integer(integer_raw)
        fraction = self._digits_to_ascii(fraction_raw)
        if integer is None or integer > self.max_value or len(fraction) > 18:
            return match.group()
        words = f"{self._spell(integer)}ກີບຈຸດ"
        if "0" in fraction:
            words += "".join(self._units[int(digit)] for digit in fraction)
        else:
            words += self._spell(int(fraction))
        sign = match.group("sign")
        if sign in {"-", "−"}:
            return f"ລົບ{words}"
        return f"ບວກ{words}" if sign == "+" else words

    def _replace_decimal(self, match: regex.Match[str]) -> str:
        """Render a comma-decimal value, reading fraction digits separately."""
        integer = self._parse_integer(match.group("integer"))
        fraction = self._digits_to_ascii(match.group("fraction"))
        if integer is None or integer > self.max_value or len(fraction) > 18:
            return match.group()
        words = f"{self._spell(integer)}ຈຸດ"
        if "0" in fraction:
            words += "".join(self._units[int(digit)] for digit in fraction)
        else:
            words += self._spell(int(fraction))
        return f"ລົບ{words}" if match.group("sign") in {"-", "−"} else words

    def _replace_percent(self, match: regex.Match[str]) -> str:
        """Render a sourced Lao percentage as a number followed by percent."""
        integer = self._parse_integer(match.group("integer"))
        fraction = match.group("fraction")
        if integer is None or integer > self.max_value:
            return match.group()
        words = self._spell(integer)
        if fraction is not None:
            fraction_digits = self._digits_to_ascii(fraction)
            if len(fraction_digits) > 18:
                return match.group()
            words += "ຈຸດ"
            if "0" in fraction_digits:
                words += "".join(self._units[int(digit)] for digit in fraction_digits)
            else:
                words += self._spell(int(fraction_digits))
        words += "ສ່ວນຮ້ອຍ"
        if match.group("sign") in {"-", "−"}:
            words = f"ລົບ{words}"
        return words

    def _replace_grouped_integer(self, match: regex.Match[str]) -> str:
        """Render a correctly grouped Lao-locale integer."""
        value = self._parse_integer(match.group("integer"))
        if value is None or value > self.max_value:
            return match.group()
        return self._spell(value)

    def _replace_signed_integer(self, match: regex.Match[str]) -> str:
        """Render a supported negative cardinal with Lao minus terminology."""
        value = self._parse_integer(match.group("integer"))
        if value is None or value > self.max_value:
            return match.group()
        return f"ລົບ{self._spell(value)}"

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value == 10:
            return "ສິບ"
        if value < 20:
            unit = "ເອັດ" if value == 11 else self._units[value - 10]
            return f"ສິບ{unit}"
        if value < 30:
            if value == 20:
                return "ຊາວ"
            unit = "ເອັດ" if value == 21 else self._units[value - 20]
            return f"ຊາວ{unit}"
        tens, units = divmod(value, 10)
        prefix = self._tens[tens]
        if not units:
            return prefix
        unit = "ເອັດ" if units == 1 else self._units[units]
        return f"{prefix}{unit}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        prefix = "ຮ້ອຍ" if hundreds == 1 else f"{self._units[hundreds]}ຮ້ອຍ"
        if not remainder:
            return prefix
        suffix = "ເອັດ" if remainder == 1 else self._under_100(remainder)
        return prefix + suffix

    def _under_1m(self, value: int) -> str:
        if value < 1000:
            return self._under_1000(value)
        if value >= 100_000:
            divisor, scale = 100_000, "ແສນ"
        elif value >= 10_000:
            divisor, scale = 10_000, "ໝື່ນ"
        else:
            divisor, scale = 1000, "ພັນ"
        coefficient, remainder = divmod(value, divisor)
        prefix = scale if coefficient == 1 else self._under_1000(coefficient) + scale
        if not remainder:
            return prefix
        suffix = "ເອັດ" if remainder == 1 else self._under_1m(remainder)
        return prefix + suffix

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._units[0]
        if value < 1_000_000:
            return self._under_1m(value)
        if value < 1_000_000_000:
            millions, remainder = divmod(value, 1_000_000)
            prefix = "ລ້ານ" if millions == 1 else self._under_1000(millions) + "ລ້ານ"
            return prefix + (self._under_1m(remainder) if remainder else "")
        billions, remainder = divmod(value, 1_000_000_000)
        prefix = "ຕື້" if billions == 1 else self._under_1000(billions) + "ຕື້"
        if remainder:
            prefix += self._spell(remainder)
        return prefix


class LaoWordToDigitsNumberNormalizer(WordToDigitsNumberNormalizer):
    """Convert selected compact Lao cardinal expressions to digits.

    Attributes:
        max_value: Largest cardinal accepted by the forward parser. Independent
            examples validate selected forms and scales, not every value in
            this range.
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = LaoDigitsToWordsNumberNormalizer
    # The explicit word parser remains at one million: the sources currently
    # validate reverse-rendered scale anchors above that range, not every
    # corresponding written cardinal composition.
    max_value = 1_000_000
    _hundred_forms = ("ຮ້ອຍ", "ລ້ອຍ")
    # Lao Lessons lists these forms as alternatives for exactly 100. Do not
    # generalize the forms with a final one to arbitrary hundred values.
    _hundred_aliases = {
        "ຮ້ອຍຫນຶ່ງ": 100,
        "ຮ້ອຍໜຶ່ງ": 100,
        "ຫນຶ່ງຮ້ອຍ": 100,
        "ໜຶ່ງຮ້ອຍ": 100,
        "ລ້ອຍໜຶ່ງ": 100,
        "ລ້ອຍຫນຶ່ງ": 100,
    }
    # These entries are exact scale expressions from Lao Lessons; they are
    # accepted in isolation and as a leading scale in a compact cardinal.
    _scale_aliases = {
        "ສິບພັນ": 10_000,
        "ພັນໜຶ່ງ": 1_000,
        "ພັນຫນຶ່ງ": 1_000,
        "ໝື່ນ": 10_000,
        "ແສນ": 100_000,
        "ຮ້ອຍພັນ": 100_000,
        "ລ້ອຍພັນ": 100_000,
        "ລ້ານ": 1_000_000,
        "ໜຶ່ງລ້ານ": 1_000_000,
        "ຫນຶ່ງລ້ານ": 1_000_000,
    }
    _scales = (
        (100_000, ("ແສນ",)),
        (10_000, ("ໝື່ນ",)),
        (1_000, ("ພັນ",)),
        (100, _hundred_forms),
    )
    _counters = (
        "ຄົນ",
        "ຄັນ",
        "ຄູ່",
        "ສະບັບ",
        "ໂຕ",
        "ອັນ",
        "ກົກ",
        "ເສັ້ນ",
        "ຫົວ",
        "ມັດ",
        "ເທື່ອ",
        "ຊະນິດ",
        "ຢ່າງ",
        "ກ້າວ",
        "ຫນ່ວຍ",
        "ໜ່ວຍ",
        "ໃບ",
    )
    _ordinal_prefixes = ("ທີ່",)
    _date_prefixes = ("ເດືອນ",)
    _unsupported_prefixes = ("ລົບ",)
    _unsupported_suffixes = ("ຈຸດ", "ສ່ວນ", "ເປີເຊັນ", "ກີບ", "ໂດລາ")
    _zero_width = ("\u200b", "\u200c", "\u200d", "\ufeff")
    _numeric_tokens = tuple(
        sorted(
            set(_LAO_UNIT_VALUES)
            | set(_LAO_TENS_VALUES)
            | {"ເອັດ", *_hundred_forms, *_scale_aliases}
            | {word for _, forms in _scales for word in forms},
            key=len,
            reverse=True,
        )
    )

    @classmethod
    def _match(
        cls, text: str, start: int, forms: tuple[str, ...]
    ) -> tuple[str, int] | None:
        for form in sorted(forms, key=len, reverse=True):
            position = start
            matched = True
            for char in form:
                while position < len(text) and text[position] in cls._zero_width:
                    position += 1
                if position >= len(text) or text[position] != char:
                    matched = False
                    break
                position += 1
            if matched:
                return form, position
        return None

    @classmethod
    def _read_unit(cls, text: str, start: int) -> tuple[int, int] | None:
        matched = cls._match(text, start, tuple(_LAO_UNIT_VALUES))
        if matched is None:
            return None
        word, end = matched
        return _LAO_UNIT_VALUES[word], end

    @classmethod
    def _is_et_form(cls, text: str, start: int, end: int) -> bool:
        """Check whether a one-valued final remainder is written as ເອັດ."""
        matched = cls._match(text, start, ("ເອັດ",))
        return matched is not None and matched[1] == end

    @classmethod
    def _read_under_hundred(
        cls, text: str, start: int, *, allow_et: bool = False
    ) -> tuple[int, int] | None:
        unit = cls._match(text, start, ("ສູນ",))
        if unit is not None:
            return 0, unit[1]
        tens = cls._match(text, start, tuple(_LAO_TENS_VALUES))
        if tens is not None:
            word, end = tens
            value = _LAO_TENS_VALUES[word]
            unit = cls._read_unit(text, end)
            if unit is not None and 1 <= unit[0] <= 9:
                if unit[0] == 1:
                    return None
                return value + unit[0], unit[1]
            et = cls._match(text, end, ("ເອັດ",))
            if et is not None:
                return value + 1, et[1]
            return value, end
        unit = cls._read_unit(text, start)
        if unit is not None and unit[0] > 0:
            return unit
        if allow_et:
            et = cls._match(text, start, ("ເອັດ",))
            if et is not None:
                return 1, et[1]
        return None

    @classmethod
    def _read_under_thousand(cls, text: str, start: int) -> tuple[int, int] | None:
        alias = cls._match(text, start, tuple(cls._hundred_aliases))
        if alias is not None:
            word, end = alias
            return cls._hundred_aliases[word], end

        for word in cls._hundred_forms:
            matched = cls._match(text, start, (word,))
            if matched is not None:
                remainder = cls._read_under_hundred(text, matched[1], allow_et=True)
                if remainder is None:
                    return 100, matched[1]
                if remainder[0] == 1 and not cls._is_et_form(
                    text, matched[1], remainder[1]
                ):
                    return None
                return 100 + remainder[0], remainder[1]

        coefficient = cls._read_unit(text, start)
        if coefficient is not None and 1 <= coefficient[0] <= 9:
            hundred = cls._match(text, coefficient[1], cls._hundred_forms)
            if hundred is not None:
                remainder = cls._read_under_hundred(text, hundred[1], allow_et=True)
                value = coefficient[0] * 100
                if remainder is not None:
                    if remainder[0] == 1 and not cls._is_et_form(
                        text, hundred[1], remainder[1]
                    ):
                        return None
                    value += remainder[0]
                    return value, remainder[1]
                return value, hundred[1]
        return cls._read_under_hundred(text, start)

    @classmethod
    def _read_under_million(cls, text: str, start: int) -> tuple[int, int] | None:
        hundred_alias = cls._match(text, start, tuple(cls._hundred_aliases))
        if hundred_alias is not None:
            word, end = hundred_alias
            return cls._hundred_aliases[word], end

        total = 0
        position = start
        consumed = False
        for scale, forms in cls._scales:
            alias = cls._match(text, position, tuple(cls._scale_aliases))
            if alias is not None and cls._scale_aliases[alias[0]] == scale:
                # The standalone scale names mean an exact value on their
                # own, but their use as implicit one-unit addends after a
                # higher scale is not attested by the cited compound examples.
                if consumed and alias[0] in {"ໝື່ນ", "ແສນ", "ລ້ານ"}:
                    return None
                total += scale
                position = alias[1]
                consumed = True
                continue

            scale_word = cls._match(text, position, forms)
            if scale_word is not None:
                # A bare lower scale after a previous scale would otherwise
                # be summed as an independently implicit coefficient. Require
                # an explicit multiplier in that position.
                if consumed:
                    return None
                coefficient, end = 1, position
            else:
                if scale == 100:
                    coefficient_form = cls._read_under_hundred(text, position)
                elif scale == 1_000:
                    coefficient_form = cls._read_under_thousand(text, position)
                else:
                    coefficient_form = cls._read_unit(text, position)
                if coefficient_form is None:
                    continue
                coefficient, end = coefficient_form
                scale_word = cls._match(text, end, forms)
                if scale_word is None or coefficient <= 0:
                    continue
            if coefficient > (999 if scale == 1_000 else 9):
                return None
            total += coefficient * scale
            position = scale_word[1]
            consumed = True

        remainder = cls._read_under_hundred(text, position, allow_et=consumed)
        if remainder is not None:
            if remainder[0] == 0 and consumed:
                return None
            if (
                consumed
                and remainder[0] == 1
                and not cls._is_et_form(text, position, remainder[1])
            ):
                return None
            total += remainder[0]
            position = remainder[1]
            consumed = True
        return (total, position) if consumed else None

    @classmethod
    def _read_number(cls, text: str, start: int) -> tuple[int, int] | None:
        alias = cls._match(text, start, tuple(cls._scale_aliases))
        if alias is not None and cls._scale_aliases[alias[0]] == 1_000_000:
            return 1_000_000, alias[1]
        parsed = cls._read_under_million(text, start)
        if parsed is not None:
            return parsed
        return None

    @classmethod
    def _skip_number_run(cls, text: str, start: int) -> int:
        position = start
        while True:
            token = cls._match(text, position, cls._numeric_tokens)
            if token is None:
                return position
            position = token[1]

    @staticmethod
    def _is_lao_letter(char: str) -> bool:
        return "\u0e80" <= char <= "\u0eff"

    @classmethod
    def _safe_right_boundary(cls, text: str, end: int) -> bool:
        if end == len(text):
            return True
        char = text[end]
        if not cls._is_lao_letter(char):
            return unicodedata.category(char)[0] not in {"L", "M", "N"}
        counter = next(
            (item for item in cls._counters if text.startswith(item, end)), None
        )
        if counter is None:
            return False
        after_counter = end + len(counter)
        if after_counter == len(text):
            return True
        following = text[after_counter]
        return cls._is_lao_letter(following) or unicodedata.category(following)[
            0
        ] not in {
            "L",
            "M",
            "N",
        }

    @classmethod
    def _has_adjacent_number_before(cls, text: str, start: int) -> bool:
        """Check whether a candidate is a suffix of an adjacent Lao numeral.

        Lao nouns can be attached directly before a numeral, so a Lao-script
        left neighbor is normally allowed. If that neighbor instead completes
        a separately parseable cardinal (as in a malformed or mixed-script
        number run), do not convert only the trailing part.
        """
        if start == 0 or not cls._is_lao_letter(text[start - 1]):
            return False
        run_start = start - 1
        while run_start > 0 and cls._is_lao_letter(text[run_start - 1]):
            run_start -= 1
        for candidate_start in range(run_start, start):
            if candidate_start > 0 and cls._is_lao_letter(text[candidate_start - 1]):
                continue
            parsed = cls._read_number(text, candidate_start)
            if parsed is not None and parsed[1] == start:
                return True
        return False

    @classmethod
    def _has_unsupported_context(cls, text: str, start: int, end: int) -> bool:
        preceding = text[:start].rstrip()
        context_end = end
        counter = next(
            (item for item in cls._counters if text.startswith(item, end)), None
        )
        if counter is not None:
            context_end += len(counter)
        if BaseNumberNormalizer._has_adjacent_unsupported_number_symbol_at_offsets(
            text, start, context_end
        ) or BaseNumberNormalizer._has_adjacent_numeric_character(
            text, start, context_end
        ):
            return True
        if preceding.endswith(("+", "-", "−", "$", "€", "£", "¥", "₭")) or any(
            preceding.endswith(prefix) for prefix in cls._unsupported_prefixes
        ):
            return True
        if any(preceding.endswith(prefix) for prefix in cls._ordinal_prefixes):
            return True
        if any(preceding.endswith(prefix) for prefix in cls._date_prefixes):
            # Lao calendar month names can be formed by ``ເດືອນ`` plus a
            # cardinal (for example, ``ເດືອນສອງຝະຫຼັ່ງ`` for February).
            # Do not turn the month identifier into a bare quantity.
            return True
        position = end
        while position < len(text) and text[position].isspace():
            position += 1
        if any(
            text.startswith(suffix, position) for suffix in cls._unsupported_suffixes
        ):
            return True
        if text[position : position + 1] in {".", "/", ":", "%", "٪"}:
            separator = text[position]
            next_position = position + 1
            while next_position < len(text) and text[next_position].isspace():
                next_position += 1
            return cls._match(text, next_position, cls._numeric_tokens) is not None
        return False

    @classmethod
    def _unsupported_pair_end(cls, text: str, end: int) -> int:
        """Return the end of a cardinal joined by an unsupported separator."""
        position = end
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text) or text[position] not in {".", "/", ":", "%", "٪"}:
            return end
        position += 1
        while position < len(text) and text[position].isspace():
            position += 1
        parsed = cls._read_number(text, position)
        if parsed is None or not cls._safe_right_boundary(text, parsed[1]):
            return end
        return parsed[1]

    @classmethod
    def _unsupported_suffix_expression_end(cls, text: str, end: int) -> int:
        """Include a following number in an unsupported point/fraction phrase."""
        position = end
        while position < len(text) and text[position].isspace():
            position += 1
        suffix = cls._match(text, position, ("ຈຸດ", "ສ່ວນ"))
        if suffix is None:
            return end
        position = suffix[1]
        while position < len(text) and text[position].isspace():
            position += 1
        following = cls._read_number(text, position)
        if following is not None:
            return following[1]
        token = cls._match(text, position, cls._numeric_tokens)
        return cls._skip_number_run(text, position) if token is not None else suffix[1]

    def __call__(self, text: str) -> str:
        """Replace safely bounded Lao cardinal expressions with digits.

        Args:
            text: Lao text containing number words.

        Returns:
            Text with supported cardinal expressions converted to digits.
        """
        replacements = []
        position = 0
        while position < len(text):
            if position:
                previous_category = unicodedata.category(text[position - 1])
                if previous_category[0] in {"L", "M", "N"} and not self._is_lao_letter(
                    text[position - 1]
                ):
                    parsed = self._read_number(text, position)
                    if parsed is not None:
                        position = parsed[1]
                    elif self._match(text, position, self._numeric_tokens) is not None:
                        position = self._skip_number_run(text, position)
                    else:
                        position += 1
                    continue
            parsed = self._read_number(text, position)
            if parsed is None:
                token = self._match(text, position, self._numeric_tokens)
                if token is not None:
                    position = self._skip_number_run(text, position)
                else:
                    position += 1
                continue
            value, end = parsed
            if end <= position:
                raise ValueError("Lao number parser returned an invalid span")
            if self._has_adjacent_number_before(text, position):
                position = end
                continue
            if self._has_unsupported_context(text, position, end):
                unsupported_end = self._unsupported_pair_end(text, end)
                unsupported_end = max(
                    unsupported_end,
                    self._unsupported_suffix_expression_end(text, end),
                )
                position = unsupported_end if unsupported_end > end else end
                continue
            if not self._safe_right_boundary(text, end):
                if self._match(text, end, self._numeric_tokens) is not None:
                    position = self._skip_number_run(text, end)
                else:
                    position += 1
                continue
            if value < 0 or value > self.max_value:
                position = end
                continue
            replacements.append((position, end, str(value)))
            position = end

        for start, end, value in reversed(replacements):
            text = text[:start] + value + text[end:]
        return text

    def canonicalize_number_words(self, text: str) -> str:
        """Canonicalize parsed Lao number spans with the paired renderer.

        Args:
            text: Lao text containing number words.

        Returns:
            Text with supported Lao cardinal expressions rendered canonically.
        """
        renderer = self.digits_to_words_normalizer_class()
        replacements = []
        position = 0
        while position < len(text):
            if position:
                previous_category = unicodedata.category(text[position - 1])
                if previous_category[0] in {"L", "M", "N"} and not self._is_lao_letter(
                    text[position - 1]
                ):
                    parsed = self._read_number(text, position)
                    if parsed is not None:
                        position = parsed[1]
                    elif self._match(text, position, self._numeric_tokens) is not None:
                        position = self._skip_number_run(text, position)
                    else:
                        position += 1
                    continue
            parsed = self._read_number(text, position)
            if parsed is None:
                token = self._match(text, position, self._numeric_tokens)
                if token is not None:
                    position = self._skip_number_run(text, position)
                else:
                    position += 1
                continue
            value, end = parsed
            if end <= position:
                raise ValueError("Lao number parser returned an invalid span")
            if self._has_adjacent_number_before(text, position):
                position = end
                continue
            if self._has_unsupported_context(text, position, end):
                unsupported_end = self._unsupported_pair_end(text, end)
                unsupported_end = max(
                    unsupported_end,
                    self._unsupported_suffix_expression_end(text, end),
                )
                record_event(
                    "ambiguous_expression_preserved",
                    "lao_word_canonicalization",
                    "unsupported_number_context",
                    (
                        text[position:unsupported_end]
                        if unsupported_end > end
                        else text[position:end]
                    ),
                    reason="Preserved Lao number words in an unsupported numeric context.",
                )
                position = unsupported_end if unsupported_end > end else end
                continue
            if not self._safe_right_boundary(text, end):
                if self._match(text, end, self._numeric_tokens) is not None:
                    position = self._skip_number_run(text, end)
                else:
                    position += 1
                continue
            if value < 0 or value > self.max_value:
                position = end
                continue
            canonical = renderer(str(value))
            if regex.search(r"\p{Nd}", canonical):
                position = end
                continue
            source = text[position:end]
            replacements.append((position, end, canonical))
            record_event(
                "numeric_expression_normalized",
                "lao_word_canonicalization",
                "number_word_canonicalization",
                source,
                canonical,
                reason="Canonicalized a parsed Lao cardinal with its paired renderer.",
            )
            position = end

        for start, end, canonical in reversed(replacements):
            text = text[:start] + canonical + text[end:]
        return text
