"""Burmese cardinal and numeric-expression normalization.

Digit-to-words supports cardinals through 999,999,999,999, signed values,
digitwise decimals and percentages, scientific notation, and explicitly
identified MMK/``ကျပ်`` amounts. MMK amounts support up to two fractional
digits and exact scaled kyat/pya expressions; scientific expressions preserve
the exponent rather than evaluating it. Sources and the limits of independent
validation are documented in ``docs/text_norm_language_support.rst`` under
Burmese.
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

_BURMESE_UNITS = {
    "တစ်": 1,
    "နှစ်": 2,
    "သုံး": 3,
    "လေး": 4,
    "ငါး": 5,
    "ခြောက်": 6,
    "ခုနစ်": 7,
    "ခုနှစ်": 7,
    "ရှစ်": 8,
    "ကိုး": 9,
}
_BURMESE_TENS = ("ဆယ့်", "ဆယ်")
_BURMESE_SCALES = (
    (1_000_000, "သန်း"),
    (100_000, "သိန်း"),
    (10_000, "သောင်း"),
)
_BURMESE_CLASSIFIERS = ("ယောက်", "ခွက်", "ခု", "လုံး")
_BURMESE_GREGORIAN_MONTHS = (
    "ဇန်နဝါရီ",
    "ဇန်",
    "ဖေဖော်ဝါရီ",
    "ဖေ",
    "မတ်",
    "ဧပြီ",
    "မေ",
    "ဇွန်",
    "ဇူလိုင်",
    "ဇူ",
    "ဩဂုတ်",
    "စက်တင်ဘာ",
    "စက်",
    "အောက်တိုဘာ",
    "အောက်",
    "နိုဝင်ဘာ",
    "နို",
    "ဒီဇင်ဘာ",
    "ဒီ",
)
_BURMESE_TEMPORAL_MARKERS = (
    "နာရီခွဲ",
    "နာရီကြာ",
    "နာရီ",
    "မိနစ်ကြာ",
    "မိနစ်",
    "စက္ကန့်ကြာ",
    "စက္ကန့်",
    "ခုနှစ်",
    "နှစ်ကြာရင်",
    "နှစ်",
    "သီတင်းပတ်",
    "ပတ်",
    "ရက်",
    "လ",
)
_BURMESE_TIME_PERIODS = ("မနက်", "နေ့လယ်", "ညနေ", "ည")


def _has_right_boundary(text: str, end: int) -> bool:
    return end == len(text) or text[end].isspace() or text[end] in "၊,։:"


def _is_myanmar_char(char: str) -> bool:
    codepoint = ord(char)
    return (
        0x1000 <= codepoint <= 0x109F
        or 0xA9E0 <= codepoint <= 0xA9FF
        or 0xAA60 <= codepoint <= 0xAA7F
    )


def _has_burmese_date_time_context(text: str, start: int, end: int) -> bool:
    """Return whether a numeral is adjacent to a sourced date/time marker."""
    before = text[:start].rstrip(" \t\r\n၊,։")
    after = text[end:].lstrip(" \t\r\n၊,։")
    left_markers = (*_BURMESE_GREGORIAN_MONTHS, *_BURMESE_TIME_PERIODS)
    for marker in left_markers:
        if before.endswith(marker):
            marker_start = len(before) - len(marker)
            if marker_start == 0 or not _is_myanmar_char(before[marker_start - 1]):
                return True

    right_markers = (
        *_BURMESE_GREGORIAN_MONTHS,
        *_BURMESE_TEMPORAL_MARKERS,
        *_BURMESE_TIME_PERIODS,
    )
    for marker in right_markers:
        if after.startswith(marker):
            marker_end = len(marker)
            if _has_right_boundary(after, marker_end):
                return True
            if marker in {"နာရီ", "မိနစ်", "စက္ကန့်"} and after[marker_end:].startswith(
                "ကြာ"
            ):
                return True
    return False


class BurmeseDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Burmese cardinals and supported numeric expressions.

    Attributes:
        max_value: Largest supported cardinal value.
    """

    max_value = 999_999_999_999
    _units = {
        0: "သုည",
        1: "တစ်",
        2: "နှစ်",
        3: "သုံး",
        4: "လေး",
        5: "ငါး",
        6: "ခြောက်",
        7: "ခုနစ်",
        8: "ရှစ်",
        9: "ကိုး",
    }
    _scales = (
        (1_000_000, "သန်း"),
        (100_000, "သိန်း"),
        (10_000, "သောင်း"),
        (1_000, "ထောင်"),
        (100, "ရာ"),
    )
    _NUMBER = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
    _AMOUNT = rf"{_NUMBER}(?:\.\p{{Nd}}{{1,2}})?"
    _SCALED_AMOUNT = rf"{_NUMBER}(?:\.\p{{Nd}}{{1,18}})?"
    _CURRENCY_SCALE = r"(?P<scale>ထောင်|သောင်း|သိန်း|သန်း)"
    _SCALED_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>(?i:MMK))\s*"
        rf"(?P<prefix_sign>[+\-−]?)\s*(?P<prefix_amount>{_SCALED_AMOUNT})\s*"
        rf"{_CURRENCY_SCALE}|(?P<suffix_amount>{_SCALED_AMOUNT})\s*"
        rf"{_CURRENCY_SCALE}\s*(?P<suffix>(?i:MMK)|ကျပ်))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>(?i:MMK))\s*"
        rf"(?P<prefix_sign>[+\-−]?)\s*(?P<prefix_amount>{_AMOUNT})|"
        rf"(?P<suffix_amount>{_AMOUNT})\s*(?P<suffix>(?i:MMK)|ကျပ်))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _NUMERIC_EXPRESSION_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)(?P<number>{_NUMBER}(?:\.\p{{Nd}}+)?)"
        r"(?P<percent>\s*(?:%|％))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,]\p{Nd})"
    )

    def __call__(self, text: str) -> str:
        """Expand supported numbers and MMK amounts, preserving unsupported forms.

        Args:
            text: Burmese text containing numeric tokens.

        Returns:
            Text with supported Burmese numeric expressions spelled out.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._SCALED_CURRENCY_PATTERN.sub(self._replace_scaled_currency, text)
        text = self._CURRENCY_PATTERN.sub(self._replace_currency, text)
        text = self._NUMERIC_EXPRESSION_PATTERN.sub(self._replace_expression, text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            lambda match: self._replace_in_context(text, match),
            text,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect unsupported forms while admitting researched Burmese syntax."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_expression,
            additional_pattern=regex.compile(
                rf"(?:{cls._SCALED_CURRENCY_PATTERN.pattern})|"
                rf"(?:{cls._CURRENCY_PATTERN.pattern})"
            ),
        )

    @classmethod
    def _is_supported_expression(cls, token: str) -> bool:
        if cls._scientific_components(token) is not None:
            return True
        scaled_currency = cls._SCALED_CURRENCY_PATTERN.fullmatch(token)
        if scaled_currency is not None:
            return cls._scaled_currency_value(scaled_currency) is not None
        currency = cls._CURRENCY_PATTERN.fullmatch(token)
        if currency is not None:
            if currency.group("sign") and currency.group("prefix_sign"):
                return False
            amount = currency.group("prefix_amount") or currency.group("suffix_amount")
            parsed = cls._parse_grouped_number(amount)
            return (
                parsed is not None
                and parsed[0] <= cls.max_value
                and len(parsed[1]) <= 2
            )
        match = cls._NUMERIC_EXPRESSION_PATTERN.fullmatch(token)
        if match is None:
            return False
        parsed = cls._parse_grouped_number(match.group("number"))
        return parsed is not None and parsed[0] <= cls.max_value

    @classmethod
    def _scaled_currency_value(cls, match: regex.Match[str]):
        """Return exact kyat and pya values for an explicitly marked scale amount."""
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        parsed = cls._parse_grouped_number(amount)
        if parsed is None:
            return None
        integer, fraction = parsed
        if integer > cls.max_value:
            return None
        scale = {
            "ထောင်": 1_000,
            "သောင်း": 10_000,
            "သိန်း": 100_000,
            "သန်း": 1_000_000,
        }[match.group("scale")]
        numerator = integer * 10 ** len(fraction) + (int(fraction) if fraction else 0)
        numerator *= scale * 100
        denominator = 10 ** len(fraction)
        if numerator % denominator:
            return None
        total_pya = numerator // denominator
        kyat, pya = divmod(total_pya, 100)
        if kyat > cls.max_value:
            return None
        return kyat, pya

    def _replace_scaled_currency(self, match: regex.Match[str]) -> str:
        """Expand an exact scaled MMK amount to kyat and pya words."""
        value = self._scaled_currency_value(match)
        if value is None:
            return match.group()
        kyat, pya = value
        parts = []
        if kyat or not pya:
            parts.extend((self._spell(kyat), "ကျပ်"))
        if pya:
            parts.extend((self._spell(pya), "ပြား"))
        words = " ".join(parts)
        sign = match.group("sign") or match.group("prefix_sign")
        if sign in {"-", "−"}:
            return f"အနုတ် {words}"
        if sign == "+":
            return f"အပေါင်း {words}"
        return words

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse supported Burmese scientific notation without evaluating it."""
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )
        if parts is None:
            return None
        _, integer_digits, _, _, _ = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        return parts

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render the sourced Burmese index-notation reading of a power."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " ဒသမ " + " ".join(
                self._units[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "အနုတ် " + mantissa
        elif sign == "+":
            mantissa = "အပေါင်း " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "အနုတ် " + exponent
        elif exponent_sign == "+":
            exponent = "အပေါင်း " + exponent
        # The Ministry textbook reads powers as “base + exponent + ထပ်”.
        # “မြှောက်” joins the coefficient to the power-of-ten term.
        return f"{mantissa} မြှောက် ဆယ် {exponent}ထပ်"

    @staticmethod
    def _ascii_digits(value: str) -> str:
        return "".join(str(unicodedata.decimal(char)) for char in value)

    @classmethod
    def _parse_grouped_number(cls, token: str) -> tuple[int, str] | None:
        integer, dot, fraction = token.partition(".")
        groups = integer.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        integer_digits = cls._ascii_digits("".join(groups))
        fraction_digits = cls._ascii_digits(fraction) if dot else ""
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        if len(fraction_digits) > 18:
            return None
        return int(integer_digits), fraction_digits

    def _replace_currency(self, match: regex.Match[str]) -> str:
        if match.group("sign") and match.group("prefix_sign"):
            return match.group()
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        parsed = self._parse_grouped_number(amount)
        if parsed is None or parsed[0] > self.max_value:
            return match.group()
        words = self._spell(parsed[0])
        sign = match.group("sign") or match.group("prefix_sign")
        pya = int(parsed[1].ljust(2, "0")) if parsed[1] else 0
        amount_parts = []
        if parsed[0] or not pya:
            amount_parts.extend((words, "ကျပ်"))
        if pya:
            amount_parts.extend((self._spell(pya), "ပြား"))
        amount_words = " ".join(amount_parts)
        if sign in {"-", "−"}:
            return f"အနုတ် {amount_words}"
        if sign == "+":
            return f"အပေါင်း {amount_words}"
        return amount_words

    def _replace_expression(self, match: regex.Match[str]) -> str:
        number = match.group("number")
        parsed = self._parse_grouped_number(number)
        if parsed is None or parsed[0] > self.max_value:
            return match.group()
        value, fraction = parsed
        if (
            not match.group("sign")
            and not fraction
            and not match.group("percent")
            and "," not in number
        ):
            return match.group()
        parts = []
        if match.group("sign") in {"-", "−"}:
            parts.append("အနုတ်")
        elif match.group("sign") == "+":
            parts.append("အပေါင်း")
        parts.append(self._spell(value))
        if fraction:
            parts.append("ဒသမ")
            parts.extend(self._units[int(digit)] for digit in fraction)
        if match.group("percent"):
            parts.append("ရာခိုင်နှုန်း")
        return " ".join(parts)

    def _replace_in_context(self, text: str, match: re.Match[str]) -> str:
        """Keep numeric date and time expressions outside cardinal rendering."""
        if _has_burmese_date_time_context(text, match.start(), match.end()):
            return match.group()
        return self._replace(match)

    def _replace(self, match: re.Match[str]) -> str:
        token = match.group()
        if len(token) > 1 and token.startswith("0"):
            return token
        value = int(token)
        if value > self.max_value:
            return match.group()
        return self._spell(value)

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value == 10:
            return "ဆယ်"
        if value < 20:
            return f"ဆယ့်{self._units[value - 10]}"
        tens, units = divmod(value, 10)
        prefix = f"{self._units[tens]}ဆယ်"
        return prefix if not units else f"{self._units[tens]}ဆယ့်{self._units[units]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        prefix = ("" if hundreds == 1 else self._units[hundreds]) + "ရာ"
        return prefix if not remainder else f"{prefix}့{self._under_100(remainder)}"

    def _under_10000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        parts = []
        remainder = value
        for scale, word, creaky in ((1000, "ထောင်", "ထောင့်"), (100, "ရာ", "ရာ့")):
            coefficient, remainder = divmod(remainder, scale)
            if not coefficient:
                continue
            if coefficient == 1:
                word = creaky if remainder else word
                parts.append(word)
            else:
                parts.append(self._units[coefficient] + (creaky if remainder else word))
        if remainder:
            words = self._under_100(remainder)
            if value >= 1000 and remainder >= 10 and remainder % 10:
                tens, units = divmod(remainder, 10)
                words = f"{self._units[tens]}ဆယ့် {self._units[units]}"
            parts.append(words)
        return "".join(parts)

    def _spell(self, value: int) -> str:
        if value < 1_000_000:
            return self._spell_below_million(value)

        millions, remainder = divmod(value, 1_000_000)
        million_count = self._spell_below_million(millions)
        if millions >= 1_000:
            leading_scale = next(
                scale for scale, _ in self._scales[1:] if millions >= scale
            )
            if millions // leading_scale == 1:
                # Spell the leading one explicitly in a coefficient such as
                # ``one thousand million``; standalone scale words may omit it.
                million_count = "တစ်" + million_count
        words = f"{million_count}သန်း"
        if remainder:
            words += " " + self._spell_below_million(remainder)
        return words

    def _spell_below_million(self, value: int) -> str:
        """Spell a value below one million with Burmese lakh scales."""
        if value < 10_000:
            return self._under_10000(value)
        parts = []
        remainder = value
        for scale, word in self._scales[1:]:
            coefficient, remainder = divmod(remainder, scale)
            if not coefficient:
                continue
            coefficient_words = self._under_10000(coefficient)
            if coefficient == 1 and scale < 1_000_000:
                coefficient_words = ""
            if remainder and scale == 1_000:
                word = "ထောင့်"
            elif remainder and scale == 100:
                word = "ရာ့"
            part = f"{coefficient_words}{word}"
            parts.append(part)
        if remainder:
            if remainder >= 10 and remainder % 10:
                tens, units = divmod(remainder, 10)
                parts.append(f"{self._units[tens]}ဆယ့် {self._units[units]}")
            else:
                parts.append(self._under_10000(remainder))
        return " ".join(parts)


class BurmeseWordToDigitsNumberNormalizer(WordToDigitsNumberNormalizer):
    """Convert supported Burmese cardinal expressions to digits.

    The parser recognizes sourced Burmese place-value composition through
    9,999,999. It preserves bare one/two/three/7 forms when they are ambiguous
    with ordinary words, and converts them in compounds or before a sourced
    counter. Unsupported numeric constructions are retained in full.

    Attributes:
    digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest cardinal value accepted by this independent parser.
    """

    digits_to_words_normalizer_class = BurmeseDigitsToWordsNumberNormalizer
    max_value = 9_999_999
    _BURMESE_TENS = _BURMESE_TENS
    _unit_forms = tuple(sorted(_BURMESE_UNITS, key=len, reverse=True))
    _unit_values = _BURMESE_UNITS
    _scale_forms = {word: value for value, word in _BURMESE_SCALES}
    _number_starts = (
        *_unit_forms,
        "သုည",
        "ဆယ့်",
        "ဆယ်",
        "ရာ့",
        "ရာ",
        "ထောင့်",
        "ထောင်",
        "သောင်း",
        "သိန်း",
        "သန်း",
    )
    _unsupported_suffixes = (
        "ဒသမ",
        "ပုံ",
        "ဝက်",
        "ကျပ်",
        "ရာခိုင်နှုန်း",
        "မြောက်",
    )
    _unsupported_prefixes = ("အနုတ်", "အနှုတ်", "မိုင်နပ်")

    @staticmethod
    def _is_myanmar_char(char: str) -> bool:
        return _is_myanmar_char(char)

    @staticmethod
    def _is_myanmar_punctuation(char: str) -> bool:
        return char in {"၊", "။"}

    @classmethod
    def _match(
        cls, text: str, start: int, forms: tuple[str, ...]
    ) -> tuple[str, int] | None:
        for form in sorted(forms, key=len, reverse=True):
            if text.startswith(form, start):
                return form, start + len(form)
        return None

    @classmethod
    def _skip_spaces(cls, text: str, position: int) -> int:
        while (
            position < len(text)
            and text[position].isspace()
            and not BaseNumberNormalizer._contains_sentence_boundary(text[position])
        ):
            position += 1
        return position

    @classmethod
    def _read_unit(cls, text: str, start: int) -> tuple[int, int] | None:
        matched = cls._match(text, start, cls._unit_forms)
        if matched is None:
            return None
        word, end = matched
        return cls._unit_values[word], end

    @classmethod
    def _read_under_100(cls, text: str, start: int) -> tuple[int, int] | None:
        if text.startswith("ဆယ့်", start):
            position = cls._skip_spaces(text, start + len("ဆယ့်"))
            unit = cls._read_unit(text, position)
            return (10 + unit[0], unit[1]) if unit is not None else None
        if text.startswith("တစ်ဆယ်", start):
            end = start + len("တစ်ဆယ်")
            # Wikipedia's independently sourced number table lists the
            # less-common forms တစ်ဆယ်တစ် and တစ်ဆယ်နှစ် for 11 and 12.
            # Burmese 11–19 ordinarily omit တစ်, so do not generalize this
            # spelling to other units without separate evidence.
            unit = cls._read_unit(text, end)
            if unit is not None and unit[0] in {1, 2}:
                return 10 + unit[0], unit[1]
            return 10, end
        if text.startswith("ဆယ်", start):
            end = start + len("ဆယ်")
            unit = cls._read_unit(text, end)
            return (10 + unit[0], unit[1]) if unit is not None else (10, end)

        unit = cls._read_unit(text, start)
        if unit is None:
            return None
        value, end = unit
        marker = cls._match(text, end, cls._BURMESE_TENS)
        if marker is None:
            return value, end
        marker_word, marker_end = marker
        if marker_word == "ဆယ်":
            return value * 10, marker_end
        marker_end = cls._skip_spaces(text, marker_end)
        remainder = cls._read_unit(text, marker_end)
        if remainder is not None:
            return value * 10 + remainder[0], remainder[1]
        # Keeler records the series-counting form ခွန် for the final seven in
        # 77. Accept it only as a unit after a tens marker; bare ခွန် remains
        # untouched because this is a context-specific spoken variant.
        if value == 7 and text.startswith("ခြွန်", marker_end):
            return 77, marker_end + len("ခြွန်")
        # Omniglot lists ``ခြောက်ဆယ့်`` as a 60 variant; other exact tens
        # retain the non-creaky ``ဆယ်`` spelling.
        if value == 6:
            return 60, marker_end
        return None

    @classmethod
    def _read_under_1000(cls, text: str, start: int) -> tuple[int, int] | None:
        if text.startswith("ရာ့", start):
            marker_end = cls._skip_spaces(text, start + len("ရာ့"))
            remainder = cls._read_under_100(text, marker_end)
            return (100 + remainder[0], remainder[1]) if remainder is not None else None
        if text.startswith("ရာ", start):
            return 100, start + len("ရာ")

        coefficient = cls._read_unit(text, start)
        if coefficient is not None:
            marker = cls._match(text, coefficient[1], ("ရာ့", "ရာ"))
            if marker is not None:
                marker_word, marker_end = marker
                marker_end = cls._skip_spaces(text, marker_end)
                if marker_word == "ရာ့":
                    remainder = cls._read_under_100(text, marker_end)
                    if remainder is not None:
                        return coefficient[0] * 100 + remainder[0], remainder[1]
                    if coefficient[0] == 5:
                        return 500, marker[1]
                    return None
                return coefficient[0] * 100, marker_end
        return cls._read_under_100(text, start)

    @classmethod
    def _read_under_10000(cls, text: str, start: int) -> tuple[int, int] | None:
        if text.startswith("ထောင်", start):
            marker_end = start + len("ထောင်")
            remainder = cls._read_under_1000(text, marker_end)
            return (
                (1000 + remainder[0], remainder[1])
                if remainder is not None
                else (1000, marker_end)
            )
        if text.startswith("ထောင့်", start):
            marker_end = cls._skip_spaces(text, start + len("ထောင့်"))
            remainder = cls._read_under_1000(text, marker_end)
            return (
                (1000 + remainder[0], remainder[1]) if remainder is not None else None
            )

        coefficient = cls._read_unit(text, start)
        if coefficient is not None:
            marker = cls._match(text, coefficient[1], ("ထောင့်", "ထောင်"))
            if marker is not None:
                marker_word, marker_end = marker
                marker_end = cls._skip_spaces(text, marker_end)
                if marker_word == "ထောင့်":
                    remainder = cls._read_under_1000(text, marker_end)
                    return (
                        (coefficient[0] * 1000 + remainder[0], remainder[1])
                        if remainder is not None
                        else None
                    )
                remainder = cls._read_under_1000(text, marker_end)
                return (
                    (coefficient[0] * 1000 + remainder[0], remainder[1])
                    if remainder is not None
                    else (coefficient[0] * 1000, marker_end)
                )
        return cls._read_under_1000(text, start)

    @classmethod
    def _read_number(cls, text: str, start: int) -> tuple[int, int] | None:
        if text.startswith("သုည", start):
            return 0, start + len("သုည")

        # In common Burmese lakh-style expressions, သိန်း can precede a
        # multiplier of twenty or more (for example, သိန်းနှစ်ဆယ် = 2,000,000).
        if text.startswith("သိန်း", start):
            coefficient_start = cls._skip_spaces(text, start + len("သိန်း"))
            coefficient = cls._read_under_1000(text, coefficient_start)
            if coefficient is not None and coefficient[0] >= 20:
                return coefficient[0] * 100_000, coefficient[1]

        total = 0
        position = start
        consumed_scale = False
        for scale, marker in _BURMESE_SCALES:
            if scale == 100_000:
                coefficient = cls._read_under_100(text, position)
                if coefficient is not None and coefficient[0] > 19:
                    coefficient = None
            else:
                # The sourced composition uses a single digit before သန်း and
                # သောင်း. Multiword 1–19 coefficients are documented for
                # သိန်း only; don't generalize that rule to other scales.
                coefficient = cls._read_unit(text, position)
            if coefficient is not None:
                marker_start = cls._skip_spaces(text, coefficient[1])
                marker_match = cls._match(text, marker_start, (marker,))
                if marker_match is not None:
                    total += coefficient[0] * scale
                    position = cls._skip_spaces(text, marker_match[1])
                    consumed_scale = True
                    continue
            marker_match = cls._match(text, position, (marker,))
            if marker_match is not None:
                total += scale
                position = cls._skip_spaces(text, marker_match[1])
                consumed_scale = True

        remainder = cls._read_under_10000(text, position)
        if remainder is not None:
            total += remainder[0]
            position = remainder[1]
            consumed_scale = True
        return (total, position) if consumed_scale else None

    @classmethod
    def _has_numeric_start(cls, text: str, position: int) -> bool:
        return any(text.startswith(form, position) for form in cls._number_starts)

    @classmethod
    def _skip_numeric_run(cls, text: str, position: int) -> int:
        while position < len(text):
            matched = cls._read_number(text, position)
            if matched is None or matched[1] <= position:
                break
            position = cls._skip_spaces(text, matched[1])
            if not cls._has_numeric_start(text, position):
                break
        return position

    @classmethod
    def _skip_malformed_numeric_run(cls, text: str, position: int) -> int:
        """Skip adjacent Burmese number-like tokens after a failed parse.

        This prevents a valid-looking trailing token from being converted out
        of a malformed or unsupported expression (for example, a malformed
        hundred followed by ``သုည``).
        """
        while position < len(text):
            token_start = position
            while position < len(text) and cls._is_myanmar_char(text[position]):
                position += 1
            if position == token_start:
                break
            next_position = cls._skip_spaces(text, position)
            if next_position == position or not cls._has_numeric_start(
                text, next_position
            ):
                break
            position = next_position
        return position

    @classmethod
    def _safe_right_boundary(cls, text: str, end: int) -> bool:
        if end == len(text) or cls._is_myanmar_punctuation(text[end]):
            return True
        if cls._is_myanmar_char(text[end]):
            counter = next(
                (item for item in _BURMESE_CLASSIFIERS if text.startswith(item, end)),
                None,
            )
            if counter is None:
                return False
            after_counter = end + len(counter)
            if after_counter == len(text):
                return True
            following = text[after_counter]
            if cls._is_myanmar_char(following):
                return True
            return unicodedata.category(following)[0] not in {"L", "M", "N"}
        return unicodedata.category(text[end])[0] not in {"L", "M", "N"}

    @classmethod
    def _unsupported_context(cls, text: str, start: int, end: int) -> tuple[bool, int]:
        if _has_burmese_date_time_context(text, start, end):
            return True, end
        preceding = text[:start].rstrip()
        if preceding and BaseNumberNormalizer._is_unsupported_number_symbol(
            preceding[-1]
        ):
            return True, end
        if any(preceding.endswith(prefix) for prefix in cls._unsupported_prefixes):
            return True, end
        position = cls._skip_spaces(text, end)
        # Counters sit outside the parsed numeric span. Inspect after an
        # attached counter too, so ``three items + a symbol`` is not partially
        # converted while ordinary counter phrases remain eligible.
        counter = next(
            (item for item in _BURMESE_CLASSIFIERS if text.startswith(item, position)),
            None,
        )
        if counter is not None:
            ordinal_position = cls._skip_spaces(text, position + len(counter))
            # Judson §102 documents ordinal formation as cardinal + numeral
            # auxiliary + မြောက် (for example, နှစ်ယောက်မြောက်သောသား).
            # Ordinals are unsupported, so do not rewrite their cardinal part.
            if text.startswith("မြောက်", ordinal_position):
                return True, end
        symbol_position = cls._skip_spaces(
            text, position + len(counter) if counter is not None else position
        )
        if symbol_position < len(
            text
        ) and BaseNumberNormalizer._is_unsupported_number_symbol(text[symbol_position]):
            return True, end
        suffix = next(
            (
                item
                for item in cls._unsupported_suffixes
                if text.startswith(item, position)
            ),
            None,
        )
        if suffix is None:
            if text[position : position + 1] in {".", "/", ":", "%"}:
                next_position = cls._skip_spaces(text, position + 1)
                following = cls._read_number(text, next_position)
                if following is not None:
                    return True, following[1]
            return False, end
        position += len(suffix)
        if suffix in {"ဒသမ", "ပုံ"}:
            position = cls._skip_spaces(text, position)
            following = cls._read_number(text, position)
            if following is not None:
                position = following[1]
        return True, position

    def __call__(self, text: str) -> str:
        """Convert bounded Burmese cardinal spans while preserving context.

        Args:
            text: Burmese text containing number words.

        Returns:
            Text with recognized cardinal spans converted to digits.
        """
        replacements = []
        position = 0
        while position < len(text):
            if not self._has_numeric_start(text, position):
                position += 1
                continue
            start = position
            if start:
                previous_category = unicodedata.category(text[start - 1])
                if previous_category[0] in {"L", "M", "N"}:
                    position += 1
                    continue
            parsed = self._read_number(text, start)
            if parsed is None:
                position = self._skip_malformed_numeric_run(text, start)
                continue
            value, end = parsed
            if end <= start:
                raise ValueError("Burmese number parser returned an invalid span")
            if BaseNumberNormalizer._has_adjacent_numeric_character(text, start, end):
                position = end
                continue
            next_start = self._skip_spaces(text, end)
            gap_to_next = text[end:next_start]
            if (
                end < len(text)
                and not BaseNumberNormalizer._contains_sentence_boundary(gap_to_next)
                and self._has_numeric_start(text, next_start)
            ):
                position = self._skip_numeric_run(text, next_start)
                continue
            unsupported, skip_end = self._unsupported_context(text, start, end)
            if unsupported:
                position = max(end, skip_end)
                continue
            if not self._safe_right_boundary(text, end):
                position = end
                continue
            # Bare unit words can also be determiners, verbs, years, or
            # ordinary nouns. Require a counter for the most ambiguous ones.
            raw = text[start:end]
            if raw in {"တစ်", "နှစ်", "သုံး", "ခုနစ်", "ခုနှစ်"}:
                after = self._skip_spaces(text, end)
                if not any(
                    text.startswith(counter, after) for counter in _BURMESE_CLASSIFIERS
                ):
                    position = end
                    continue
            if value > self.max_value:
                position = end
                continue
            replacements.append((start, end, str(value)))
            position = end

        for start, end, value in reversed(replacements):
            text = text[:start] + value + text[end:]
        return text

    def canonicalize_number_words(self, text: str) -> str:
        """Canonicalize Burmese number words using the existing safe scanner.

        Args:
            text: Burmese text containing number words.

        Returns:
            Text with supported Burmese cardinal spans rendered canonically.
        """
        renderer = self.digits_to_words_normalizer_class()
        replacements = []
        position = 0
        while position < len(text):
            if not self._has_numeric_start(text, position):
                position += 1
                continue
            start = position
            if start and unicodedata.category(text[start - 1])[0] in {"L", "M", "N"}:
                position += 1
                continue
            parsed = self._read_number(text, start)
            if parsed is None:
                position = self._skip_malformed_numeric_run(text, start)
                continue
            value, end = parsed
            if end <= start:
                raise ValueError("Burmese number parser returned an invalid span")
            if BaseNumberNormalizer._has_adjacent_numeric_character(text, start, end):
                position = end
                continue
            next_start = self._skip_spaces(text, end)
            gap_to_next = text[end:next_start]
            if (
                end < len(text)
                and not BaseNumberNormalizer._contains_sentence_boundary(gap_to_next)
                and self._has_numeric_start(text, next_start)
            ):
                position = self._skip_numeric_run(text, next_start)
                continue
            unsupported, skip_end = self._unsupported_context(text, start, end)
            if unsupported:
                record_event(
                    "ambiguous_expression_preserved",
                    "burmese_word_canonicalization",
                    "unsupported_number_context",
                    text[start : max(end, skip_end)],
                    reason="Preserved Burmese number words in an unsupported context.",
                )
                position = max(end, skip_end)
                continue
            if not self._safe_right_boundary(text, end):
                position = end
                continue
            raw = text[start:end]
            if raw in {"တစ်", "နှစ်", "သုံး", "ခုနစ်", "ခုနှစ်"}:
                after = self._skip_spaces(text, end)
                if not any(
                    text.startswith(counter, after) for counter in _BURMESE_CLASSIFIERS
                ):
                    position = end
                    continue
            if value > self.max_value:
                position = end
                continue
            canonical = renderer(str(value))
            if regex.search(r"\p{Nd}", canonical):
                position = end
                continue
            replacements.append((start, end, canonical))
            record_event(
                "numeric_expression_normalized",
                "burmese_word_canonicalization",
                "number_word_canonicalization",
                raw,
                canonical,
                reason="Canonicalized a parsed Burmese cardinal with its paired renderer.",
            )
            position = end

        for start, end, canonical in reversed(replacements):
            text = text[:start] + canonical + text[end:]
        return text
