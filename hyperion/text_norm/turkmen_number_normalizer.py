"""Turkmen number normalization."""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_TURKMEN_UNITS = {
    0: "nol",
    1: "bir",
    2: "iki",
    3: "üç",
    4: "dört",
    5: "bäş",
    6: "alty",
    7: "ýedi",
    8: "sekiz",
    9: "dokuz",
}
_TURKMEN_TENS = {
    2: "ýigrimi",
    3: "otuz",
    4: "kyrk",
    5: "elli",
    6: "altmyş",
    7: "ýetmiş",
    8: "segsen",
    9: "togsan",
}


class TurkmenDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Turkmen cardinal integers through 999,999,999,999.

    Attributes:
        max_value: Largest supported nonnegative cardinal value.
    """

    max_value = 999_999_999_999
    _units = _TURKMEN_UNITS
    _tens = _TURKMEN_TENS
    _TMT_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}_])(?P<sign1>[+\-−]?)(?:(?P<prefix>TMT)\s*"
        r"(?P<sign2>[+\-−]?)\s*(?P<amount>"
        r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)(?:\s+(?P<prefix_scale>müň|million|milliard))?|(?P<amount2>"
        r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)(?:\s+(?P<suffix_scale>müň|million|milliard))?"
        r"\s*(?P<suffix>TMT))"
        r"(?![\p{L}\p{M}\p{N}_]|[.,]\p{Nd])",
        flags=regex.IGNORECASE,
    )
    _TMT_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}_])(?:"
        r"(?P<prefix_sign>[+\-−]?)(?P<prefix>TMT)\s*"
        r"(?P<prefix_number_sign>[+\-−]?)\s*"
        r"(?P<prefix_number>\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))|"
        r"(?P<suffix_number>[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))\s*"
        r"(?P<suffix>TMT))"
        r"(?![\p{L}\p{M}\p{N}_]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:\s*\+\s*\p{Nd}+(?:,\p{Nd}+)?)+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _ADDITIONAL_PATTERN = regex.compile(
        rf"(?:{_ARITHMETIC_PATTERN.pattern}|{_TMT_AMOUNT_PATTERN.pattern}|"
        rf"{_TMT_SCIENTIFIC_PATTERN.pattern})",
        flags=(
            _ARITHMETIC_PATTERN.flags
            | _TMT_AMOUNT_PATTERN.flags
            | _TMT_SCIENTIFIC_PATTERN.flags
        ),
    )
    _SCIENTIFIC_ADDITIONAL_PATTERN = BaseNumberNormalizer._SCIENTIFIC_LITERAL_PATTERN

    def __call__(self, text: str) -> str:
        """Expand supported Turkmen numeric expressions.

        Args:
            text: Turkmen text containing integer tokens.

        Returns:
            Text with supported cardinal integers spelled out.
        """
        text, originals = self.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_rich_expression,
            additional_pattern=regex.compile(
                rf"(?:{self._ADDITIONAL_PATTERN.pattern}|"
                rf"{self._SCIENTIFIC_ADDITIONAL_PATTERN.pattern})",
                flags=self._ADDITIONAL_PATTERN.flags
                | self._SCIENTIFIC_ADDITIONAL_PATTERN.flags,
            ),
        )
        text = self._replace_tmt_scientific_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_tmt_amounts(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="otur",
            negative_word="otrisatel",
            positive_word="položitel",
            percent_words=" göterim",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=True,
            ambiguous_single_grouping_separator=True,
        )
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace,
            text,
        )
        return self.restore_protected_numbers(text, originals)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    @classmethod
    def _replace_tmt_amounts(cls, text: str) -> str:
        """Expand only explicitly identified TMT amounts with two decimals."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            if match.group("sign1") and match.group("sign2"):
                return match.group()
            sign = match.group("sign1") or match.group("sign2")
            amount = match.group("amount") or match.group("amount2")
            scale = match.group("prefix_scale") or match.group("suffix_scale")
            parsed = cls._parse_tmt_amount(amount, scale=scale)
            if parsed is None:
                return match.group()
            whole, minor = parsed
            if whole > cls.max_value:
                return match.group()
            parts = []
            if whole or not minor:
                parts.append(f"{normalizer._spell(whole)} manat")
            if minor:
                parts.append(f"{normalizer._spell(minor)} teňňe")
            result = " we ".join(parts)
            if sign in {"-", "−"}:
                result = f"otrisatel {result}"
            elif sign == "+":
                result = f"položitel {result}"
            return result

        return cls._TMT_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_rich_expression(cls, token: str) -> bool:
        """Check whether a complete formatted expression has a renderer."""
        if cls._is_supported_tmt_scientific_amount(token):
            return True
        scientific = cls._scientific_components(token)
        if scientific is not None:
            return len(scientific[1]) == 1 and 1 <= int(scientific[1]) <= 9
        match = cls._TMT_AMOUNT_PATTERN.fullmatch(token)
        if match:
            amount = match.group("amount") or match.group("amount2")
            scale = match.group("prefix_scale") or match.group("suffix_scale")
            parsed = cls._parse_tmt_amount(amount, scale=scale)
            return parsed is not None and parsed[0] <= cls.max_value
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=True,
            ambiguous_single_grouping_separator=True,
            allow_positive_sign=True,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Turkmen scientific notation without evaluating its exponent."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render supported notation with explicit Turkmen math vocabulary."""
        rendered = self._render_scientific_expression(match.group())
        return rendered if rendered is not None else match.group()

    def _render_scientific_expression(self, token: str) -> str | None:
        """Render one validated scientific literal, or return ``None``."""
        parts = self._scientific_components(token)
        if parts is None:
            return None
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) != 1 or not 1 <= int(integer_digits) <= 9:
            return None

        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " otur " + " ".join(
                self._units[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = f"otrisatel {mantissa}"
        elif sign == "+":
            mantissa = f"položitel {mantissa}"

        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = f"otrisatel {exponent}"
        elif exponent_sign == "+":
            exponent = f"položitel {exponent}"

        # The 2024 Turkmen mathematics glossary supplies ``köpeltmek`` for
        # multiplication and ``dereje`` for exponent/power. This fixed phrase
        # is a deterministic scoring convention; the sources do not provide
        # a complete spoken scientific-notation sentence.
        return f"{mantissa} köpeltmek on dereje {exponent}"

    @classmethod
    def _tmt_scientific_components(cls, token: str) -> str | None:
        """Return the scientific literal from a supported explicit TMT form."""
        match = cls._TMT_SCIENTIFIC_PATTERN.fullmatch(token)
        if match is None:
            return None
        if match.group("prefix"):
            signs = (
                match.group("prefix_sign") or "",
                match.group("prefix_number_sign") or "",
            )
            if sum(bool(sign) for sign in signs) > 1:
                return None
            number = signs[0] + signs[1] + match.group("prefix_number")
        else:
            number = match.group("suffix_number")
        parts = cls._scientific_components(number)
        if parts is None or len(parts[1]) != 1 or not 1 <= int(parts[1]) <= 9:
            return None
        return number

    @classmethod
    def _is_supported_tmt_scientific_amount(cls, token: str) -> bool:
        return cls._tmt_scientific_components(token) is not None

    def _replace_tmt_scientific_amounts(self, text: str) -> str:
        """Speak explicit TMT scientific literals followed by ``manat``."""

        def replace(match: regex.Match[str]) -> str:
            number = self._tmt_scientific_components(match.group())
            if number is None:
                return match.group()
            words = self._render_scientific_expression(number)
            return f"{words} manat" if words is not None else match.group()

        return self._TMT_SCIENTIFIC_PATTERN.sub(replace, text)

    @staticmethod
    def _parse_tmt_amount(
        amount: str, *, scale: str | None = None
    ) -> tuple[int, int] | None:
        """Parse Turkmen-localized TMT amounts without rounding."""
        integer, comma, fraction = amount.partition(",")
        if scale is not None and comma:
            return None
        if comma and len(fraction) not in {1, 2}:
            return None
        if not comma:
            fraction = ""
        groups = regex.split(r"[. \u00a0\u202f]", integer)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        digits = "".join(groups)
        if len(digits) > 1 and unicodedata.decimal(digits[0]) == 0:
            return None
        try:
            whole = int("".join(str(int(char)) for char in digits))
            minor_digits = "".join(str(int(char)) for char in fraction)
        except ValueError:
            return None
        if scale is not None:
            multiplier = {
                "müň": 1_000,
                "million": 1_000_000,
                "milliard": 1_000_000_000,
            }.get(scale.casefold())
            if multiplier is None:
                return None
            whole *= multiplier
        minor = int((minor_digits + "0")[:2]) if minor_digits else 0
        return whole, minor

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return "on" if value == 10 else f"on {self._units[value - 10]}"
        tens, units = divmod(value, 10)
        result = self._tens[tens]
        return result if units == 0 else f"{result} {self._units[units]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        result = "ýüz" if hundreds == 1 else f"{self._units[hundreds]} ýüz"
        return result if remainder == 0 else f"{result} {self._under_100(remainder)}"

    def _under_1m(self, value: int) -> str:
        if value < 1000:
            return self._under_1000(value)
        thousands, remainder = divmod(value, 1000)
        result = "müň" if thousands == 1 else f"{self._under_1000(thousands)} müň"
        return result if remainder == 0 else f"{result} {self._under_1000(remainder)}"

    def _spell(self, value: int) -> str:
        if value < 1_000_000:
            return self._under_1m(value)
        billions, remainder = divmod(value, 1_000_000_000)
        if billions:
            result = f"{self._under_1000(billions)} milliard"
            if remainder == 0:
                return result
            return f"{result} {self._spell(remainder)}"
        millions, remainder = divmod(value, 1_000_000)
        result = f"{self._under_1000(millions)} million"
        return result if remainder == 0 else f"{result} {self._under_1m(remainder)}"


class TurkmenWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Turkmen cardinal words with Turkmen-specific scale composition.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word class for API metadata.
        max_value: Largest cardinal value accepted by this parser.
    """

    digits_to_words_normalizer_class = TurkmenDigitsToWordsNumberNormalizer
    max_value = TurkmenDigitsToWordsNumberNormalizer.max_value
    _units = {word: value for value, word in _TURKMEN_UNITS.items()}
    _tens = {word: value * 10 for value, word in _TURKMEN_TENS.items()}
    _number_words = (
        set(_units)
        | set(_tens)
        | {
            "on",
            "ýüz",
            "müň",
            "million",
            "milliard",
        }
    )

    def __init__(self) -> None:
        """Retain the paired renderer attribute provided by the old API."""
        self.digits_to_words_normalizer = self.digits_to_words_normalizer_class()

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word == "on":
            if start + 1 < len(words) and words[start + 1] in cls._units:
                unit = cls._units[words[start + 1]]
                if unit == 0:
                    return None
                return 10 + unit, start + 2
            return 10, start + 1
        if word in cls._tens:
            value = cls._tens[word]
            if start + 1 < len(words) and words[start + 1] in cls._units:
                unit = cls._units[words[start + 1]]
                if unit == 0:
                    return None
                value += unit
                return value, start + 2
            return value, start + 1
        if word in cls._units:
            return cls._units[word], start + 1
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] == "ýüz":
            value, end = 100, start + 1
        elif start + 1 < len(words) and words[start + 1] == "ýüz":
            coefficient = cls._units.get(words[start])
            if coefficient is None or coefficient in {0, 1}:
                return None
            value, end = coefficient * 100, start + 2
        else:
            return cls._parse_under_hundred(words, start)

        remainder = cls._parse_under_hundred(words, end)
        if remainder is not None:
            if remainder[0] == 0:
                return None
            value += remainder[0]
            end = remainder[1]
        return value, end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start < len(words) and words[start] == "müň":
            end = start + 1
            remainder = cls._parse_under_thousand(words, end)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                return 1_000 + remainder[0], remainder[1]
            return 1_000, end
        first = cls._parse_under_thousand(words, start)
        if first is None:
            return None
        group, end = first
        if group == 0:
            return 0, end

        total = 0
        previous_scale = 1_000_000_000_000
        scales = {"milliard": 1_000_000_000, "million": 1_000_000, "müň": 1_000}
        while end < len(words) and words[end] in scales:
            scale = scales[words[end]]
            if scale >= previous_scale:
                return None
            total += group * scale
            previous_scale = scale
            end += 1
            if end == len(words):
                return (total, end) if total <= cls.max_value else None
            parsed = cls._parse_under_thousand(words, end)
            if parsed is None:
                return None
            group, end = parsed
            if group == 0:
                return None

        value = total + group
        return (value, end) if value <= cls.max_value else None

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        parsed = cls._parse_number_words(words, start)
        if parsed is None:
            return False
        value, end = parsed
        # ``bir`` is also the indefinite article; bare ``ýüz`` means “face”.
        return not (end == start + 1 and value in {1, 100})
