"""Bashkir cardinal and numeric-expression normalization.

Scientific percentages append the sourced ``процент`` term to the deterministic
scientific reading without evaluating the exponent. Currency-attached
scientific percentages remain unchanged.
"""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_BASHKIR_UNITS = {
    0: "нуль",
    1: "бер",
    2: "ике",
    3: "өс",
    4: "дүрт",
    5: "биш",
    6: "алты",
    7: "ете",
    8: "һигеҙ",
    9: "туғыҙ",
}
_BASHKIR_TENS = {
    2: "егерме",
    3: "утыҙ",
    4: "ҡырҡ",
    5: "илле",
    6: "алтмыш",
    7: "етмеш",
    8: "һикһән",
    9: "туҡһан",
}


class BashkirDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Bashkir cardinals, decimals, percentages, and ruble amounts.

    Attributes:
        max_value: Largest supported nonnegative cardinal value.
    """

    max_value = 999_999_999_999
    _GROUPING_SEPARATORS = (" ", "\u00a0", "\u202f")
    _DECIMAL_PERCENT_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        (",",), _GROUPING_SEPARATORS, allow_positive_sign=True
    )
    _SCIENTIFIC_NUMBER = (
        r"\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _RUB_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>₽|RUB)\s*"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>"
        r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)|(?P<suffix_amount>"
        r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)\s*(?P<suffix>₽|RUB))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _RUB_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])(?:"
        r"(?P<prefix_sign>[+\-−]?)(?P<prefix>₽|RUB)\s*"
        r"(?P<prefix_number_sign>[+\-−]?)\s*"
        r"(?P<prefix_number>\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))|"
        r"(?P<suffix_number>[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))\s*"
        r"(?P<suffix>₽|RUB))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:₽|RUB)\s*"
        rf"[+\-−]?\s*{_SCIENTIFIC_NUMBER}|[+\-−]?{_SCIENTIFIC_NUMBER}\s*"
        r"(?:₽|RUB))%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _units = _BASHKIR_UNITS
    units = _units
    _tens = _BASHKIR_TENS
    tens = _tens
    _scales = (
        (1_000_000_000, "миллиард"),
        (1_000_000, "миллион"),
        (1000, "мең"),
    )

    def __call__(self, text: str) -> str:
        """Expand supported integer tokens, leaving other numeric forms alone.

        Args:
            text: Bashkir text containing integer tokens.

        Returns:
            Text with supported cardinal integers spelled out.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_ruble_scientific_amounts(text)
        text = self._replace_ruble_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_decimals_percentages(text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect numeric forms outside the validated Bashkir subset."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{cls._RUB_SCIENTIFIC_PATTERN.pattern}|"
                rf"{cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern})",
                flags=cls._RUB_SCIENTIFIC_PATTERN.flags
                | cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags,
            ),
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        if cls._is_supported_ruble_amount(token):
            return True
        if cls._is_supported_ruble_scientific_amount(token):
            return True
        if cls._is_supported_scientific_percentage(token):
            return True
        scientific = cls._scientific_components(token)
        if scientific is not None:
            sign, integer_digits, fraction_digits, exponent_sign, _ = scientific
            return (
                not (len(integer_digits) > 1 and integer_digits.startswith("0"))
                and len(fraction_digits) <= 2
            )
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=cls._GROUPING_SEPARATORS,
            ambiguous_three_digit_fraction=False,
            ambiguous_single_grouping_separator=False,
            allow_positive_sign=True,
        ) and cls._fraction_is_supported(token)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Bashkir scientific notation without evaluating its exponent."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        if match is None:
            return False
        parts = cls._scientific_components(match.group("number"))
        if parts is None:
            return False
        _, integer_digits, fraction_digits, _, _ = parts
        return (
            not (len(integer_digits) > 1 and integer_digits.startswith("0"))
            and len(fraction_digits) <= 2
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render scientific Bashkir percentages without evaluating exponents."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_percentage(token):
                return token
            number = match.group("number")
            scientific = regex.fullmatch(rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", number)
            if scientific is None:
                return token
            words = self._render_scientific_expression(number)
            return f"{words} процент" if words is not None else token

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render scientific notation as a deterministic Bashkir math reading."""
        rendered = self._render_scientific_expression(match.group())
        return rendered if rendered is not None else match.group()

    def _render_scientific_expression(self, token: str) -> str | None:
        """Render a supported scientific literal without evaluating its power."""
        parts = self._scientific_components(token)
        if parts is None or not self._is_supported_numeric_expression(token):
            return None
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            denominator = "ундан" if len(fraction_digits) == 1 else "йөҙҙән"
            mantissa += f" бөтөн {denominator} {self._spell(int(fraction_digits))}"
        if sign in {"-", "−"}:
            mantissa = "тиҫкәре " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "тиҫкәре " + exponent
        elif exponent_sign == "+":
            exponent = "плюс " + exponent
        if sign == "+":
            mantissa = "плюс " + mantissa
        # Bashkir math sources attest ``тапҡырлау`` (multiplication),
        # ``дәрәжә`` (power), and ``дәрәжә күрһәткесе`` (exponent). The
        # complete phrase is a deterministic scoring convention, not a claim
        # that this is the sole natural spoken reading.
        return f"{mantissa} тапҡыр ун дәрәжә күрһәткесе {exponent}"

    @classmethod
    def _ruble_scientific_components(cls, token: str):
        """Return a validated scientific literal from an explicit RUB amount."""
        match = cls._RUB_SCIENTIFIC_PATTERN.fullmatch(token)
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
        if parts is None:
            return None
        _, integer_digits, fraction_digits, _, _ = parts
        if (len(integer_digits) > 1 and integer_digits.startswith("0")) or len(
            fraction_digits
        ) > 2:
            return None
        return number

    @classmethod
    def _is_supported_ruble_scientific_amount(cls, token: str) -> bool:
        return cls._ruble_scientific_components(token) is not None

    def _replace_ruble_scientific_amounts(self, text: str) -> str:
        """Render explicit RUB scientific expressions with the Bashkir unit."""

        def replace(match: regex.Match[str]) -> str:
            number = self._ruble_scientific_components(match.group())
            if number is None:
                return match.group()
            words = self._render_scientific_expression(number)
            return f"{words} һум" if words is not None else match.group()

        return self._RUB_SCIENTIFIC_PATTERN.sub(replace, text)

    @classmethod
    def _fraction_is_supported(cls, token: str) -> bool:
        match = cls._DECIMAL_PERCENT_PATTERN.fullmatch(token)
        return match is not None and (
            match.group("fraction") is None or len(match.group("fraction")) <= 2
        )

    @classmethod
    def _is_supported_ruble_amount(cls, token: str) -> bool:
        match = cls._RUB_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return (
            BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=cls._GROUPING_SEPARATORS,
            )
            is not None
        )

    def _replace_ruble_amounts(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_ruble_amount(match.group()):
                return match.group()
            sign = match.group("sign_before") or match.group("sign_after") or ""
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=self.max_value,
                decimal_separator=",",
                grouping_separators=self._GROUPING_SEPARATORS,
            )
            if parsed is None:
                return match.group()
            value, fraction = parsed
            parts = []
            if (
                value
                or fraction is None
                or (fraction is not None and not int(fraction))
            ):
                parts.append(f"{self._spell(value)} һум")
            if fraction is not None and int(fraction):
                parts.append(f"{self._spell(int(fraction.ljust(2, '0')))} тин")
            result = " ".join(parts)
            if sign in {"-", "−"}:
                return f"тиҫкәре {result}"
            if sign == "+":
                return f"плюс {result}"
            return result

        return self._RUB_AMOUNT_PATTERN.sub(replace, text)

    def _replace_decimals_percentages(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            integer = self._parse_grouped_integer(match.group("integer"))
            if integer is None or integer > self.max_value:
                return match.group()
            fraction = match.group("fraction")
            sign = match.group("sign") or ""
            words = self._spell(integer)
            if fraction is not None:
                denominator = "ундан" if len(fraction) == 1 else "йөҙҙән"
                fraction_value = int(self._decimal_digits(fraction))
                words = f"{words} бөтөн {denominator} {self._spell(fraction_value)}"
            if sign in {"-", "−"}:
                words = f"тиҫкәре {words}"
            elif sign == "+":
                words = f"плюс {words}"
            if match.group("percent"):
                words += " процент"
            return words

        return self._DECIMAL_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_grouped_integer(cls, text: str) -> int | None:
        for separator in cls._GROUPING_SEPARATORS:
            if separator in text:
                groups = text.split(separator)
                if not 1 <= len(groups[0]) <= 3 or any(
                    len(group) != 3 for group in groups[1:]
                ):
                    return None
                text = "".join(groups)
                break
        try:
            digits = "".join(str(unicodedata.decimal(char)) for char in text)
            if not digits or (len(digits) > 1 and digits.startswith("0")):
                return None
            return int(digits)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _decimal_digits(text: str) -> str:
        return "".join(str(unicodedata.decimal(char)) for char in text)

    def _replace(self, match: re.Match[str]) -> str:
        digits = "".join(str(unicodedata.decimal(char)) for char in match.group())
        if len(digits) > 1 and digits.startswith("0"):
            return match.group()
        value = int(digits)
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return f"ун {self._units[value - 10]}" if value > 10 else "ун"
        tens, units = divmod(value, 10)
        result = self._tens[tens]
        return result if not units else f"{result} {self._units[units]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        result = "йөҙ" if hundreds == 1 else f"{self._units[hundreds]} йөҙ"
        return result if not remainder else f"{result} {self._under_100(remainder)}"

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_1000(value)
        for scale, name in self._scales:
            if value >= scale:
                quotient, remainder = divmod(value, scale)
                if quotient == 1 and remainder == 0:
                    result = name
                else:
                    result = f"{self._under_1000(quotient)} {name}"
                if not remainder:
                    return result
                return f"{result} {self._spell(remainder)}"
        return str(value)


class BashkirWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Bashkir cardinal phrases with descending scale composition.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word converter.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = BashkirDigitsToWordsNumberNormalizer
    max_value = BashkirDigitsToWordsNumberNormalizer.max_value

    _units = {word: value for value, word in _BASHKIR_UNITS.items()}
    _tens = {word: value * 10 for value, word in _BASHKIR_TENS.items()}
    _scales = {"мең": 1_000, "миллион": 1_000_000, "миллиард": 1_000_000_000}
    _contexts = {
        "бөтөн",
        "ярты",
        "ярым",
        "сирек",
        "һум",
        "тийен",
        "доллар",
        "евро",
        "фунт",
        "рубль",
        "копейка",
        "процент",
        "проценты",
        "нөктә",
        "минус",
        "кире",
        "тиҫкәре",
        "сәғәт",
        "минут",
        "секунд",
        "йыл",
        "ай",
        "көн",
        "аҙна",
        "ғинуар",
        "февраль",
        "март",
        "апрель",
        "май",
        "июнь",
        "июль",
        "август",
        "сентябрь",
        "октябрь",
        "ноябрь",
        "декабрь",
        "триллион",
        "лап",
        "ләп",
        "лаған",
        "ләгән",
        "самаһы",
        "тирәһе",
        "ашыу",
        "артыҡ",
        "яҡын",
        "ти",
    }
    _ordinal_suffixes = ("нсы", "нсе", "ынсы", "ынсе", "енсе", "өнсө")
    _distributive_suffixes = ("ышар", "ешәр", "өшәр", "шар", "шәр", "ар", "әр")
    _fraction_case_suffixes = ("тан", "тән", "дан", "дән", "нан", "нән", "ҙан", "ҙән")
    _number_words = set(_units) | set(_tens) | set(_scales) | {"йөҙ", "ҙә"} | _contexts

    @classmethod
    def _has_numeric_suffix(cls, word: str, suffixes: tuple[str, ...]) -> bool:
        """Return whether a token is a supported numeric stem with a suffix."""
        return any(
            word.endswith(suffix)
            and word[: -len(suffix)]
            in (set(cls._units) | set(cls._tens) | set(cls._scales) | {"ун", "йөҙ"})
            for suffix in suffixes
        )

    @classmethod
    def _is_distributive_form(cls, word: str) -> bool:
        """Recognize sourced distributive forms for preservation only."""
        return cls._has_numeric_suffix(word, cls._distributive_suffixes)

    @classmethod
    def _is_fraction_denominator_form(cls, word: str) -> bool:
        """Recognize numeric stems with the sourced ablative case endings."""
        return cls._has_numeric_suffix(word, cls._fraction_case_suffixes)

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words or word.endswith(cls._ordinal_suffixes)

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word == "ун":
            if start + 1 < len(words) and words[start + 1] in cls._units:
                unit = cls._units[words[start + 1]]
                if unit:
                    return 10 + unit, start + 2
            return 10, start + 1
        if word in cls._units:
            return cls._units[word], start + 1
        if word in cls._tens:
            if start + 1 < len(words) and words[start + 1] in cls._units:
                unit = cls._units[words[start + 1]]
                if unit:
                    return cls._tens[word] + unit, start + 2
            return cls._tens[word], start + 1
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] == "йөҙ":
            value, cursor = 100, start + 1
        elif (
            start + 1 < len(words)
            and words[start] in cls._units
            and 1 <= cls._units[words[start]] <= 9
            and words[start + 1] == "йөҙ"
        ):
            value = cls._units[words[start]] * 100
            cursor = start + 2
        else:
            return cls._parse_under_hundred(words, start)

        if cursor < len(words) and words[cursor] == "ҙә":
            cursor += 1
            remainder = cls._parse_under_hundred(words, cursor)
            if remainder is None or remainder[0] == 0:
                return None
            return value + remainder[0], remainder[1]
        if cursor < len(words):
            remainder = cls._parse_under_hundred(words, cursor)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                return value + remainder[0], remainder[1]
        return value, cursor

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words) or words[start] in cls._contexts:
            return None

        total = 0
        cursor = start
        previous_scale = cls.max_value + 1
        saw_scale = False
        while cursor < len(words):
            if words[cursor] in cls._scales:
                coefficient, scale_at = 1, cursor
            else:
                group = cls._parse_under_thousand(words, cursor)
                if group is None:
                    return None
                coefficient, scale_at = group[0], group[1]
                if scale_at >= len(words) or words[scale_at] not in cls._scales:
                    if not saw_scale:
                        return group
                    if coefficient == 0:
                        return None
                    total += coefficient
                    if total <= cls.max_value:
                        return total, scale_at
                    return None

            scale = cls._scales[words[scale_at]]
            if scale >= previous_scale or coefficient <= 0 or coefficient >= 1_000:
                return None
            total += coefficient * scale
            if total > cls.max_value:
                return None
            previous_scale = scale
            cursor = scale_at + 1
            saw_scale = True

        return (total, cursor) if saw_scale else None

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        # бер is also an indefinite determiner; accept it at the beginning of
        # a numeral only when the following scale makes its numeric role clear.
        return words[start] != "бер" or (
            start + 1 < len(words)
            and (words[start + 1] in cls._scales or words[start + 1] == "йөҙ")
        )

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        previous = cls._previous_word_in_sentence(text, matches, start) or ""
        following = cls._following_word_in_sentence(text, matches, end) or ""
        if previous in cls._contexts or following in cls._contexts:
            return False
        if following and (
            cls._is_distributive_form(following)
            or cls._is_fraction_denominator_form(following)
        ):
            return False
        if previous and (
            cls._is_distributive_form(previous)
            or cls._is_fraction_denominator_form(previous)
            or previous == "бер"
        ):
            return False
        if re.search(r"[-‐‑‒–—]\s*$", text[: matches[start].start()]):
            return False
        if re.match(r"\s*[-‐‑‒–—]", text[matches[end - 1].end() :]):
            return False
        return not cls._has_adjacent_unsupported_number_symbol(
            text, matches, start, end
        )
