"""Tatar cardinal number normalization."""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class TatarDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Tatar cardinals and validated decimal and currency expressions.

    Attributes:
        max_value: Largest supported nonnegative cardinal value.
    """

    max_value = 999_999_999_999
    _GROUPING_SEPARATORS = (" ", "\u00a0", "\u202f")
    _DECIMAL_PERCENT_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        (",",), _GROUPING_SEPARATORS, allow_positive_sign=True
    )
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
    _RUB_SCIENTIFIC_NUMBER = (
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*\p{Nd}{2}"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*\s*[+\-−]?\p{Nd}+))"
    )
    _RUB_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign_before>[+\-−]?)"
        r"(?:(?P<prefix>₽|RUB)[ \u00a0\u202f]*"
        r"(?P<sign_after>[+\-−]?)[ \u00a0\u202f]*"
        rf"(?P<prefix_number>{_RUB_SCIENTIFIC_NUMBER})|"
        rf"(?P<suffix_number>{_RUB_SCIENTIFIC_NUMBER})"
        r"[ \u00a0\u202f]*(?P<suffix>₽|RUB))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰٪])",
        flags=regex.IGNORECASE,
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _RUB_SCIENTIFIC_PERCENT_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        rf"(?:(?:[+\-−]?(?:₽|RUB)\s*[+\-−]?\s*{_RUB_SCIENTIFIC_NUMBER})|"
        rf"(?:[+\-−]?{_RUB_SCIENTIFIC_NUMBER}\s*(?:₽|RUB)))%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ORDINAL_DIGITS_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,+\-−])"
        r"(?P<digits>\p{Nd}+(?:(?:[ \u00a0\u202f]+|[.,])\p{Nd}+)*)"
        r"[ \u00a0\u202f]*"
        r"(?P<suffix>нчы|нче)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+(?:,\p{Nd}+)?\s*"
        r"(?:\+|−|-|×|x|X|÷|/)\s*[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _units = {
        0: "ноль",
        1: "бер",
        2: "ике",
        3: "өч",
        4: "дүрт",
        5: "биш",
        6: "алты",
        7: "җиде",
        8: "сигез",
        9: "тугыз",
    }
    _tens = {
        2: "егерме",
        3: "утыз",
        4: "кырык",
        5: "илле",
        6: "алтмыш",
        7: "җитмеш",
        8: "сиксән",
        9: "туксан",
    }
    _scales = (
        (1_000_000_000, "миллиард"),
        (1_000_000, "миллион"),
        (1000, "мең"),
    )

    def __call__(self, text: str) -> str:
        """Expand supported Tatar cardinals and validated numeric expressions.

        Args:
            text: Tatar text containing supported numbers, percentages, or RUB amounts.

        Returns:
            Text with supported numeric expressions spelled out; unsupported forms
            are preserved unchanged.
        """
        # Numeric ordinal suffixes are explicit evidence that the digits are
        # ordinal (including in dates), so handle them before protecting
        # unsupported numeric tokens.
        text = self._replace_numeric_ordinals(text)
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_ruble_scientific_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = self._replace_ruble_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_decimal_percentages(text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    def _replace_numeric_ordinals(self, text: str) -> str:
        """Render explicitly marked Tatar ordinal numerals.

        Tatar grammar forms ordinals with a vowel-harmonic suffix on the final
        component only. For example, 26 нче is ``егерме алтынчы``. Numeric
        suffixes are accepted as written markers; the spoken output uses the
        suffix required by the final cardinal word.
        """

        def replace(match: regex.Match[str]) -> str:
            value = self._parse_grouped_integer(match.group("digits"))
            if value is None:
                return match.group()
            if not 1 <= value <= self.max_value:
                return match.group()
            return self._ordinalize(self._spell(value))

        return self._ORDINAL_DIGITS_PATTERN.sub(replace, text)

    @staticmethod
    def _ordinalize(cardinal: str) -> str:
        """Apply the sourced Tatar ordinal suffix to the final cardinal word."""
        words = cardinal.split()
        final_word = words[-1]
        vowels = "аәеёиөүыэюя"
        last_vowel = next(
            (char for char in reversed(final_word) if char in vowels), "а"
        )
        front_vowels = "әеёиөү"
        front = last_vowel in front_vowels
        suffix = (
            ("нче" if front else "нчы")
            if final_word[-1] in vowels
            else ("енче" if front else "ынчы")
        )
        words[-1] += suffix
        return " ".join(words)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect numeric expressions outside validated Tatar coverage."""
        additional_pattern = regex.compile(
            rf"(?:{cls._ORDINAL_DIGITS_PATTERN.pattern}|"
            rf"{cls._ARITHMETIC_CANDIDATE_PATTERN.pattern}|"
            rf"{cls._RUB_SCIENTIFIC_PATTERN.pattern}|"
            rf"{cls._RUB_SCIENTIFIC_PERCENT_CANDIDATE.pattern}|"
            rf"{cls._SCIENTIFIC_PERCENT_PATTERN.pattern})",
            flags=cls._ORDINAL_DIGITS_PATTERN.flags
            | cls._ARITHMETIC_CANDIDATE_PATTERN.flags
            | cls._RUB_SCIENTIFIC_PATTERN.flags
            | cls._RUB_SCIENTIFIC_PERCENT_CANDIDATE.flags
            | cls._SCIENTIFIC_PERCENT_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        ordinal = cls._ORDINAL_DIGITS_PATTERN.fullmatch(token)
        if ordinal is not None:
            value = cls._parse_grouped_integer(ordinal.group("digits"))
            return value is not None and 1 <= value <= cls.max_value
        ruble_scientific = cls._RUB_SCIENTIFIC_PATTERN.fullmatch(token)
        if ruble_scientific is not None:
            if ruble_scientific.group("sign_before") and ruble_scientific.group(
                "sign_after"
            ):
                return False
            parts = cls._scientific_components(
                ruble_scientific.group("prefix_number")
                or ruble_scientific.group("suffix_number")
            )
            if parts is None:
                return False
            _, integer_digits, fraction_digits, _, _ = parts
            return (
                not (len(integer_digits) > 1 and integer_digits.startswith("0"))
                and len(fraction_digits) <= 2
            )
        if cls._RUB_SCIENTIFIC_PERCENT_CANDIDATE.fullmatch(token):
            return False
        scientific_percent = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent is not None:
            parts = cls._scientific_components(scientific_percent.group("number"))
            if parts is None:
                return False
            _, integer_digits, fraction_digits, _, _ = parts
            return (
                not (len(integer_digits) > 1 and integer_digits.startswith("0"))
                and len(fraction_digits) <= 2
            )
        if cls._is_supported_ruble_amount(token):
            return True
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, fraction_digits, _, _ = scientific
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
        """Parse Tatar scientific notation without evaluating the exponent."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str] | str) -> str:
        """Render scientific notation with a deterministic Tatar math reading."""
        token = match if isinstance(match, str) else match.group()
        parts = self._scientific_components(token)
        if parts is None or not self._is_supported_numeric_expression(token):
            return token
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            denominator = "уннан" if len(fraction_digits) == 1 else "йөздән"
            mantissa += f" бөтен {denominator} {self._spell(int(fraction_digits))}"
        if sign in {"-", "−"}:
            mantissa = "тискәре " + mantissa
        elif sign == "+":
            mantissa = "уңай " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "тискәре " + exponent
        elif exponent_sign == "+":
            exponent = "уңай " + exponent
        # The phrase uses the sourced math terms for multiplication and the
        # exponent indicator. It states the mantissa, base, then exponent
        # explicitly; it does not evaluate the power.
        return f"{mantissa} тапкыр ун дәрәҗә күрсәткече {exponent}"

    def _replace_ruble_scientific_amounts(self, text: str) -> str:
        """Render explicitly marked RUB/₽ scientific amounts atomically."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_numeric_expression(match.group()):
                return match.group()
            number = match.group("prefix_number") or match.group("suffix_number")
            number_match = regex.fullmatch(self._RUB_SCIENTIFIC_NUMBER, number)
            if number_match is None:
                return match.group()
            words = self._replace_scientific_expression(number_match)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                words = f"тискәре {words}"
            elif sign == "+":
                words = f"уңай {words}"
            return f"{words} сум"

        return self._RUB_SCIENTIFIC_PATTERN.sub(replace, text)

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render scientific percentages without evaluating their exponent."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_numeric_expression(match.group()):
                return match.group()
            words = self._replace_scientific_expression(match.group("number"))
            return f"{words} процент"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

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
            if value or fraction is None or not int(fraction):
                parts.append(f"{self._spell(value)} сум")
            if fraction is not None and int(fraction):
                parts.append(f"{self._spell(int(fraction.ljust(2, '0')))} тиен")
            result = " ".join(parts)
            if sign in {"-", "−"}:
                return f"тискәре {result}"
            return f"уңай {result}" if sign == "+" else result

        return self._RUB_AMOUNT_PATTERN.sub(replace, text)

    def _replace_decimal_percentages(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            integer_text = match.group("integer")
            integer = self._parse_grouped_integer(integer_text)
            if integer is None or integer > self.max_value:
                return match.group()
            fraction = match.group("fraction")
            sign = match.group("sign") or ""
            words = self._spell(integer)
            if fraction is not None:
                denominator = "уннан" if len(fraction) == 1 else "йөздән"
                fraction_value = int(self._decimal_digits(fraction))
                words = f"{words} бөтен {denominator} {self._spell(fraction_value)}"
            if sign in {"-", "−"}:
                words = f"тискәре {words}"
            elif sign == "+":
                words = f"уңай {words}"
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
        digits = "".join(str(unicodedata.decimal(c)) for c in match.group())
        if len(digits) > 1 and digits.startswith("0"):
            return match.group()
        value = int(digits)
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return "ун" if value == 10 else f"ун{self._units[value - 10]}"
        tens, units = divmod(value, 10)
        result = self._tens[tens]
        return result if not units else f"{result} {self._units[units]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        result = "йөз" if hundreds == 1 else f"{self._units[hundreds]} йөз"
        return result if not remainder else f"{result} {self._under_100(remainder)}"

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_1000(value)
        for scale, name in self._scales:
            if value >= scale:
                quotient, remainder = divmod(value, scale)
                if quotient == 1 and not remainder:
                    result = name
                else:
                    result = f"{self._spell(quotient)} {name}"
                return result if not remainder else f"{result} {self._spell(remainder)}"
        return str(value)


class TatarWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse standard Tatar cardinal expressions into digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        digits_to_words_normalizer: Paired renderer retained for API compatibility.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = TatarDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["ноль"])
    max_value = TatarDigitsToWordsNumberNormalizer.max_value
    _UNITS = {
        "ноль": 0,
        "бер": 1,
        "ике": 2,
        "өч": 3,
        "дүрт": 4,
        "биш": 5,
        "алты": 6,
        "җиде": 7,
        "сигез": 8,
        "тугыз": 9,
    }
    _TENS = {
        "ун": 10,
        "егерме": 20,
        "утыз": 30,
        "кырык": 40,
        "илле": 50,
        "алтмыш": 60,
        "җитмеш": 70,
        "сиксән": 80,
        "туксан": 90,
    }
    _TEENS = {"ун" + word: 10 + value for word, value in _UNITS.items() if value}
    _SCALES = {"мең": 1_000, "миллион": 1_000_000, "миллиард": 1_000_000_000}
    _LINKERS = {"да", "дә"}
    _ORDINAL_SUFFIXES = ("ынчы", "енче", "нчы", "нче")
    _NUMBER_WORDS = (
        set(_UNITS) | set(_TENS) | set(_TEENS) | set(_SCALES) | {"йөз"} | _LINKERS
    )

    def __init__(self) -> None:
        """Retain the paired renderer attribute provided by the old API."""
        self.digits_to_words_normalizer = self.digits_to_words_normalizer_class()

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        # ``бер`` is also a common indefinite article; recognize it only as
        # part of a larger numeral.
        if words[start] == "бер":
            return start + 1 < len(words) and cls._is_number_word(words[start + 1])
        if words[start] in {"биш", "җиде", "кырык", "йөз"}:
            if start + 1 == len(words):
                return False
        # These fixed phrases have nonnumeric meanings in the Tatar grammar.
        if words[start] == "биш" and words[start + 1 : start + 2] == ["былтыр"]:
            return False
        if words[start : start + 3] == ["җиде", "юл", "чаты"]:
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
        """Keep operands and symbolic expressions outside cardinal parsing."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False

        before = cls._previous_word_in_sentence(text, matches, start) or ""
        after = cls._following_word_in_sentence(text, matches, end) or ""
        arithmetic_words = {"плюс", "минус", "тапкыр"}

        # Tatar educational sources use ``плюс``/``минус`` and ``тапкырлау``
        # terminology for arithmetic. Protect an operand only when the nearby
        # construction has another number word, so ordinary cardinal phrases
        # such as ``өч тапкыр килде`` can still normalize.
        if (
            after in arithmetic_words
            and end + 1 < len(words)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
        ):
            if cls._is_number_word(words[end + 1]):
                return False
        if (
            before in arithmetic_words
            and start >= 2
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            if cls._is_number_word(words[start - 2]):
                return False
        if before == "минус":
            return False

        # Preserve a spoken equality only when ``тигез`` links two numeric
        # expressions, rather than treating it as an ordinary adjective.
        if (
            after == "тигез"
            and end + 1 < len(words)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
        ):
            if cls._is_number_word(words[end + 1]):
                return False
        if (
            before == "тигез"
            and start >= 2
            and cls._tokens_share_sentence(text, matches, start - 2, start)
            and cls._is_number_word(words[start - 2])
        ):
            return False

        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        return True

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Prevent converting a cardinal prefix of a following ordinal.

        Tatar ordinal suffixes attach to the final component of compound
        numerals, which can leave an earlier cardinal token independently
        parseable. Preserve that prefix when the next whitespace- or
        hyphen-separated token has a sourced ordinal suffix.
        """
        if not super()._is_valid_number_span(text, matches, start, end):
            return False
        if end >= len(matches):
            return True
        gap = text[matches[end - 1].end() : matches[end].start()]
        if not re.fullmatch(r"[\s\-‐‑]+", gap):
            return True
        following = cls._normalize_word(matches[end].group())
        return not any(
            len(following) > len(suffix) and following.endswith(suffix)
            for suffix in cls._ORDINAL_SUFFIXES
        )

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word in cls._TEENS:
            return cls._TEENS[word], start + 1
        if word in cls._TENS:
            value = cls._TENS[word]
            if (
                word != "ун"
                and start + 1 < len(words)
                and words[start + 1] in cls._UNITS
            ):
                unit = cls._UNITS[words[start + 1]]
                if 1 <= unit <= 9:
                    return value + unit, start + 2
            return value, start + 1
        if word in cls._UNITS:
            return cls._UNITS[word], start + 1
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] == "йөз":
            hundreds, index = 1, start + 1
        elif (
            start + 1 < len(words)
            and words[start] in cls._UNITS
            and 2 <= cls._UNITS[words[start]] <= 9
            and words[start + 1] == "йөз"
        ):
            hundreds, index = cls._UNITS[words[start]], start + 2
        else:
            return cls._parse_under_hundred(words, start)

        # The grammar permits da/dä between a round hundred and its remainder
        # in 100–119, but not as a general linker within every cardinal.
        if hundreds == 1 and index + 1 < len(words) and words[index] in cls._LINKERS:
            remainder = cls._parse_under_hundred(words, index + 1)
            if remainder is not None and 1 <= remainder[0] <= 19:
                return 100 + remainder[0], remainder[1]

        remainder = cls._parse_under_hundred(words, index)
        if remainder is None:
            return hundreds * 100, index
        value, end = remainder
        if value == 0:
            return None
        return hundreds * 100 + value, end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words) or not cls._is_number_word(words[start]):
            return None

        index = start
        total = 0
        previous_scale = cls.max_value + 1
        consumed_scale = False
        linker_pending = False
        thousand_linker_used = False
        while index < len(words):
            if words[index] in cls._LINKERS:
                # After a scale, the source describes this linker only for
                # 1,000–1,099 and for million-and-higher expressions.
                if not linker_pending or index + 1 >= len(words):
                    return None
                if (
                    not cls._is_number_word(words[index + 1])
                    or words[index + 1] in cls._LINKERS
                ):
                    return None
                thousand_linker_used = previous_scale == 1_000
                index += 1
                linker_pending = False
                continue

            if words[index] in cls._SCALES:
                # A bare scale is allowed as an initial expression (``мең``
                # = 1,000), but later scale groups require a coefficient,
                # as in ``бер миллион ике йөз мең``. Do not infer an omitted
                # ``бер`` in ``миллион мең``.
                if consumed_scale:
                    return None
                scale = cls._SCALES[words[index]]
                if scale >= previous_scale:
                    return None
                total += scale
                previous_scale = scale
                linker_pending = scale == 1_000 or scale >= 1_000_000
                index += 1
                consumed_scale = True
                continue

            group = cls._parse_under_thousand(words, index)
            if group is None:
                break
            group_value, group_end = group
            if thousand_linker_used and group_value >= 100:
                return None
            thousand_linker_used = False
            if group_end < len(words) and words[group_end] in cls._SCALES:
                scale = cls._SCALES[words[group_end]]
                if scale >= previous_scale or group_value == 0:
                    return None
                total += group_value * scale
                previous_scale = scale
                linker_pending = scale >= 1_000_000 or (
                    scale == 1_000 and group_value == 1
                )
                index = group_end + 1
                consumed_scale = True
                continue

            if consumed_scale:
                total += group_value
                index = group_end
            elif index == start:
                return group_value, group_end
            else:
                return None
            linker_pending = False
            break

        if not consumed_scale or total > cls.max_value:
            return None
        if linker_pending and index < len(words) and words[index] in cls._LINKERS:
            return None
        if index < len(words):
            remainder = cls._parse_under_thousand(words, index)
            if remainder is not None:
                group_value, index = remainder
                if thousand_linker_used and group_value >= 100:
                    return None
                total += group_value
        if total > cls.max_value:
            return None
        return total, index
