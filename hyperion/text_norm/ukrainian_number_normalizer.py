"""Ukrainian nominative cardinals and selected numeric expressions.

References:
https://ukrainianlanguage.uk/read/gramtables/numerals.htm
https://universaldependencies.org/uk/pos/NUM.html
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_uk.py
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_UK.py

Supports nominative cardinals through 999,999,999,999, comma decimals,
negative values, percentages, grouped integers, explicit UAH amounts, and
normalized scientific notation.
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

_UKRAINIAN_UNSUPPORTED_CONTEXT_WORDS = {
    "мінус",
    "плюс",
    "негативний",
    "позитивний",
    "кома",
    "ціла",
    "цілих",
    "десята",
    "десятих",
    "відсоток",
    "відсотки",
    "відсотків",
    "процент",
    "проценти",
    "процентів",
    "гривня",
    "гривні",
    "гривень",
    "копійка",
    "копійки",
    "копійок",
    "долар",
    "долари",
    "доларів",
    "євро",
    "фунт",
    "фунти",
    "фунтів",
    "година",
    "години",
    "годин",
    "хвилина",
    "хвилини",
    "хвилин",
    "секунда",
    "секунди",
    "секунд",
    "січня",
    "лютого",
    "березня",
    "квітня",
    "травня",
    "червня",
    "липня",
    "серпня",
    "вересня",
    "жовтня",
    "листопада",
    "грудня",
    "половина",
    "половини",
    "третина",
    "третини",
    "чверть",
    "чверті",
    "восьма",
    "восьмих",
    "півтора",
    "півтори",
    "перший",
    "перша",
    "перше",
    "перші",
    "першого",
    "першої",
    "першому",
    "першій",
    "першим",
    "першу",
    "другий",
    "друга",
    "друге",
    "другі",
    "другого",
    "другої",
    "другому",
    "другій",
    "другим",
    "другу",
    "третій",
    "третя",
    "третє",
    "треті",
    "третього",
    "третьої",
    "третьому",
    "третій",
    "третім",
    "третю",
    "четвертий",
    "четверта",
    "четверте",
    "четвертого",
    "четвертої",
    "четвертому",
    "четвертій",
    "четвертим",
    "четверту",
    "п'ятий",
    "п'ята",
    "п'яте",
    "п'ятого",
    "п'ятої",
    "п'ятому",
    "п'ятій",
    "п'ятим",
    "п'яту",
}

_UKRAINIAN_DECIMAL_DENOMINATORS = (
    ("десята", "десятих"),
    ("сота", "сотих"),
    ("тисячна", "тисячних"),
    ("десятитисячна", "десятитисячних"),
)
_UKRAINIAN_NON_NOMINATIVE_NUMERAL_WORDS = {
    "одного",
    "однієї",
    "одній",
    "одному",
    "одним",
    "однією",
    "двох",
    "двом",
    "двома",
    "трьох",
    "трьом",
    "трьома",
    "чотирьох",
    "чотирьом",
    "чотирма",
    "п'яти",
    "п'ятьох",
    "п'ятьом",
    "п'ятьма",
    "шести",
    "шістьох",
    "шістьом",
    "шістьма",
    "семи",
    "сімох",
    "сімом",
    "сімома",
    "восьми",
    "вісьмох",
    "вісьмом",
    "вісьмома",
    "дев'яти",
    "дев'ятьох",
    "дев'ятьом",
    "дев'ятьма",
    "десяти",
    "десятьох",
    "десятьом",
    "десятьма",
    "одинадцяти",
    "дванадцяти",
    "тринадцяти",
    "чотирнадцяти",
    "п'ятнадцяти",
    "шістнадцяти",
    "сімнадцяти",
    "вісімнадцяти",
    "дев'ятнадцяти",
    "двадцяти",
    "двадцятьма",
    "тридцяти",
    "тридцятьма",
    "сорока",
    "сорокома",
    "ста",
    "сот",
    "двохсот",
    "трьохсот",
    "чотирьохсот",
    "п'ятисот",
    "шестисот",
    "семисот",
    "восьмисот",
    "дев'ятисот",
}

_UKRAINIAN_ONE_FORMS = {"один", "одна", "одне", "одно", "одні"}


_UKRAINIAN_ONES_M = (
    "нуль",
    "один",
    "два",
    "три",
    "чотири",
    "п'ять",
    "шість",
    "сім",
    "вісім",
    "дев'ять",
)

_UKRAINIAN_ONES_F = (
    "нуль",
    "одна",
    "дві",
    "три",
    "чотири",
    "п'ять",
    "шість",
    "сім",
    "вісім",
    "дев'ять",
)

_UKRAINIAN_TEENS = (
    "десять",
    "одинадцять",
    "дванадцять",
    "тринадцять",
    "чотирнадцять",
    "п'ятнадцять",
    "шістнадцять",
    "сімнадцять",
    "вісімнадцять",
    "дев'ятнадцять",
)

_UKRAINIAN_TENS = (
    "",
    "",
    "двадцять",
    "тридцять",
    "сорок",
    "п'ятдесят",
    "шістдесят",
    "сімдесят",
    "вісімдесят",
    "дев'яносто",
)

_UKRAINIAN_HUNDREDS = (
    "",
    "сто",
    "двісті",
    "триста",
    "чотириста",
    "п'ятсот",
    "шістсот",
    "сімсот",
    "вісімсот",
    "дев'ятсот",
)


class UkrainianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Ukrainian cardinals, decimals, percentages, and hryvnia amounts.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    ones_m = _UKRAINIAN_ONES_M
    ones_f = _UKRAINIAN_ONES_F
    teens = _UKRAINIAN_TEENS
    tens = _UKRAINIAN_TENS
    hundreds = _UKRAINIAN_HUNDREDS
    _ones_m = ones_m
    _ones_f = ones_f
    _teens = teens
    _tens = tens
    _hundreds = hundreds
    _GROUPED_INTEGER = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
    _NUMERIC_EXPRESSION_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)(?P<integer>{_GROUPED_INTEGER})"
        rf"(?:,(?P<fraction>\d+))?(?P<percent>%|％)?"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
    )
    _CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])(?P<sign>[+\-−]?)"
        rf"(?:(?P<prefix>₴|UAH)\s*(?P<prefix_sign>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_GROUPED_INTEGER}(?:,\d{{1,2}})?)|"
        rf"(?P<suffix_amount>{_GROUPED_INTEGER}(?:,\d{{1,2}})?)\s*"
        r"(?P<suffix>UAH|₴|грн|гривня|гривні|гривень))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
        rf"₴\s*[+\-−]?\s*\d[\d., \u00a0\u202f]*|"
        rf"(?:UAH\s*)?[+\-−]?\d[\d., \u00a0\u202f]*\s*"
        r"(?:UAH|₴|грн|гривня|гривні|гривень))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _PLN_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])(?P<sign>[+\-−]?)"
        rf"(?:(?P<prefix>PLN|zł)\s*(?P<prefix_sign>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_GROUPED_INTEGER}(?:,\d+)?)|"
        rf"(?P<suffix_amount>{_GROUPED_INTEGER}(?:,\d+)?)\s*"
        r"(?P<suffix>PLN|zł))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _PLN_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
        rf"(?:PLN|zł)\s*[+\-−]?\s*\d[\d., \u00a0\u202f]*|"
        rf"\d[\d., \u00a0\u202f]*\s*(?:PLN|zł))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"\s*(?:\+|−|-|×|x|X|÷|/)\s*"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<mantissa>(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+))"
        r"(?:[eE]|\s*[xX×*·⋅]\s*\p{Nd}{2}(?:\^|\*\*))"
        r"(?P<exponent_sign>[+\-−]?)(?P<exponent>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰\p{Sc}]|[.,:/+\-−]\p{Nd})"
    )
    _SCIENTIFIC_NUMBER = (
        r"(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*\p{Nd}{2}"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:UAH|₴|грн\.?|PLN|zł|EUR|€)"
        rf"\s*[+\-−]?\s*{_SCIENTIFIC_NUMBER}%|"
        rf"[+\-−]?{_SCIENTIFIC_NUMBER}\s*(?:UAH|₴|грн\.?|PLN|zł|EUR|€)%|"
        rf"[+\-−]?{_SCIENTIFIC_NUMBER}%\s*(?:UAH|₴|грн\.?|PLN|zł|EUR|€))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Convert supported integer tokens in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported integers spelled in Ukrainian.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"UAH|₴|грн\.?|PLN|zł|EUR|€"
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._PLN_AMOUNT_PATTERN.sub(self._replace_pln_currency, text)
        text = self._CURRENCY_PATTERN.sub(self._replace_currency, text)
        text = self._replace_scientific_percentages(text)
        text = self._SCIENTIFIC_PATTERN.sub(self._replace_scientific, text)
        text = self._NUMERIC_EXPRESSION_PATTERN.sub(self._replace_numeric, text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect unsupported syntax while allowing researched Ukrainian forms."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{cls._CURRENCY_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._PLN_CURRENCY_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._ARITHMETIC_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern})",
                flags=cls._CURRENCY_CANDIDATE_PATTERN.flags
                | cls._ARITHMETIC_CANDIDATE_PATTERN.flags
                | cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags,
            ),
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        scientific_percent = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent is not None:
            return (
                cls._scientific_components(scientific_percent.group("number"))
                is not None
            )
        if cls._scientific_components(token) is not None:
            return True
        currency = cls._CURRENCY_PATTERN.fullmatch(token)
        if currency is not None:
            if currency.group("sign") and currency.group("prefix_sign"):
                return False
            amount = currency.group("prefix_amount") or currency.group("suffix_amount")
            integer, _, fraction = amount.partition(",")
            value = cls._parse_grouped_integer(integer)
            return value is not None and value <= cls.max_value and len(fraction) <= 2
        pln = cls._PLN_AMOUNT_PATTERN.fullmatch(token)
        if pln is not None:
            if pln.group("sign") and pln.group("prefix_sign"):
                return False
            amount = pln.group("prefix_amount") or pln.group("suffix_amount")
            integer, _, fraction = amount.partition(",")
            value = cls._parse_grouped_integer(integer)
            return value is not None and value <= cls.max_value and len(fraction) <= 2
        match = cls._NUMERIC_EXPRESSION_PATTERN.fullmatch(token)
        if match is None:
            return False
        value = cls._parse_grouped_integer(match.group("integer"))
        fraction = match.group("fraction")
        return (
            value is not None
            and value <= cls.max_value
            and (
                fraction is None
                or len(fraction) <= len(_UKRAINIAN_DECIMAL_DENOMINATORS)
            )
        )

    @classmethod
    def _scientific_components(
        cls, token: str
    ) -> tuple[str, str, str, str, str] | None:
        """Validate a normalized Ukrainian scientific-notation expression."""
        for separator in (",", "."):
            components = BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=separator, max_value=cls.max_value
            )
            if components is None:
                continue
            _, integer, fraction, _, _ = components
            if (
                len(integer) == 1
                and integer != "0"
                and len(fraction) <= len(_UKRAINIAN_DECIMAL_DENOMINATORS)
            ):
                return components
        return None

    @staticmethod
    def _percent_unit(value: int) -> str:
        """Select the Ukrainian agreement form for an integer percentage."""
        remainder_100 = value % 100
        remainder_10 = value % 10
        if value == 1 or (remainder_10 == 1 and remainder_100 != 11):
            return "відсоток"
        if 2 <= remainder_10 <= 4 and not 12 <= remainder_100 <= 14:
            return "відсотки"
        return "відсотків"

    @staticmethod
    def _scientific_percentage_unit(components) -> str:
        """Select percent agreement without changing the spoken exponent.

        The exact decimal value is used only to select the noun form. Its
        digits are shifted symbolically, so the output still speaks the
        original mantissa and exponent instead of evaluating the expression.
        """
        _, integer_digits, fraction_digits, exponent_sign, exponent_digits = components
        integer_digits = "".join(
            str(unicodedata.decimal(char)) for char in integer_digits
        )
        fraction_digits = "".join(
            str(unicodedata.decimal(char)) for char in fraction_digits
        )
        exponent_digits = "".join(
            str(unicodedata.decimal(char)) for char in exponent_digits
        )
        coefficient_digits = integer_digits + fraction_digits
        fractional_places = len(fraction_digits)
        while fractional_places and coefficient_digits.endswith("0"):
            coefficient_digits = coefficient_digits[:-1]
            fractional_places -= 1
        exponent = int(exponent_digits)
        if exponent_sign in {"-", "−"}:
            exponent = -exponent
        decimal_shift = exponent - fractional_places
        if decimal_shift < 0:
            return "відсотка"
        coefficient = int(coefficient_digits)
        if decimal_shift == 0:
            value_mod_100 = coefficient % 100
        elif decimal_shift == 1:
            value_mod_100 = (coefficient * 10) % 100
        else:
            value_mod_100 = 0
        return UkrainianDigitsToWordsNumberNormalizer._percent_unit(value_mod_100)

    def _replace_scientific_percentages(self, text: str) -> str:
        """Speak a Ukrainian scientific percentage without evaluating its power."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_numeric_expression(token):
                return token
            number = match.group("number")
            components = self._scientific_components(number)
            if components is None:
                return token
            scientific_match = self._SCIENTIFIC_PATTERN.fullmatch(number)
            if scientific_match is None:
                return token
            words = self._replace_scientific(scientific_match)
            if words == number:
                return token
            unit = self._scientific_percentage_unit(components)
            return f"{words} {unit}"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Speak scientific notation using a sourced Ukrainian math phrase."""
        components = self._scientific_components(match.group())
        if components is None:
            return match.group()
        sign, integer_digits, fraction, exponent_sign, exponent_digits = components
        integer = int(integer_digits)
        if fraction:
            mantissa = self._render_decimal(integer, fraction)
        else:
            mantissa = self._spell(integer)
        exponent = self._spell(int(exponent_digits))
        if sign in {"-", "−"}:
            mantissa = f"мінус {mantissa}"
        elif sign == "+":
            mantissa = f"плюс {mantissa}"
        if exponent_sign in {"-", "−"}:
            exponent = f"мінус {exponent}"
        elif exponent_sign == "+":
            exponent = f"плюс {exponent}"
        return f"{mantissa} помножити на десять у степені {exponent}"

    @staticmethod
    def _parse_grouped_integer(text: str) -> int | None:
        separators = set(text) & {" ", "\u00a0", "\u202f"}
        if len(separators) > 1:
            return None
        if separators:
            separator = next(iter(separators))
            groups = text.split(separator)
            if not 1 <= len(groups[0]) <= 3 or any(
                len(group) != 3 or not group.isdecimal() for group in groups[1:]
            ):
                return None
            text = "".join(groups)
        if not text.isdecimal() or (len(text) > 1 and text.startswith("0")):
            return None
        try:
            return int(text)
        except ValueError:
            return None

    def _render_decimal(self, integer: int, fraction: str) -> str:
        """Render a comma decimal with Ukrainian whole and fractional units."""
        if len(fraction) > len(_UKRAINIAN_DECIMAL_DENOMINATORS):
            return ""
        whole_words = self._spell(integer, final_feminine=True)
        whole_form = "ціла" if integer % 10 == 1 and integer % 100 != 11 else "цілих"
        numerator = int(fraction)
        numerator_words = self._spell(numerator, final_feminine=True)
        denominator = _UKRAINIAN_DECIMAL_DENOMINATORS[len(fraction) - 1]
        denominator_form = denominator[0] if numerator == 1 else denominator[1]
        return f"{whole_words} {whole_form} {numerator_words} {denominator_form}"

    def _replace_numeric(self, match: regex.Match[str]) -> str:
        integer = self._parse_grouped_integer(match.group("integer"))
        if integer is None or integer > self.max_value:
            return match.group()
        fraction = match.group("fraction")
        percent = match.group("percent")
        sign = match.group("sign")
        if fraction is None and percent is None:
            if sign in {"-", "−"}:
                return "мінус " + self._spell(integer)
            if sign == "+":
                return "плюс " + self._spell(integer)
            if any(
                separator in match.group("integer")
                for separator in (" ", "\u00a0", "\u202f")
            ):
                return self._spell(integer)
            return match.group()
        if fraction is not None:
            words = self._render_decimal(integer, fraction)
            if not words:
                return match.group()
            if percent:
                words += " відсотка"
        elif percent:
            words = self._spell(integer)
            words += " " + self._percent_unit(integer)
        else:
            return match.group()
        if sign in {"-", "−"}:
            return "мінус " + words
        return "плюс " + words if sign == "+" else words

    def _spell_currency_integer(self, value: int) -> str:
        """Render a cardinal ending in feminine agreement for гривня/копійка."""
        return self._spell(value, final_feminine=True)

    def _replace_currency(self, match: regex.Match[str]) -> str:
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        integer_text, _, fraction = amount.partition(",")
        value = self._parse_grouped_integer(integer_text)
        if value is None or value > self.max_value or len(fraction) > 2:
            return match.group()
        remainder_100 = value % 100
        remainder_10 = value % 10
        if value == 1 or (remainder_10 == 1 and remainder_100 != 11):
            major_unit = "гривня"
        elif 2 <= remainder_10 <= 4 and not 12 <= remainder_100 <= 14:
            major_unit = "гривні"
        else:
            major_unit = "гривень"
        words = f"{self._spell_currency_integer(value)} {major_unit}"
        if fraction:
            minor = int(fraction.ljust(2, "0"))
            minor_100 = minor % 100
            minor_10 = minor % 10
            if minor == 1 or (minor_10 == 1 and minor_100 != 11):
                minor_unit = "копійка"
            elif 2 <= minor_10 <= 4 and not 12 <= minor_100 <= 14:
                minor_unit = "копійки"
            else:
                minor_unit = "копійок"
            words += f" {self._spell_currency_integer(minor)} {minor_unit}"
        sign = match.group("sign") or match.group("prefix_sign")
        if sign in {"-", "−"}:
            return "мінус " + words
        return "плюс " + words if sign == "+" else words

    def _replace_pln_currency(self, match: regex.Match[str]) -> str:
        """Render an explicitly marked Polish złoty amount in Ukrainian."""
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        integer_text, _, fraction = amount.partition(",")
        value = self._parse_grouped_integer(integer_text)
        if value is None or value > self.max_value or len(fraction) > 2:
            return match.group()

        last_two = value % 100
        last = value % 10
        if last == 1 and last_two != 11:
            major_unit = "польський злотий"
        elif 2 <= last <= 4 and not 12 <= last_two <= 14:
            major_unit = "польські злоті"
        else:
            major_unit = "польських злотих"
        words = f"{self._spell(value)} {major_unit}"

        if fraction:
            minor = int(fraction.ljust(2, "0"))
            minor_last_two = minor % 100
            minor_last = minor % 10
            if minor_last == 1 and minor_last_two != 11:
                minor_unit = "грош"
            elif 2 <= minor_last <= 4 and not 12 <= minor_last_two <= 14:
                minor_unit = "гроші"
            else:
                minor_unit = "грошів"
            words += f" {self._spell(minor)} {minor_unit}"

        sign = match.group("sign") or match.group("prefix_sign")
        if sign in {"-", "−"}:
            return "мінус " + words
        return "плюс " + words if sign == "+" else words

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int, feminine: bool = False) -> str:
        if value == 0:
            return ""
        words = []
        hundreds, value = divmod(value, 100)
        if hundreds:
            words.append(self._hundreds[hundreds])
        if value >= 20:
            tens, ones = divmod(value, 10)
            words.append(self._tens[tens])
            if ones:
                words.append((self._ones_f if feminine else self._ones_m)[ones])
        elif value >= 10:
            words.append(self._teens[value - 10])
        elif value:
            words.append((self._ones_f if feminine else self._ones_m)[value])
        return " ".join(words)

    @staticmethod
    def _scale_form(value: int, forms: tuple[str, str, str]) -> str:
        last_two = value % 100
        if 11 <= last_two <= 14:
            return forms[2]
        last = value % 10
        if last == 1:
            return forms[0]
        if 2 <= last <= 4:
            return forms[1]
        return forms[2]

    def _spell(self, value: int, final_feminine: bool = False) -> str:
        if value == 0:
            return self._ones_m[0]
        groups = []
        scales = (
            (1_000_000_000, ("мільярд", "мільярди", "мільярдів")),
            (1_000_000, ("мільйон", "мільйони", "мільйонів")),
            (1_000, ("тисяча", "тисячі", "тисяч")),
        )
        for divisor, forms in scales:
            group, value = divmod(value, divisor)
            if not group:
                continue
            group_words = self._under_thousand(group, feminine=divisor == 1_000)
            groups.append(f"{group_words} {self._scale_form(group, forms)}")
        if value:
            groups.append(self._under_thousand(value, feminine=final_feminine))
        return " ".join(groups)


class UkrainianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert supported Ukrainian nominative cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = UkrainianDigitsToWordsNumberNormalizer
    max_value = UkrainianDigitsToWordsNumberNormalizer.max_value
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:['’ʼ][\p{L}\p{M}]+)*")
    _unit_words = {
        word: value
        for value, forms in enumerate(
            zip(
                _UKRAINIAN_ONES_M,
                _UKRAINIAN_ONES_F,
            )
        )
        for word in forms
    }
    _unit_words.update({"одне": 1, "одно": 1, "одні": 1})
    _unit_words.update(
        {
            _UKRAINIAN_ONES_M[1]: 1,
            _UKRAINIAN_ONES_F[1]: 1,
            _UKRAINIAN_ONES_M[2]: 2,
            _UKRAINIAN_ONES_F[2]: 2,
        }
    )
    _teen_words = {word: value + 10 for value, word in enumerate(_UKRAINIAN_TEENS)}
    _tens_words = {
        word: value * 10 for value, word in enumerate(_UKRAINIAN_TENS) if word
    }
    _hundred_words = {
        word: value * 100 for value, word in enumerate(_UKRAINIAN_HUNDREDS) if word
    }
    _scale_forms = {
        1_000_000_000: ("мільярд", "мільярди", "мільярдів"),
        1_000_000: ("мільйон", "мільйони", "мільйонів"),
        1_000: ("тисяча", "тисячі", "тисяч"),
    }
    _scale_words = {
        word: (scale, form_index)
        for scale, forms in _scale_forms.items()
        for form_index, word in enumerate(forms)
    }
    _number_words = (
        set(_unit_words)
        | set(_teen_words)
        | set(_tens_words)
        | set(_hundred_words)
        | set(_scale_words)
    )

    @classmethod
    def _is_unsupported_context_word(cls, word: str) -> bool:
        return (
            word in _UKRAINIAN_UNSUPPORTED_CONTEXT_WORDS
            or word in _UKRAINIAN_NON_NOMINATIVE_NUMERAL_WORDS
        )

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Normalize apostrophe variants used in Ukrainian spellings."""
        return super()._normalize_word(word).replace("’", "'").replace("ʼ", "'")

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int
    ) -> tuple[int, int] | None:
        """Parse a nominative group below one thousand."""
        if start >= end:
            return None
        index = start
        value = 0
        if words[index] in cls._hundred_words:
            value += cls._hundred_words[words[index]]
            index += 1
        if index < end and words[index] in cls._teen_words:
            value += cls._teen_words[words[index]]
            index += 1
        elif index < end and words[index] in cls._tens_words:
            value += cls._tens_words[words[index]]
            index += 1
            if index < end and words[index] in cls._unit_words:
                unit = cls._unit_words[words[index]]
                if unit == 0:
                    return None
                value += unit
                index += 1
        elif index < end and words[index] in cls._unit_words:
            unit = cls._unit_words[words[index]]
            if value and unit == 0:
                return None
            value += unit
            index += 1
        if index == start:
            return None
        return value, index

    @staticmethod
    def _scale_form_index(value: int) -> int:
        last_two = value % 100
        if 11 <= last_two <= 14:
            return 2
        last = value % 10
        if last == 1:
            return 0
        if 2 <= last <= 4:
            return 1
        return 2

    @staticmethod
    def _scale_agreement_is_valid(
        words: list[str], marker: int, value: int, scale: int
    ) -> bool:
        """Check gendered final units against thousand/million scale nouns."""
        last_two = value % 100
        if 11 <= last_two <= 14:
            return True
        last = value % 10
        if last == 1:
            expected = "одна" if scale == 1_000 else "один"
        elif last == 2:
            expected = "дві" if scale == 1_000 else "два"
        else:
            return True
        return words[marker - 1] == expected

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse descending nominative groups and a final sub-thousand group."""
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None

        total = 0
        cursor = start
        previous_scale = cls.max_value + 1
        for marker in range(start, end):
            scale_info = cls._scale_words.get(words[marker])
            if scale_info is None:
                continue
            scale, form_index = scale_info
            if scale >= previous_scale:
                return None
            coefficient = cls._parse_under_thousand(words, cursor, marker)
            if coefficient is None or coefficient[1] != marker or coefficient[0] == 0:
                return None
            group = coefficient[0]
            if form_index != cls._scale_form_index(group):
                return None
            if not cls._scale_agreement_is_valid(words, marker, group, scale):
                return None
            total += group * scale
            cursor = marker + 1
            previous_scale = scale

        if cursor < end:
            remainder = cls._parse_under_thousand(words, cursor, end)
            if (
                remainder is None
                or remainder[1] != end
                or (cursor > start and remainder[0] == 0)
            ):
                return None
            total += remainder[0]
        elif cursor == start:
            parsed = cls._parse_under_thousand(words, start, end)
            if parsed is None or parsed[1] != end:
                return None
            total = parsed[0]

        # Bare один/одна is too ambiguous to convert without numeric context.
        if end - start == 1 and words[start] in _UKRAINIAN_ONE_FORMS:
            return None
        if total > cls.max_value:
            return None
        return total, end

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Preserve unsupported number constructions without partial conversion."""
        previous = cls._previous_word_in_sentence(text, matches, start) or ""
        following = cls._following_word_in_sentence(text, matches, end) or ""
        if cls._is_unsupported_context_word(
            previous
        ) or cls._is_unsupported_context_word(following):
            return False
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        return True
