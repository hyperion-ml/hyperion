"""Mandarin cardinal integers written with Simplified Chinese numerals.

References:
https://ocw.mit.edu/courses/res-21g-003-learning-chinese-a-foundation-course-in-mandarin-spring-2011/
https://chingram.upol.cz/grammar/numerals
https://www.omniglot.com/language/numbers/chinese.htm
https://www.chineseboost.com/vocabulary/numbers/
https://en.wikipedia.org/wiki/Chinese_numerals
https://www.cambridge.org/core/books/abs/student-grammar-of-chinese/numbers/DD251F903C4151F0858BF00B76E48DFC
https://ncdc.go.ug/wp-content/uploads/2024/02/A_Level_Chinese_Syllabus_2022.pdf
https://www.boc.cn/custserv/cs7/cs75/200808/t20080814_1280.html

Uses the common mainland four-digit grouping with ``万`` and ``亿``. The
ambiguous ``兆`` scale is intentionally unsupported. Cardinal integers are
supported through 999,999,999,999. Decimal-point forms read fractional digits
individually with ``点``; negative expressions use ``负``; percentages use the
prefix ``百分之``. Explicit CNY/RMB/人民币 amounts use ``元``, ``角``, and
``分``. Whole-unit IDR, JPY, KRW, MOP, MYR, NZD, PHP, and TWD amounts require
their ISO code and use Simplified Chinese CLDR currency names. Explicit USD,
AUD, CAD, HKD, and SGD
amounts also support decimals, with fractional values rendered in ``分``. The
ambiguous ``¥``/``￥`` symbols are accepted with an explicit CNY/RMB/``人民币``
marker or resolved to CNY for a configured mainland-China locale; without a
marker or locale they remain unchanged. Scientific notation is
rendered compositionally as ``mantissa 乘以十的 exponent 次方`` without
evaluating the exponent. Explicit ``第`` ordinals are converted through the
cardinal limit; other currencies, unmarked ordinal contexts, dates, times, and
malformed or out-of-range expressions are preserved.
"""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    CharacterToDigitsNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
)

_CHINESE_REGIONAL_CURRENCIES = {
    "AUD": "澳大利亚元",
    "CAD": "加拿大元",
    "HKD": "港元",
    "IDR": "印度尼西亚卢比",
    "JPY": "日元",
    "KRW": "韩元",
    "MOP": "澳门元",
    "MYR": "马来西亚林吉特",
    "NZD": "新西兰元",
    "PHP": "菲律宾比索",
    "SGD": "新加坡元",
    "TWD": "新台币",
    "USD": "美元",
}


class ChineseDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Mandarin numeric expressions in Simplified Chinese.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _digits = "零一二三四五六七八九"
    _places = ((1000, "千"), (100, "百"), (10, "十"), (1, ""))
    _group_units = ("", "万", "亿")
    _DECIMAL_PERCENT_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        decimal_separators=(".",), allow_positive_sign=True
    )
    _ORDINAL_PATTERN = regex.compile(
        r"第(?P<digits>\p{Nd}+)(?![.,:/+\-−%％]\p{Nd})"
        r"(?=$|[^\p{L}\p{M}\p{N}\p{Pc}]|\p{Han})"
    )
    _CNY_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}+\-−])"
        r"(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix_code>(?i:CNY|RMB)|人民币)\s*(?:[¥￥]\s*)?"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>"
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.(?P<prefix_fraction>\p{Nd}+))?)|"
        r"(?:[¥￥]\s*)?(?P<suffix_amount>(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.(?P<suffix_fraction>\p{Nd}+))?)\s*(?:[¥￥]\s*)?"
        r"(?P<suffix_code>(?i:CNY|RMB)|人民币))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%％‰]|[.,]\p{Nd})"
    )
    _CNY_SYMBOL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}+\-−])"
        r"(?P<sign_before>[+\-−]?)[¥￥]\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<amount>(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}+)?)(?![\p{L}\p{M}\p{N}\p{Pc}%％‰]|[.,]\p{Nd})"
    )
    # These codes identify currencies used in Chinese-speaking locales where
    # the symbol-only forms are ambiguous. CLDR supplies the localized names;
    # seven explicitly identified currencies also support decimal minor units.
    _REGIONAL_CURRENCIES = _CHINESE_REGIONAL_CURRENCIES
    _REGIONAL_CURRENCY_CODES = "|".join(
        sorted(_REGIONAL_CURRENCIES, key=len, reverse=True)
    )
    _CURRENCY_SCIENTIFIC_NUMBER = (
        r"[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*]\s*10(?:\^|\*\*)[+\-−]?\p{Nd}+)"
    )
    _CURRENCY_SCIENTIFIC_CODE = (
        rf"(?:(?i:CNY|RMB)|人民币|(?i:{_REGIONAL_CURRENCY_CODES}))"
    )
    _CURRENCY_SCIENTIFIC_PATTERN = regex.compile(
        rf"(?<![\p{{Latin}}\p{{M}}\p{{N}}\p{{Pc}}])(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>{_CURRENCY_SCIENTIFIC_CODE})\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_CURRENCY_SCIENTIFIC_NUMBER})|"
        rf"(?P<suffix_amount>{_CURRENCY_SCIENTIFIC_NUMBER})\s*"
        rf"(?P<suffix>{_CURRENCY_SCIENTIFIC_CODE}))"
        r"(?![\p{Latin}\p{M}\p{N}\p{Pc}%％‰]|[.,]\p{Nd})"
    )
    _REGIONAL_CURRENCY_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>(?i:{_REGIONAL_CURRENCY_CODES}))\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)(?:\.\p{Nd}+)?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)(?:\.\p{Nd}+)?)\s*"
        rf"(?P<suffix>(?i:{_REGIONAL_CURRENCY_CODES})))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%％‰]|[.,]\p{Nd})"
    )
    _UNSUPPORTED_REGIONAL_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:[+\-−]?\s*(?:{_REGIONAL_CURRENCY_CODES})"
        r"\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        rf"[+\-−]?\s*\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*(?:{_REGIONAL_CURRENCY_CODES}))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"\s*(?:\+|×|x|X|÷|/|\s+[-−]\s+)\s*"
        r"[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _UNSUPPORTED_CNY_CONTEXT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:[+\-−]?\s*)?(?:"
        r"(?:(?i:CNY|RMB)|人民币)\s*(?:[¥￥]\s*)?[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"[+\-−]?\s*(?:[¥￥]\s*)?\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*"
        r"(?:[¥￥]\s*)?(?i:CNY|RMB)|"
        r"[+\-−]?\s*(?:[¥￥]\s*)?\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*"
        r"(?:[¥￥]\s*)?人民币)"
        r"[%％‰]?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _UNSUPPORTED_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:(?:(?i:CNY|RMB)|人民币)\s*[+\-−]?\s*)?"
        r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}*|\s*[xX×*·⋅]\s*\p{Nd}{1,2}"
        r"(?:\^|\*\*)[+\-−]?\p{Nd}*)"
        r"(?:\s*(?:[+\-−]?\s*(?i:CNY|RMB)|人民币|[¥￥]|[%％‰]))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )

    def __init__(self, dialect: str | None = None) -> None:
        """Configure country-specific interpretation of yuan symbols.

        Args:
            dialect: Optional ``languagecode-countrycode`` locale. ``zh-CN``
                or ``zho-CHN`` allows ``¥``/``￥`` to identify CNY. Without a
                mainland-China locale, these symbols remain ambiguous.
        """
        country = dialect.replace("_", "-").split("-")[-1].upper() if dialect else ""
        self._accept_yuan_symbol = country in {"CN", "CHN"}

    def __call__(self, text: str) -> str:
        """Convert supported integer, decimal, signed, and percent tokens.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported numeric expressions spelled in Chinese.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            r"CNY|RMB|¥|￥|元|人民币|HKD|TWD|MOP|SGD|HK\$|NT\$|澳门元|港币|新台币",
        )
        text = self._qualify_yuan_symbol(text)
        text = self._replace_currency_scientific_amounts(text)
        text = self._replace_regional_currency_amounts(text)
        text = self._replace_cny_amounts(text)
        text = self._replace_marked_ordinals(text)
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._DECIMAL_PERCENT_PATTERN.sub(self._replace_decimal_percent, text)
        text = self._unicode_sub(
            r"(?<!\p{M})(?<![A-Za-z0-9_.,:/+-])\d+(?!\p{M})(?![A-Za-z0-9_:/+-]|[.,](?=\d))",
            self._replace,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _replace_marked_ordinals(cls, text: str) -> str:
        """Expand digit strings after the explicit ordinal marker 第."""

        def replace(match: regex.Match[str]) -> str:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("digits")
            )
            if (len(digits) > 1 and digits.startswith("0")) or int(
                digits
            ) > cls.max_value:
                return match.group()
            return "第" + cls()._spell(int(digits))

        return cls._ORDINAL_PATTERN.sub(replace, text)

    @classmethod
    def _parse_cny_amount(cls, token: str) -> tuple[str, int, int] | None:
        """Parse a code-qualified CNY amount as exact yuan and fen values."""
        match = cls._CNY_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return None
        sign = match.group("sign_before") or match.group("sign_after") or ""
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        fraction = (
            match.group("prefix_fraction") or match.group("suffix_fraction") or ""
        )
        if len(fraction) > 2:
            return None
        integer = amount.partition(".")[0].replace(",", "")
        try:
            digits = "".join(str(unicodedata.decimal(digit)) for digit in integer)
            fraction_digits = "".join(
                str(unicodedata.decimal(digit)) for digit in fraction
            )
            if len(digits) > 1 and digits.startswith("0"):
                return None
            yuan = int(digits)
            if yuan > cls.max_value:
                return None
            fen = int(fraction_digits.ljust(2, "0")) if fraction_digits else 0
        except (ValueError, TypeError):
            return None
        return sign, yuan, fen

    def _replace_cny_amounts(self, text: str) -> str:
        """Render explicitly identified CNY amounts in yuan, jiao, and fen."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_cny_amount(match.group())
            if parsed is None:
                return match.group()
            sign, yuan, fen = parsed
            jiao, fen = divmod(fen, 10)
            parts: list[str] = []
            if yuan or (not jiao and not fen):
                parts.append(self._spell(yuan) + "元")
            if jiao:
                parts.append(self._spell(jiao) + "角")
            if fen:
                if yuan and not jiao:
                    parts.append("零")
                parts.append(self._spell(fen) + "分")
            if not yuan and (jiao or fen):
                parts.append("钱")
            words = "".join(parts)
            if sign in {"-", "−"}:
                return "负" + words
            return "正" + words if sign == "+" else words

        return self._CNY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_regional_currency_amount(cls, token: str) -> bool:
        """Validate a whole amount marked by a supported regional code."""
        match = cls._REGIONAL_CURRENCY_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        integer_text, separator, fraction = amount.partition(".")
        code = (match.group("prefix") or match.group("suffix")).upper()
        if separator and (
            code not in {"AUD", "CAD", "HKD", "MOP", "SGD", "TWD", "USD"}
            or len(fraction) > 2
        ):
            return False
        integer = integer_text.replace(",", "")
        try:
            digits = "".join(str(unicodedata.decimal(digit)) for digit in integer)
            if separator:
                for digit in fraction:
                    unicodedata.decimal(digit)
            return (len(digits) == 1 or not digits.startswith("0")) and int(
                digits
            ) <= cls.max_value
        except (TypeError, ValueError):
            return False

    def _replace_regional_currency_amounts(self, text: str) -> str:
        """Expand supported explicit regional-currency amounts."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_regional_currency_amount(token):
                return token
            code = (match.group("prefix") or match.group("suffix")).upper()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer_text, separator, fraction_text = amount.partition(".")
            integer = "".join(
                str(unicodedata.decimal(digit))
                for digit in integer_text
                if digit != ","
            )
            words = self._spell(int(integer)) + self._REGIONAL_CURRENCIES[code]
            if separator:
                fraction = "".join(
                    str(unicodedata.decimal(digit)) for digit in fraction_text
                )
                fen = int(fraction.ljust(2, "0"))
                if fen:
                    if code == "MOP":
                        ho, avo = divmod(fen, 10)
                        if ho:
                            words += self._spell(ho) + "毫"
                        if avo:
                            words += self._spell(avo) + "仙"
                    elif code == "TWD":
                        jiao, fen = divmod(fen, 10)
                        if jiao:
                            words += self._spell(jiao) + "角"
                        if fen:
                            words += self._spell(fen) + "分"
                    else:
                        words += self._spell(fen) + "分"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                return "负" + words
            return "正" + words if sign == "+" else words

        return self._REGIONAL_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_expression(cls, token: str) -> bool:
        """Check an entire token against the supported Mandarin syntax."""
        if cls._parse_cny_amount(token) is not None:
            return True
        if cls._is_supported_regional_currency_amount(token):
            return True
        scientific = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )
        if scientific is not None:
            _, integer, _, _, _ = scientific
            return not (len(integer) > 1 and integer.startswith("0"))
        match = cls._DECIMAL_PERCENT_PATTERN.fullmatch(token)
        if match is None:
            return False
        integer = match.group("integer")
        if len(integer) > 1 and integer.startswith("0"):
            return False
        try:
            return (
                int("".join(str(unicodedata.decimal(digit)) for digit in integer))
                <= cls.max_value
            )
        except (ValueError, TypeError):
            return False

    @classmethod
    def _replace_scientific_expression(cls, match: regex.Match[str]) -> str:
        """Render supported scientific notation using Mandarin math terms."""
        return cls._render_scientific_expression(match.group())

    @classmethod
    def _render_scientific_expression(cls, token: str) -> str:
        """Render one complete scientific literal, or preserve it if invalid."""
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )
        if parts is None:
            return token
        sign, integer, fraction, exponent_sign, exponent = parts
        if len(integer) > 1 and integer.startswith("0"):
            return token

        mantissa = cls()._spell(int(integer))
        if fraction:
            mantissa += "点" + "".join(cls._digits[int(digit)] for digit in fraction)
        if sign in {"-", "−"}:
            mantissa = "负" + mantissa
        elif sign == "+":
            mantissa = "正" + mantissa

        exponent_words = cls()._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "负" + exponent_words
        elif exponent_sign == "+":
            exponent_words = "正" + exponent_words
        return f"{mantissa}乘以十的{exponent_words}次方"

    def _replace_currency_scientific_amounts(self, text: str) -> str:
        """Render scientifically written amounts with explicit currency codes."""

        def replace(match: regex.Match[str]) -> str:
            if match.group("sign_before") and match.group("sign_after"):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            sign = match.group("sign_before") or match.group("sign_after") or ""
            scientific = self._render_scientific_expression(sign + amount)
            if scientific == sign + amount:
                return match.group()
            code = (match.group("prefix") or match.group("suffix")).upper()
            currency = (
                "元"
                if code in {"CNY", "RMB", "人民币"}
                else self._REGIONAL_CURRENCIES[code]
            )
            return scientific + currency

        return self._CURRENCY_SCIENTIFIC_PATTERN.sub(replace, text)

    def _qualify_yuan_symbol(self, text: str) -> str:
        """Resolve yuan symbols as CNY only for an explicit mainland locale."""
        if not self._accept_yuan_symbol:
            return text

        def qualify(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            sign = sign_before or sign_after
            candidate = f"{sign}CNY {match.group('amount')}"
            return (
                candidate
                if self._parse_cny_amount(candidate) is not None
                else match.group()
            )

        return self._CNY_SYMBOL_AMOUNT_PATTERN.sub(qualify, text)

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Protect unsupported numeric forms while allowing Mandarin forms."""
        text = self._qualify_yuan_symbol(text)
        text = self._replace_currency_scientific_amounts(text)
        text = self._replace_cny_amounts(text)
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=ChineseDigitsToWordsNumberNormalizer._is_supported_expression,
            additional_pattern=regex.compile(
                rf"(?:{ChineseDigitsToWordsNumberNormalizer._UNSUPPORTED_CNY_CONTEXT_PATTERN.pattern}|"
                rf"{ChineseDigitsToWordsNumberNormalizer._UNSUPPORTED_REGIONAL_CURRENCY_PATTERN.pattern}|"
                rf"{ChineseDigitsToWordsNumberNormalizer._UNSUPPORTED_SCIENTIFIC_PATTERN.pattern}|"
                rf"{ChineseDigitsToWordsNumberNormalizer._ARITHMETIC_CANDIDATE_PATTERN.pattern})",
                flags=ChineseDigitsToWordsNumberNormalizer._UNSUPPORTED_CNY_CONTEXT_PATTERN.flags
                | ChineseDigitsToWordsNumberNormalizer._UNSUPPORTED_REGIONAL_CURRENCY_PATTERN.flags
                | ChineseDigitsToWordsNumberNormalizer._UNSUPPORTED_SCIENTIFIC_PATTERN.flags,
            ),
        )

    def _replace_decimal_percent(self, match: regex.Match[str]) -> str:
        """Render Mandarin decimals, negative values, and percentages."""
        original = match.group(0)
        integer = "".join(
            str(unicodedata.decimal(digit)) for digit in match.group("integer")
        )
        if len(integer) > 1 and integer.startswith("0"):
            return original
        value = int(integer)
        if value > self.max_value:
            return original
        words = self._spell(value)
        fraction = match.group("fraction")
        if fraction is not None:
            digits = "".join(str(unicodedata.decimal(digit)) for digit in fraction)
            words += "点" + "".join(self._digits[int(digit)] for digit in digits)
        if match.group("percent") is not None:
            words = "百分之" + words
        if match.group("sign") in {"-", "−"}:
            words = "负" + words
        elif match.group("sign") == "+":
            words = "正" + words
        return words

    def _replace(self, match: re.Match[str]) -> str:
        digits = match.group()
        if len(digits) > 1 and digits.startswith("0"):
            return digits
        value = int(digits)
        text = match.string
        for position in (match.start() - 1, match.end()):
            if not 0 <= position < len(text):
                continue
            char = text[position]
            if unicodedata.category(char)[0] in {"L", "M", "N"} and not (
                0x3400 <= ord(char) <= 0x4DBF
                or 0x4E00 <= ord(char) <= 0x9FFF
                or 0xF900 <= ord(char) <= 0xFAFF
                or 0x20000 <= ord(char) <= 0x3134F
            ):
                return match.group()
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_ten_thousand(self, value: int, omit_leading_ten: bool = True) -> str:
        parts: list[str] = []
        remainder = value
        zero_pending = False
        for place, unit in self._places:
            digit, remainder = divmod(remainder, place)
            if digit:
                if zero_pending:
                    parts.append("零")
                    zero_pending = False
                if not (omit_leading_ten and place == 10 and digit == 1 and not parts):
                    parts.append(self._digits[digit])
                parts.append(unit)
            elif parts and remainder:
                zero_pending = True
        return "".join(parts)

    def _spell(self, value: int) -> str:
        if value == 0:
            return "零"
        groups: list[int] = []
        while value:
            value, group = divmod(value, 10_000)
            groups.append(group)
        groups.reverse()

        parts: list[str] = []
        previous_nonzero = False
        zero_group = False
        group_count = len(groups)
        for index, group in enumerate(groups):
            if not group:
                zero_group = previous_nonzero
                continue
            if previous_nonzero and (zero_group or group < 1000):
                parts.append("零")
            parts.append(self._under_ten_thousand(group, omit_leading_ten=index == 0))
            unit_index = group_count - index - 1
            parts.append(self._group_units[unit_index])
            previous_nonzero = True
            zero_group = False
        return "".join(parts)


class ChineseWordToDigitsNumberNormalizer(CharacterToDigitsNumberNormalizer):
    """Convert supported Simplified Chinese cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest cardinal integer accepted by this parser.
    """

    digits_to_words_normalizer_class = ChineseDigitsToWordsNumberNormalizer
    max_value = ChineseDigitsToWordsNumberNormalizer.max_value
    _DIGITS = {char: value for value, char in enumerate("零一二三四五六七八九")}
    _SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
    _LARGE_UNITS = {"万": 10_000, "亿": 100_000_000}
    _COUNTERS = ("个", "本", "张", "杯", "只")
    _UNSUPPORTED_FOLLOWERS = (
        "年",
        "月",
        "日",
        "号",
        "点",
        "时",
        "分",
        "秒",
        "元",
        "块",
        "角",
    )
    _NUMERIC_CHARACTERS = (
        frozenset(_DIGITS) | frozenset(_SMALL_UNITS) | frozenset(_LARGE_UNITS) | {"两"}
    )
    _SCIENTIFIC_WORD_EXPRESSION_PATTERN = regex.compile(
        rf"[负正]?[{''.join(_DIGITS)}十百千万亿两]+"
        rf"(?:点[{''.join(_DIGITS)}]+)?乘以十的[负正]?"
        rf"[{''.join(_DIGITS)}十百千万亿两]+次方"
        rf"(?:元|{'|'.join(regex.escape(name) for name in _CHINESE_REGIONAL_CURRENCIES.values())})"
    )

    def __call__(self, text: str) -> str:
        """Convert cardinal words while preserving scientific currency phrases."""
        protected: list[str] = []
        markers: list[str] = []

        def protect(match: regex.Match[str]) -> str:
            marker = chr(0xF0000 + len(protected))
            while marker in text or marker in markers:
                marker = chr(ord(marker) + 1)
            protected.append(match.group())
            markers.append(marker)
            return marker

        text = self._SCIENTIFIC_WORD_EXPRESSION_PATTERN.sub(protect, text)
        text = super().__call__(text)
        for marker, original in zip(markers, protected):
            text = text.replace(marker, original)
        return text

    @classmethod
    def _is_number_character(cls, char: str) -> bool:
        return char in cls._NUMERIC_CHARACTERS

    @classmethod
    def _parse_under_ten_thousand(
        cls, text: str, *, allow_bare_two: bool = False
    ) -> int | None:
        if text == "零":
            return 0
        if not text:
            return None

        value = 0
        previous_place = 10_000
        has_term = False
        zero_pending = False
        position = 0
        while position < len(text):
            char = text[position]
            if char == "零":
                if not has_term or zero_pending:
                    return None
                zero_pending = True
                position += 1
                continue

            if char in cls._SMALL_UNITS:
                if char != "十" or has_term:
                    return None
                coefficient, place = 1, 10
                next_position = position + 1
            else:
                coefficient = cls._DIGITS.get(char)
                if coefficient is None and char == "两":
                    coefficient = 2
                if coefficient is None or coefficient == 0:
                    return None
                if position + 1 < len(text) and text[position + 1] in cls._SMALL_UNITS:
                    place = cls._SMALL_UNITS[text[position + 1]]
                    if char == "两" and place == 10:
                        return None
                    next_position = position + 2
                else:
                    place = 1
                    if char == "两" and not (allow_bare_two and len(text) == 1):
                        return None
                    if position + 1 != len(text):
                        return None
                    next_position = position + 1

            if place >= previous_place:
                return None
            if has_term:
                if zero_pending:
                    if previous_place // place < 100:
                        return None
                elif previous_place != place * 10:
                    return None
            elif zero_pending:
                return None

            value += coefficient * place
            previous_place = place
            has_term = True
            zero_pending = False
            position = next_position

        return None if zero_pending else value

    @classmethod
    def _parse_number_characters(cls, text: str, start: int, end: int) -> int | None:
        number = text[start:end]
        if number == "零":
            return 0
        abbreviated_thousand = re.fullmatch(
            r"([一二三四五六七八九两])千([一二三四五六七八九])", number
        )
        if abbreviated_thousand is not None:
            coefficient = cls._DIGITS.get(abbreviated_thousand.group(1), 2)
            omitted_hundreds = cls._DIGITS[abbreviated_thousand.group(2)]
            return coefficient * 1000 + omitted_hundreds * 100
        if number == "两":
            return (
                2
                if any(text.startswith(counter, end) for counter in cls._COUNTERS)
                else None
            )

        if number.count("亿") > 1 or number.count("万") > 1:
            return None
        if (
            "亿" in number
            and "万" in number
            and number.index("万") < number.index("亿")
        ):
            return None

        total = 0
        rest = number
        has_yi = "亿" in number
        if has_yi:
            coefficient, rest = number.split("亿", 1)
            high = cls._parse_under_ten_thousand(coefficient, allow_bare_two=True)
            if high is None or high == 0:
                return None
            total += high * 100_000_000
            if rest.startswith("零"):
                zero_after_yi, rest = True, rest[1:]
            else:
                zero_after_yi = False
        else:
            zero_after_yi = False

        has_wan = "万" in rest
        if has_wan:
            coefficient, low_text = rest.split("万", 1)
            middle = cls._parse_under_ten_thousand(coefficient, allow_bare_two=True)
            if middle is None or middle == 0:
                return None
            if has_yi and zero_after_yi != (middle < 1000):
                return None
            total += middle * 10_000
        else:
            low_text = rest
            middle = None
            if has_yi and low_text and not zero_after_yi:
                return None

        if low_text.startswith("零"):
            zero_before_low, low_text = True, low_text[1:]
        else:
            zero_before_low = False
        if low_text:
            low = cls._parse_under_ten_thousand(low_text)
            if low is None or low == 0:
                return None
            if has_wan and zero_before_low != (low < 1000):
                return None
            if not has_wan and has_yi and zero_before_low:
                return None
            total += low
        elif zero_before_low:
            return None

        if not has_yi and not has_wan:
            return cls._parse_under_ten_thousand(number)
        if not total:
            return None
        return total

    @classmethod
    def _is_valid_number_span(cls, text: str, start: int, end: int) -> bool:
        for position in (start - 1, end):
            if not 0 <= position < len(text):
                continue
            char = text[position]
            if unicodedata.category(char)[0] not in {"L", "M", "N"}:
                continue
            codepoint = ord(char)
            is_han = any(
                lower <= codepoint <= upper
                for lower, upper in (
                    (0x3400, 0x4DBF),
                    (0x4E00, 0x9FFF),
                    (0xF900, 0xFAFF),
                    (0x20000, 0x3134F),
                )
            )
            if not is_han:
                return False
        if re.fullmatch(
            r"[一二三四五六七八九两]千[一二三四五六七八九]", text[start:end]
        ):
            suffix = text[end:]
            if suffix.startswith(tuple("。！？!?；;，,、")):
                pass
            elif suffix:
                if suffix[0].isspace():
                    suffix = suffix.lstrip()
                    if suffix and suffix[0] not in "。！？!?；;，,、":
                        return False
                else:
                    return False
        if start > 0 and text[start - 1] in {
            "第",
            "负",
            "負",
            "+",
            "-",
            "−",
            "￥",
            "¥",
        }:
            return False
        if text[max(0, start - 3) : start].endswith("百分之"):
            return False
        if text[max(0, start - 3) : start] in {"人民幣", "人民币"}:
            return False
        if end < len(text):
            if text[end] in cls._UNSUPPORTED_FOLLOWERS or text[end] in {
                "%",
                "％",
                "￥",
                "¥",
            }:
                return False
            counter = next(
                (item for item in cls._COUNTERS if text.startswith(item, end)), None
            )
            if counter is not None:
                after_counter = end + len(counter)
                if after_counter < len(text):
                    following = text[after_counter]
                    if unicodedata.category(following)[0] in {"L", "M", "N"}:
                        codepoint = ord(following)
                        if not (
                            0x3400 <= codepoint <= 0x9FFF
                            or 0xF900 <= codepoint <= 0xFAFF
                            or 0x20000 <= codepoint <= 0x3134F
                        ):
                            return False
                return True
            if text[end] == "〇":
                return False
            if "点" in text[max(0, start - 4) : start]:
                return False
            if "分之" in text[max(0, start - 4) : start]:
                return False
            if "百分之" in text[max(0, start - 4) : start]:
                return False
            if "\u4e00" <= text[end] <= "\u9fff":
                return False
            if start > 0 and "\u4e00" <= text[start - 1] <= "\u9fff":
                return False
        else:
            if (
                "点" in text[max(0, start - 4) : start]
                or "分之" in text[max(0, start - 4) : start]
            ):
                return False
            if start > 0 and "\u4e00" <= text[start - 1] <= "\u9fff":
                return False
        return True
