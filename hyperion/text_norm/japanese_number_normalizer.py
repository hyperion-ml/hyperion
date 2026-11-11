"""Japanese cardinals, scientific notation, and explicitly marked currency amounts.

References:
https://www.japanesepod101.com/japanese-numbers/
https://guidetojapanese.org/learn/complete/numeric_system
https://www.uni-due.de/imperia/md/content/japan/grammar_9.pdf
https://www.boj.or.jp/about/education/oshiete/money/c24.htm
https://en.wikipedia.org/wiki/Japanese_numerals
https://www.mext.go.jp/component/a_menu/education/micro_detail/__icsFiles/afieldfile/2015/10/06/1235807_022.pdf
https://cms1.ishikawa-c.ed.jp/unokej/wysiwyg/file/download/1/2548
https://www.gakushuin.ac.jp/~881791/radbookbasic/rbb20130117.pdf
https://www.moj.go.jp/content/001432730.pdf
https://unicode.org/cldr/charts/49/summary/ja.html
https://kids.usmint.gov/about-the-mint/dollar

Supports ungrouped nonnegative cardinal integers through 999,999,999,999,999,999.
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


class JapaneseDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Japanese cardinals, scientific notation, and explicit currencies.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999_999_999
    _digits = "零一二三四五六七八九"
    _places = ((1000, "千"), (100, "百"), (10, "十"), (1, ""))
    _group_units = ("", "万", "億", "兆", "京")
    _JPY_AMOUNT_TEXT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
    _CAD_AMOUNT_TEXT = rf"{_JPY_AMOUNT_TEXT}(?:\.\p{{Nd}}{{1,2}})?"
    _USD_AMOUNT_TEXT = _CAD_AMOUNT_TEXT
    _USD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:USD|US\$))\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_USD_AMOUNT_TEXT})|"
        rf"(?P<suffix_amount>{_USD_AMOUNT_TEXT})\s*(?P<suffix>(?i:USD|US\$)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%％‰]|[.,]\p{{Nd}})"
    )
    _USD_SCIENTIFIC_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{Latin}\p{M}\p{N}\p{Pc}.,:/+\-])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>(?i:USD|US\$))\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))|"
        r"(?P<suffix_amount>[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))\s*"
        r"(?P<suffix>(?i:USD|US\$)))"
        r"(?![\p{Latin}\p{M}\p{N}\p{Pc}%％‰]|[.,]\p{Nd})"
    )
    _CAD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:CAD|CA\$))\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_CAD_AMOUNT_TEXT})|"
        rf"(?P<suffix_amount>{_CAD_AMOUNT_TEXT})\s*(?P<suffix>(?i:CAD|CA\$)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%％‰]|[.,]\p{{Nd}})"
    )
    _CAD_SCIENTIFIC_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{Latin}\p{M}\p{N}\p{Pc}.,:/+\-])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>(?i:CAD|CA\$))\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))|"
        r"(?P<suffix_amount>[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))\s*"
        r"(?P<suffix>(?i:CAD|CA\$)))"
        r"(?![\p{Latin}\p{M}\p{N}\p{Pc}%％‰]|[.,]\p{Nd})"
    )
    _UNSUPPORTED_CAD_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{Nd}\p{Pc}A-Za-z.,:/+\-−])(?:"
        r"(?:CAD|CA\$)\s*[+\-−]?\s*(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        r"|[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))\s*(?:CAD|CA\$))"
        r"(?![\p{Nd}\p{Pc}A-Za-z%％‰])",
        flags=regex.IGNORECASE,
    )
    _JPY_AMOUNT_PATTERN = regex.compile(
        rf"(?P<code_expression>(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<code_sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>JPY)\s*(?P<code_sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_JPY_AMOUNT_TEXT})|"
        rf"(?P<suffix_amount>{_JPY_AMOUNT_TEXT})\s*(?P<suffix>JPY))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}}))|"
        rf"(?P<yen_expression>(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<yen_sign>[+\-−]?)(?P<yen_amount>{_JPY_AMOUNT_TEXT})\s*円"
        rf"(?!\p{{Nd}}|[.,]\p{{Nd}}))",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_JPY_CONTEXT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?P<sign>[+\-−]?)(?:(?:JPY\s*[+\-−]?\s*)?"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*(?:[eE][+\-−]?\p{{Nd}}+(?:[.,]\p{{Nd}}+)?)?"
        rf"\s*(?:JPY|円)|"
        rf"JPY\s*[+\-−]?\s*\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*"
        rf"(?:[eE][+\-−]?\p{{Nd}}+(?:[.,]\p{{Nd}}+)?)?)"
        rf"(?!\p{{Nd}}|[.,:/+\-−]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_JPY_SCIENTIFIC_PATTERN = regex.compile(
        rf"(?<![\p{{Nd}}\p{{Pc}}A-Za-z.,:/+\-−])(?:"
        rf"JPY\s*[+\-−]?\s*(?:\p{{Nd}}+(?:[.,]\p{{Nd}}+)?|[.,]\p{{Nd}}+)"
        rf"(?:[eE][+\-−]?\p{{Nd}}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{{Nd}}+|\*\*[+\-−]?\p{{Nd}}+))"
        rf"|[+\-−]?(?:\p{{Nd}}+(?:[.,]\p{{Nd}}+)?|[.,]\p{{Nd}}+)"
        rf"(?:[eE][+\-−]?\p{{Nd}}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{{Nd}}+|\*\*[+\-−]?\p{{Nd}}+))\s*JPY)"
        rf"(?![\p{{Nd}}\p{{Pc}}A-Za-z])",
        flags=regex.IGNORECASE,
    )
    _DECIMAL_PERCENT_PATTERN = regex.compile(
        r"(?<![\p{Latin}\p{M}\p{N}\p{Pc}\p{Sc}.,:/+＋×÷*\-−])"
        r"(?P<sign>[+＋\-−]?)(?P<integer>\p{Nd}+)"
        r"(?:\.(?P<fraction>\p{Nd}+))?(?P<percent>%|％)?"
        r"(?![\p{Latin}\p{M}\p{N}\p{Pc}\p{Sc}.,:/+＋×÷*\-−])"
    )
    _JAPANESE_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{Nd}\p{Pc}A-Za-z.,:/+\-−])"
        r"[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|[ \t]*[xX×*·⋅][ \t]*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        r"(?![\p{Nd}\p{Pc}A-Za-z%％‰\p{Sc}]|[.,]\p{Nd})"
    )
    _JPY_SCIENTIFIC_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{Latin}\p{M}\p{N}\p{Pc}.,:/+\-])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>(?i:JPY)|¥)\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))|"
        r"(?P<suffix_amount>[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))\s*"
        r"(?P<suffix>(?i:JPY)|円|¥))"
        r"(?![\p{Latin}\p{M}\p{N}\p{Pc}%％‰]|[.,]\p{Nd})"
    )
    _JPY_SYMBOL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign_before>[+\-−]?)¥\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<amount>{_JPY_AMOUNT_TEXT})"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Nd}+(?:\.\p{Nd}+)?"
        r"\s*[+＋]\s*\p{Nd}+(?:\.\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _EXPLICIT_ORDINAL_PATTERN = regex.compile(
        r"(?<!\p{Nd})第" r"(?P<value>\p{Nd}+)(?=[編章節回位巻号話問条部番表図弾戦次])"
    )
    _UNSUPPORTED_ORDINAL_CONTEXT_PATTERN = regex.compile(
        r"(?<!\p{Nd})第[+\-−]?\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*"
        r"(?:[編章節回位巻号話問条部番表図弾戦次])?"
    )

    def __init__(self, dialect: str | None = None) -> None:
        """Configure locale-dependent currency-symbol interpretation.

        Args:
            dialect: Optional ``languagecode-countrycode`` locale. ``ja-JP``
                or ``jpn-jpn`` allows ``¥`` to mean JPY. Without a Japanese
                locale the symbol remains unchanged because it can also mean
                Chinese yuan.
        """
        country = dialect.replace("_", "-").split("-")[-1].upper() if dialect else ""
        self._accept_yen_symbol = country in {"JP", "JPN"}

    def __call__(self, text: str) -> str:
        """Convert supported integer tokens in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported integers written in Japanese kanji.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"JPY|¥|￥|円|USD|US\$|CAD|CA\$"
        )
        text = self._replace_explicit_ordinals(text)
        text = self._replace_usd_scientific_amounts(text)
        text = self._replace_usd_amounts(text)
        text = self._replace_cad_scientific_amounts(text)
        text = self._replace_cad_amounts(text)
        text = self._replace_jpy_scientific_amounts(self._qualify_yen_symbol(text))
        text = self._replace_jpy_amounts(text)
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._JAPANESE_SCIENTIFIC_PATTERN.sub(
            self._replace_scientific_expression, text
        )
        text = self._replace_decimal_and_percent(text)
        text = self._unicode_sub(
            r"(?<!\p{M})(?<![A-Za-z0-9_.,:/+＋－−\-])\d+(?!\p{M})(?![A-Za-z0-9_:/+＋－−\-]|[.,](?=\d))",
            self._replace,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    def _replace_explicit_ordinals(self, text: str) -> str:
        """Render marked Japanese ordinals in kanji before validated counters."""

        def replace(match: regex.Match[str]) -> str:
            raw = match.group("value")
            if len(raw) > 1 and raw.startswith("0"):
                return match.group()
            try:
                value = int("".join(str(unicodedata.decimal(char)) for char in raw))
            except (TypeError, ValueError):
                return match.group()
            if not 1 <= value <= self.max_value:
                return match.group()
            return "第" + self._spell(value)

        return self._EXPLICIT_ORDINAL_PATTERN.sub(replace, text)

    @classmethod
    def _replace_usd_amounts(cls, text: str) -> str:
        """Render explicit USD/US$ amounts using 米ドル and セント."""

        def replace(match: regex.Match[str]) -> str:
            if match.group("sign_before") and match.group("sign_after"):
                return match.group()
            raw = match.group("prefix_amount") or match.group("suffix_amount")
            integer_text, separator, fraction_text = raw.partition(".")
            value = cls._parse_jpy_integer(integer_text)
            if value is None:
                return match.group()
            phrase = f"{cls()._spell(value)}米ドル"
            if separator:
                cents = int(
                    "".join(str(unicodedata.decimal(char)) for char in fraction_text)
                )
                if len(fraction_text) == 1:
                    cents *= 10
                if cents:
                    phrase += f"{cls()._spell(cents)}セント"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                phrase = "マイナス" + phrase
            elif sign == "+":
                phrase = "プラス" + phrase
            return phrase

        return cls._USD_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_usd_scientific_amounts(cls, text: str) -> str:
        """Render explicitly identified USD scientific expressions."""

        def replace(match: regex.Match[str]) -> str:
            if match.group("sign_before") and match.group("sign_after"):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign and amount[:1] in {"+", "-", "−"}:
                return match.group()
            rendered = cls._render_scientific_expression(sign + amount)
            if rendered == sign + amount:
                return match.group()
            return rendered + "米ドル"

        return cls._USD_SCIENTIFIC_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Japanese scientific notation using the period decimal mark."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Check explicitly supported currency and scientific expressions."""
        if cls._is_supported_jpy_amount(token):
            return True
        if cls._USD_AMOUNT_PATTERN.fullmatch(token) is not None:
            return True
        decimal = cls._DECIMAL_PERCENT_PATTERN.fullmatch(token)
        if decimal is not None:
            integer = decimal.group("integer")
            try:
                integer_digits = "".join(
                    str(unicodedata.decimal(char)) for char in integer
                )
                value = int(integer_digits)
            except (TypeError, ValueError):
                return False
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return False
            if value <= cls.max_value:
                return True
        parts = cls._scientific_components(token)
        if parts is None:
            return False
        _, integer_digits, _, _, _ = parts
        return not (len(integer_digits) > 1 and integer_digits.startswith("0"))

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render scientific notation without evaluating its exponent."""
        return self._render_scientific_expression(match.group())

    @classmethod
    def _render_scientific_expression(cls, token: str) -> str:
        """Render one complete Japanese scientific literal."""
        parts = cls._scientific_components(token)
        if parts is None:
            return token
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return token
        normalizer = cls()
        mantissa = normalizer._spell(int(integer_digits))
        if fraction_digits:
            mantissa += "点" + "".join(
                cls._digits[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "マイナス" + mantissa
        elif sign == "+":
            mantissa = "プラス" + mantissa
        exponent = normalizer._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "マイナス" + exponent
        elif exponent_sign == "+":
            exponent = "プラス" + exponent
        return f"{mantissa}かける十の{exponent}乗"

    def _replace_jpy_scientific_amounts(self, text: str) -> str:
        """Render scientific amounts with an explicit or locale-resolved yen marker."""

        def replace(match: regex.Match[str]) -> str:
            if match.group("sign_before") and match.group("sign_after"):
                return match.group()
            marker = match.group("prefix") or match.group("suffix")
            if marker == "¥" and not self._accept_yen_symbol:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign and amount[:1] in {"+", "-", "−"}:
                return match.group()
            scientific = self._render_scientific_expression(sign + amount)
            if scientific == sign + amount:
                return match.group()
            return scientific + "円"

        return self._JPY_SCIENTIFIC_AMOUNT_PATTERN.sub(replace, text)

    def _replace_decimal_and_percent(self, text: str) -> str:
        """Render signed decimals and percentages using Japanese readings.

        Fractional digits are read individually to retain written precision.
        A decimal attached to a yen amount is left to the yen-specific guard:
        fractional yen are not used as circulating currency.
        """

        def replace(match: regex.Match[str]) -> str:
            prefix = text[: match.start()]
            if regex.search(r"(?i:(?:JPY|USD|EUR|GBP|CNY|CAD|AUD))\s*$", prefix):
                return match.group()
            if regex.search(r"\p{Sc}\s*$", prefix):
                return match.group()
            integer = match.group("integer")
            fraction = match.group("fraction")
            percent = match.group("percent")
            if fraction is None and percent is None and not match.group("sign"):
                return match.group()
            try:
                integer_value = int(
                    "".join(str(unicodedata.decimal(char)) for char in integer)
                )
                fraction_digits = (
                    "".join(str(unicodedata.decimal(char)) for char in fraction)
                    if fraction
                    else ""
                )
            except ValueError:
                return match.group()
            if len(integer) > 1 and str(unicodedata.decimal(integer[0])) == "0":
                return match.group()
            if integer_value > self.max_value:
                return match.group()
            words = self._spell(integer_value)
            if fraction is not None:
                words += "点" + "".join(
                    self._digits[int(digit)] for digit in fraction_digits
                )
            if percent:
                words += "パーセント"
            sign = match.group("sign")
            if sign in {"-", "−"}:
                words = "マイナス" + words
            elif sign in {"+", "＋"}:
                words = "プラス" + words
            return words

        return self._DECIMAL_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_jpy_amount(cls, token: str) -> bool:
        """Check an explicit JPY-code amount for supported integer syntax."""
        match = cls._JPY_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        if match.group("yen_expression"):
            sign_before = match.group("yen_sign") or ""
            sign_after = ""
            amount = match.group("yen_amount")
        else:
            sign_before = match.group("code_sign_before") or ""
            sign_after = match.group("code_sign_after") or ""
            amount = match.group("prefix_amount") or match.group("suffix_amount")
        if sign_before and sign_after:
            return False
        return cls._parse_jpy_integer(amount) is not None

    @classmethod
    def _parse_jpy_integer(cls, amount: str) -> int | None:
        """Parse an unambiguous Japanese integer or comma-grouped integer."""
        groups = amount.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        digits = "".join(
            str(unicodedata.decimal(digit)) for digit in amount if digit != ","
        )
        if len(digits) > 1 and digits[0] == "0":
            return None
        try:
            value = int(digits)
        except (TypeError, ValueError):
            return None
        return value if value <= cls.max_value else None

    @classmethod
    def _replace_jpy_amounts(cls, text: str) -> str:
        """Render explicit JPY codes and Japanese ``円`` amounts.

        The ambiguous ``¥`` symbol is intentionally left to the unsupported
        expression protection because it can also identify Chinese yuan.
        """
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            prefix_text = text[: match.start()]
            suffix_text = text[match.end() :]
            if regex.search(
                r"(?:[eE][+\-−]?|(?:[xX×*·⋅]\s*10(?:\^|\*\*))[+\-−]?)$", prefix_text
            ) or regex.match(
                r"(?:[eE][+\-−]?\p{Nd}|\s*(?:[xX×*·⋅]\s*10(?:\^|\*\*)))",
                suffix_text,
            ):
                return match.group()
            if not cls._is_supported_jpy_amount(match.group()):
                return match.group()
            amount = (
                match.group("yen_amount")
                if match.group("yen_expression")
                else match.group("prefix_amount") or match.group("suffix_amount")
            )
            value = cls._parse_jpy_integer(amount)
            sign = (
                match.group("yen_sign")
                if match.group("yen_expression")
                else match.group("code_sign_before")
                or match.group("code_sign_after")
                or ""
            )
            prefix = (
                "マイナス" if sign in {"-", "−"} else "プラス" if sign == "+" else ""
            )
            return f"{prefix}{normalizer._spell(value)}円"

        return cls._JPY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_cad_amounts(cls, text: str) -> str:
        """Render explicit CAD/CA$ amounts using Japanese currency names.

        CAD is accepted only through an explicit code or qualified symbol;
        the ambiguous bare dollar sign is not interpreted. Decimal amounts
        are rendered as dollars and cents, retaining the written precision
        without rounding.
        """

        def replace(match: regex.Match[str]) -> str:
            if match.group("sign_before") and match.group("sign_after"):
                return match.group()
            raw = match.group("prefix_amount") or match.group("suffix_amount")
            integer_text, separator, fraction_text = raw.partition(".")
            value = cls._parse_jpy_integer(integer_text)
            if value is None:
                return match.group()
            phrase = f"{cls()._spell(value)}カナダドル"
            if separator:
                cents = int(
                    "".join(str(unicodedata.decimal(char)) for char in fraction_text)
                )
                if len(fraction_text) == 1:
                    cents *= 10
                if cents:
                    phrase += f"{cls()._spell(cents)}セント"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                phrase = "マイナス" + phrase
            elif sign == "+":
                phrase = "プラス" + phrase
            return phrase

        return cls._CAD_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_cad_scientific_amounts(cls, text: str) -> str:
        """Render explicitly identified CAD scientific expressions.

        This is a deterministic scoring composition of the documented
        Japanese scientific reading and CAD unit, not a claim that scientific
        notation is a conventional way to say a price.
        """

        def replace(match: regex.Match[str]) -> str:
            if match.group("sign_before") and match.group("sign_after"):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign and amount[:1] in {"+", "-", "−"}:
                return match.group()
            rendered = cls._render_scientific_expression(sign + amount)
            if rendered == sign + amount:
                return match.group()
            return rendered + "カナダドル"

        return cls._CAD_SCIENTIFIC_AMOUNT_PATTERN.sub(replace, text)

    def _qualify_yen_symbol(self, text: str) -> str:
        """Resolve ``¥`` as JPY only for an explicit Japanese locale."""
        if not self._accept_yen_symbol:
            return text

        def qualify(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            sign = sign_before or sign_after
            candidate = f"{sign}JPY {match.group('amount')}"
            return (
                candidate if self._is_supported_jpy_amount(candidate) else match.group()
            )

        return self._JPY_SYMBOL_AMOUNT_PATTERN.sub(qualify, text)

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Allow validated Japanese yen and coded dollar amounts."""
        text = self._replace_explicit_ordinals(text)
        text = self._replace_usd_scientific_amounts(text)
        text = self._replace_usd_amounts(text)
        text = self._replace_cad_scientific_amounts(text)
        text = self._replace_cad_amounts(text)
        text = self._qualify_yen_symbol(text)
        text = self._replace_jpy_scientific_amounts(text)
        text = self._replace_jpy_amounts(text)
        additional_pattern = regex.compile(
            rf"(?:{JapaneseDigitsToWordsNumberNormalizer._UNSUPPORTED_JPY_SCIENTIFIC_PATTERN.pattern}|"
            rf"{JapaneseDigitsToWordsNumberNormalizer._UNSUPPORTED_CAD_SCIENTIFIC_PATTERN.pattern}|"
            rf"{JapaneseDigitsToWordsNumberNormalizer._UNSUPPORTED_JPY_CONTEXT_PATTERN.pattern}|"
            rf"{JapaneseDigitsToWordsNumberNormalizer._UNSUPPORTED_ORDINAL_CONTEXT_PATTERN.pattern}|"
            rf"{JapaneseDigitsToWordsNumberNormalizer._JAPANESE_SCIENTIFIC_PATTERN.pattern}|"
            rf"{JapaneseDigitsToWordsNumberNormalizer._ARITHMETIC_PATTERN.pattern})",
            flags=JapaneseDigitsToWordsNumberNormalizer._UNSUPPORTED_JPY_SCIENTIFIC_PATTERN.flags
            | JapaneseDigitsToWordsNumberNormalizer._UNSUPPORTED_CAD_SCIENTIFIC_PATTERN.flags
            | JapaneseDigitsToWordsNumberNormalizer._UNSUPPORTED_JPY_CONTEXT_PATTERN.flags
            | JapaneseDigitsToWordsNumberNormalizer._UNSUPPORTED_ORDINAL_CONTEXT_PATTERN.flags
            | JapaneseDigitsToWordsNumberNormalizer._JAPANESE_SCIENTIFIC_PATTERN.flags
            | JapaneseDigitsToWordsNumberNormalizer._ARITHMETIC_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=JapaneseDigitsToWordsNumberNormalizer._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        text = match.string
        start, end = match.span()
        if self._has_unsupported_context(text, start, end):
            return match.group()
        return self._spell(value) if value <= self.max_value else match.group()

    @classmethod
    def _has_unsupported_context(cls, text: str, start: int, end: int) -> bool:
        """Keep unsupported Japanese numeric expressions and mixed words intact."""
        prefix = text[:start]
        suffix = text[end:]
        if BaseNumberNormalizer._has_adjacent_unsupported_number_symbol_at_offsets(
            text, start, end
        ):
            return True
        if any(
            prefix.endswith(marker)
            for marker in ("第", "負", "負の", "マイナス", "−", "－", "+", "＋")
        ):
            return True
        if any(
            suffix.startswith(marker)
            for marker in JapaneseWordToDigitsNumberNormalizer._UNSUPPORTED_FOLLOWERS
        ):
            return True
        if suffix.startswith(
            (
                "分の",
                "%",
                *JapaneseWordToDigitsNumberNormalizer._UNSUPPORTED_WORD_FOLLOWERS,
            )
        ):
            return True
        if re.match(
            r"(?:人|つ|個|本|枚|冊|台|匹|頭|杯|着|回|歳|才|件|軒|足|羽|名|校|曲|句|章)目",
            suffix,
        ):
            return True
        if prefix.endswith("分の"):
            return True

        for position in (start - 1, end):
            if not 0 <= position < len(text):
                continue
            char = text[position]
            category = unicodedata.category(char)[0]
            if category in {
                "L",
                "M",
                "N",
            } and not JapaneseWordToDigitsNumberNormalizer._is_japanese_word_character(
                char
            ):
                return True
            if char in JapaneseWordToDigitsNumberNormalizer._NUMBER_CHARACTERS:
                return True
        return False

    def _under_ten_thousand(self, value: int) -> str:
        parts: list[str] = []
        remainder = value
        for place, unit in self._places:
            digit, remainder = divmod(remainder, place)
            if not digit:
                continue
            if not (place > 1 and digit == 1):
                parts.append(self._digits[digit])
            parts.append(unit)
        return "".join(parts)

    def _spell(self, value: int) -> str:
        if value == 0:
            return "零"
        groups: list[int] = []
        while value:
            value, group = divmod(value, 10_000)
            groups.append(group)
        groups.reverse()
        group_count = len(groups)
        parts: list[str] = []
        for index, group in enumerate(groups):
            if not group:
                continue
            unit_index = group_count - index - 1
            parts.append(self._under_ten_thousand(group))
            parts.append(self._group_units[unit_index])
        return "".join(parts)


class JapaneseWordToDigitsNumberNormalizer(CharacterToDigitsNumberNormalizer):
    """Parse Japanese kanji cardinal expressions into digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest cardinal integer accepted by this parser.
    """

    digits_to_words_normalizer_class = JapaneseDigitsToWordsNumberNormalizer
    max_value = JapaneseDigitsToWordsNumberNormalizer.max_value
    _DIGITS = {char: value for value, char in enumerate("零一二三四五六七八九")}
    _DIGITS["〇"] = 0
    _SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
    _LARGE_UNITS = {"万": 10**4, "億": 10**8, "兆": 10**12, "京": 10**16}
    _NUMBER_CHARACTERS = (
        frozenset(_DIGITS) | frozenset(_SMALL_UNITS) | frozenset(_LARGE_UNITS)
    )
    _COUNTERS = frozenset("人つ個本枚冊台匹頭杯着回歳才件軒足羽名校曲句章")
    _UNSUPPORTED_FOLLOWERS = frozenset("年月日時分秒号円点番")
    _UNSUPPORTED_WORD_FOLLOWERS = ("ドル", "ユーロ", "ポンド", "ウォン", "パーセント")
    _KANJI_COMPARATORS = frozenset("以上以下未満強弱余超")
    # These lexical expressions contain a numeral character separated from
    # the rest of the expression by kana or an iteration mark. The character
    # parser otherwise sees that character as an isolated cardinal at a boundary.
    _AMBIGUOUS_LEXICAL_FORMS = (
        "唯一無二",
        "唯一",
        "統一",
        "均一",
        "同一",
        "画一",
        "逐一",
        "万が一",
        "一々",
        "三々五々",
    )

    @classmethod
    def _is_number_character(cls, char: str) -> bool:
        return char in cls._NUMBER_CHARACTERS

    @classmethod
    def _parse_under_ten_thousand(cls, text: str) -> int | None:
        if text in {"零", "〇"}:
            return 0
        if not text:
            return None

        total = 0
        current_digit = None
        previous_unit = 10_000
        for char in text:
            if char in cls._DIGITS:
                digit = cls._DIGITS[char]
                if digit == 0 or current_digit is not None:
                    return None
                current_digit = digit
                continue

            unit = cls._SMALL_UNITS.get(char)
            if unit is None or unit >= previous_unit:
                return None
            total += (1 if current_digit is None else current_digit) * unit
            current_digit = None
            previous_unit = unit

        return total + (current_digit or 0)

    @classmethod
    def _parse_number_characters(cls, text: str, start: int, end: int) -> int | None:
        expression = text[start:end]
        if expression in {"零", "〇"}:
            return 0

        for position, char in enumerate(expression):
            scale = cls._LARGE_UNITS.get(char)
            if scale is None:
                continue
            group = cls._parse_under_ten_thousand(expression[:position])
            if group is None or group == 0:
                return None
            return cls._parse_number_tail(
                group * scale, scale, expression[position + 1 :]
            )
        return cls._parse_under_ten_thousand(expression)

    @classmethod
    def _parse_number_tail(
        cls, total: int, previous_scale: int, tail: str
    ) -> int | None:
        while tail:
            scale_position = next(
                (index for index, char in enumerate(tail) if char in cls._LARGE_UNITS),
                -1,
            )
            if scale_position < 0:
                remainder = cls._parse_under_ten_thousand(tail)
                return (
                    None if remainder is None or remainder == 0 else total + remainder
                )
            scale = cls._LARGE_UNITS[tail[scale_position]]
            if scale >= previous_scale:
                return None
            group = cls._parse_under_ten_thousand(tail[:scale_position])
            if group is None or group == 0:
                return None
            total += group * scale
            previous_scale = scale
            tail = tail[scale_position + 1 :]
        return total

    @staticmethod
    def _is_japanese_word_character(char: str) -> bool:
        """Check whether a Unicode word character belongs to Japanese text."""
        codepoint = ord(char)
        return any(
            lower <= codepoint <= upper
            for lower, upper in (
                (0x3040, 0x30FF),
                (0x31F0, 0x31FF),
                (0x3400, 0x4DBF),
                (0x4E00, 0x9FFF),
                (0xF900, 0xFAFF),
                (0xFF66, 0xFF9D),
                (0x20000, 0x3134F),
                (0x1B000, 0x1B16F),
            )
        )

    @classmethod
    def _is_valid_number_span(cls, text: str, start: int, end: int) -> bool:
        for position in (start - 1, end):
            if not 0 <= position < len(text):
                continue
            char = text[position]
            if unicodedata.category(char)[0] in {
                "L",
                "M",
                "N",
            } and not cls._is_japanese_word_character(char):
                return False
        for form in cls._AMBIGUOUS_LEXICAL_FORMS:
            first_possible_start = max(0, start - len(form) + 1)
            for position in range(first_possible_start, start + 1):
                if text.startswith(form, position) and end <= position + len(form):
                    return False
        prefix = text[max(0, start - 5) : start]
        suffix = text[end:]
        if prefix.endswith(("第", "負", "負の", "マイナス", "数")):
            return False
        if prefix.endswith("分の"):
            return False
        if start > 0 and (
            text[start - 1] in {"−", "－", "+", "-", "点"} or text[start - 1].isdigit()
        ):
            return False
        if suffix.startswith(("点", "分の", "パーセント", "%")):
            return False
        if re.match(
            r"(?:人|つ|個|本|枚|冊|台|匹|頭|杯|着|回|歳|才|件|軒|足|羽|名|校|曲|句|章)目",
            suffix,
        ):
            return False
        if end < len(text) and text[end] in cls._UNSUPPORTED_FOLLOWERS:
            return False
        if end < len(text) and text[end] in cls._COUNTERS:
            after_counter = end + 1
            if (
                after_counter < len(text)
                and unicodedata.category(text[after_counter])[0] in {"L", "M", "N"}
                and not cls._is_japanese_word_character(text[after_counter])
            ):
                return False
        if end < len(text) and text[end].isdigit():
            return False
        if re.match(r"[.,]\s*\d", suffix):
            return False

        if end < len(text) and "\u3400" <= text[end] <= "\u9fff":
            if (
                text[end] not in cls._COUNTERS
                and text[end] not in cls._KANJI_COMPARATORS
            ):
                return False
        return True
