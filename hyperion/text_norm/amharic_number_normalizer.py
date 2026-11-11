"""Amharic cardinal number normalization.

Sources:
https://wisc.pb.unizin.org/lctlresources/chapter/numbers/
https://www.omniglot.com/language/numbers/amharic.htm
https://publications.lib.chalmers.se/records/fulltext/146295.pdf
https://elias.fas.harvard.edu/index.php/languages/amharic/beginning/5/numbers
https://adamyts.wixsite.com/learnamharic/personal-pronouns-numbers
https://www.unicode.org/cldr/charts/47/verify/numbers/am.html
https://temari.et/am/study/grade-7-mathematics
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

_AMHARIC_UNITS = {
    0: "ዜሮ",
    1: "አንድ",
    2: "ሁለት",
    3: "ሶስት",
    4: "አራት",
    5: "አምስት",
    6: "ስድስት",
    7: "ሰባት",
    8: "ስምንት",
    9: "ዘጠኝ",
}
_AMHARIC_TENS = {
    2: "ሀያ",
    3: "ሰላሳ",
    4: "አርባ",
    5: "አምሳ",
    6: "ስልሳ",
    7: "ሰባ",
    8: "ሰማኒያ",
    9: "ዘጠና",
}

# Ethiopian calendar months, with the Gregorian month spellings from CLDR's
# Amharic locale. These are context cues only; the normalizer does not parse
# or convert dates.
_DATE_MONTHS = frozenset(
    {
        "መስከረም",
        "ጥቅምት",
        "ኅዳር",
        "ሕዳር",
        "ታህሣሥ",
        "ታኅሣሥ",
        "ጥር",
        "የካቲት",
        "መጋቢት",
        "ሚያዝያ",
        "ሚያዚያ",
        "ግንቦት",
        "ሰኔ",
        "ሐምሌ",
        "ነሐሴ",
        "ጳጉሜ",
        "ጳጕሜ",
        "ጃንዋሪ",
        "ጃን",
        "ፌብሩዋሪ",
        "ፌብ",
        "ማርች",
        "ኤፕሪል",
        "ኤፕሪ",
        "ሜይ",
        "ጁን",
        "ጁላይ",
        "ኦገስት",
        "ኦገስ",
        "ሴፕቴምበር",
        "ሴፕቴ",
        "ኦክቶበር",
        "ኦክቶ",
        "ኖቬምበር",
        "ኖቬም",
        "ዲሴምበር",
    }
)
_TIME_CONTEXT_WORDS = frozenset(
    {
        "ሰዓት",
        "ሰአት",
        "ጠዋት",
        "ጡዋት",
        "ረፋድ",
        "ከሰዓት",
        "ከሰአት",
        "ማታ",
        "ሌሊት",
        "እኩለ",
        "ንጋት",
        "ውደቀት",
        "ሲደነግዝ",
        "ምሽት",
        "ነጋት",
        "ደቂቃ",
        "ደቂቃዎች",
        "ሩብ",
        "ተኩል",
    }
)

_AMHARIC_MONEY_AMOUNT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)(?:\.\p{Nd}{1,2})?"
_AMHARIC_SCALE_WORDS = r"(?:ሺህ|ሺ|ሚሊዮን|ቢሊዮን|ቢልዮን|million|billion|thousand)"
_AMHARIC_LOCAL_SCALE_WORDS = r"(?:ሺህ|ሺ|ሚሊዮን|ቢሊዮን|ቢልዮን)"
_AMHARIC_SCALED_MONEY_AMOUNT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)(?:\.\p{Nd}+)?"
_AMHARIC_ETB_SCALED_AMOUNT_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
    rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>ETB|Br)\s*"
    rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_AMHARIC_SCALED_MONEY_AMOUNT})"
    rf"\s*(?P<prefix_scale>{_AMHARIC_LOCAL_SCALE_WORDS})(?:\s*ብር)?|"
    rf"(?P<suffix_amount>{_AMHARIC_SCALED_MONEY_AMOUNT})\s*"
    rf"(?P<suffix_scale>{_AMHARIC_LOCAL_SCALE_WORDS})\s*"
    rf"(?P<suffix>ETB|Br|ብር))"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
    flags=regex.IGNORECASE,
)
_AMHARIC_ETB_AMOUNT_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
    rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>ETB|Br)\s*"
    rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_AMHARIC_MONEY_AMOUNT})|"
    rf"(?P<suffix_amount>{_AMHARIC_MONEY_AMOUNT})\s*(?P<suffix>ETB|Br|ብር))"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%％\p{{Sc}}]|[.,]\p{{Nd}})"
    rf"(?!\s*(?:ብር|{_AMHARIC_SCALE_WORDS}))",
    flags=regex.IGNORECASE,
)
_AMHARIC_UNSUPPORTED_ETB_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
    r"(?:(?:ETB|Br)\s*[+\-−]?\s*|[+\-−]?\s*)\p{Nd}+(?:[.,:/\u2212\-]\p{Nd}+)*"
    rf"\s*(?:ETB|Br|ብር)(?:\s*{_AMHARIC_SCALE_WORDS})?|"
    rf"(?:ETB|Br)\s*[+\-−]?\s*\p{{Nd}}+(?:[.,:/\u2212\-]\p{{Nd}}+)*"
    rf"(?:\s*{_AMHARIC_SCALE_WORDS})?)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
    flags=regex.IGNORECASE,
)
_AMHARIC_UNSUPPORTED_ETB_SCALED_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
    rf"[+\-−]?(?:(?:ETB|Br)\s*[+\-−]?\s*"
    rf"\p{{Nd}}+(?:[.,:/\-−]\p{{Nd}}+)*\s*{_AMHARIC_SCALE_WORDS}(?:\s*ብር)?|"
    rf"\p{{Nd}}+(?:[.,:/\-−]\p{{Nd}}+)*\s*{_AMHARIC_SCALE_WORDS}\s*"
    rf"(?:ETB|Br|ብር))"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
    flags=regex.IGNORECASE,
)
_AMHARIC_UNSUPPORTED_ETB_SCIENTIFIC_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
    r"(?:ETB|Br)\s*[+\-−]?\s*[.,]?\p{Nd}+(?:[.,]\p{Nd}+)?"
    r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^|\*\*)[+\-−]?\p{Nd}+)"
    r"|[+\-−]?[.,]?\p{Nd}+(?:[.,]\p{Nd}+)?"
    r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^|\*\*)[+\-−]?\p{Nd}+)"
    r"\s*(?:ETB|Br|ብር))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
    flags=regex.IGNORECASE,
)
_AMHARIC_ARITHMETIC_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[+\-−]?\p{Nd}+"
    r"(?:[.,]\p{Nd}+)?"
    r"(?:\s*[+×÷*/=]\s*[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?"
    r"|\s+[-−]\s+[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?)+"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
)
_AMHARIC_CURRENCY_ARITHMETIC_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
    rf"[+\-−]?\s*(?:ETB|Br|ብር)\s*[+\-−]?\s*"
    rf"\p{{Nd}}+(?:[.,]\p{{Nd}}+)*(?:\s*{_AMHARIC_SCALE_WORDS})?"
    rf"\s*[+\-−]\s*\p{{Nd}}+(?:[.,]\p{{Nd}}+)*|"
    rf"[+\-−]?\s*\p{{Nd}}+(?:[.,]\p{{Nd}}+)*"
    rf"\s*[+\-−]\s*\p{{Nd}}+(?:[.,]\p{{Nd}}+)*"
    rf"(?:\s*{_AMHARIC_SCALE_WORDS})?\s*(?:ETB|Br|ብር))"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
    flags=regex.IGNORECASE,
)


class AmharicDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Amharic cardinal and selected numeric expressions.

    Cardinal composition uses descending thousand-, million-, and billion-scale
    groups through 999,999,999,999. Decimal points use
    ``ነጥብ``; nonzero fractional groups are read as cardinals, while groups
    containing zero are read digitwise to preserve written precision.
    Percentages use ``በመቶ``; signs use the school-mathematics adjectives
    ``አሉታዊ`` and ``አዎንታዊ``. Scientific notation follows the Grade 6 mathematics
    textbook reading ``[mantissa] ሲባዛ አስር ርቢ [exponent]``. Decimal/grouping punctuation follows Amharic CLDR.
    Explicit ``ETB``/``Br`` codes and ``ብር`` markers support two fractional digits,
    spoken as ``ብር ከ ... ሳንቲም``; ambiguous currency symbols are preserved.

    Attributes:
        max_value: Largest supported nonnegative cardinal value.
    """

    max_value = 999_999_999_999
    _units = _AMHARIC_UNITS
    units = _units
    _tens = _AMHARIC_TENS
    tens = _tens
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _NUMERIC_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        decimal_separators=(".",),
        grouping_separators=(",",),
        allow_positive_sign=True,
    )

    @classmethod
    def _parse_scaled_etb_amount(
        cls, amount: str, scale: int
    ) -> tuple[int, int] | None:
        """Parse a scaled birr expression into exact birr and santim values."""
        integer_text, decimal_mark, fraction_text = amount.partition(".")
        groups = integer_text.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for char in "".join(groups)
            )
            fraction_digits = "".join(
                str(unicodedata.decimal(char)) for char in fraction_text.rstrip("0")
            )
        except (TypeError, ValueError):
            return None
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        if decimal_mark and not fraction_text:
            return None
        if len(integer_digits) > len(str(cls.max_value // scale)):
            return None
        if len(fraction_digits) > len(str(scale)) - 1 + 2:
            return None
        try:
            coefficient_numerator = int(integer_digits + fraction_digits)
        except ValueError:
            return None
        denominator = 10 ** len(fraction_digits)
        total_santim_numerator = coefficient_numerator * scale * 100
        if total_santim_numerator % denominator:
            return None
        total_santim = total_santim_numerator // denominator
        birr, santim = divmod(total_santim, 100)
        if birr > cls.max_value:
            return None
        return birr, santim

    @classmethod
    def _replace_scaled_etb_amounts(cls, text: str) -> str:
        """Expand ETB amounts written with an Amharic scale word."""
        scale_values = {
            "ሺህ": 1_000,
            "ሺ": 1_000,
            "ሚሊዮን": 1_000_000,
            "ቢሊዮን": 1_000_000_000,
            "ቢልዮን": 1_000_000_000,
        }
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            scale_word = match.group("prefix_scale") or match.group("suffix_scale")
            scale = scale_values[scale_word]
            parsed = cls._parse_scaled_etb_amount(amount, scale)
            if parsed is None:
                return match.group()
            birr, santim = parsed
            parts = []
            if birr or not santim:
                parts.append(f"{normalizer._spell(birr)} ብር")
            if santim:
                minor = f"{normalizer._spell(santim)} ሳንቲም"
                parts.append(f"ከ{minor}" if parts else minor)
            result = " ".join(parts)
            sign = sign_before or sign_after
            if sign in {"-", "−"}:
                result = "አሉታዊ " + result
            elif sign == "+":
                result = "አዎንታዊ " + result
            return result

        return _AMHARIC_ETB_SCALED_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_etb_amounts(cls, text: str) -> str:
        """Expand explicitly marked Ethiopian birr amounts.

        Amounts use period decimals, comma triplet grouping, one birr = 100
        santim, and the Ethiopian wording pattern ``birr ከ santim``.
        """

        text = cls._replace_scaled_etb_amounts(text)

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer_text, separator, fraction_text = amount.partition(".")
            groups = integer_text.split(",")
            if len(groups) > 1 and (
                not 1 <= len(groups[0]) <= 3
                or any(len(group) != 3 for group in groups[1:])
            ):
                return match.group()
            integer_digits = "".join(groups)
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return match.group()
            try:
                value = int(
                    "".join(str(unicodedata.decimal(char)) for char in integer_digits)
                )
                santim = (
                    int(
                        "".join(
                            str(unicodedata.decimal(char)) for char in fraction_text
                        ).ljust(2, "0")
                    )
                    if separator
                    else 0
                )
            except (ValueError, TypeError):
                return match.group()
            if value > cls.max_value or santim > cls.max_value:
                return match.group()

            parts = []
            if value or not santim:
                parts.append(f"{cls()._spell(value)} ብር")
            if santim:
                minor_words = cls()._spell(santim)
                if parts:
                    parts.append(f"ከ{minor_words} ሳንቲም")
                else:
                    parts.append(f"{minor_words} ሳንቲም")
            result = " ".join(parts)
            sign = sign_before or sign_after
            if sign in {"-", "−"}:
                result = "አሉታዊ " + result
            elif sign == "+":
                result = "አዎንታዊ " + result
            return result

        return _AMHARIC_ETB_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate supported Amharic decimals, signs, and percentages."""
        if cls._is_supported_scientific_percentage(token):
            return True
        if cls._scientific_components(token) is not None:
            return True
        if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        ):
            return False
        match = BaseNumberNormalizer._decimal_percent_expression_pattern(
            (".",), (",",)
        ).fullmatch(token)
        if match is None or match.group("fraction") is None:
            return True
        fraction = match.group("fraction")
        try:
            return (
                int("".join(str(unicodedata.decimal(char)) for char in fraction))
                <= cls.max_value
            )
        except (TypeError, ValueError):
            return False

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse supported Amharic scientific notation without evaluating it."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    @classmethod
    def _replace_scientific(cls, match: regex.Match[str]) -> str:
        """Render scientific notation using the sourced Amharic math reading."""
        return cls._render_scientific_token(match.group())

    @classmethod
    def _render_scientific_token(cls, token: str) -> str:
        """Render one scientific expression without a trailing percent sign."""
        parts = cls._scientific_components(token)
        if parts is None:
            return token
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("." + fraction if fraction else "")
        words = cls()._replace_supported_expressions(mantissa)
        if sign in {"-", "−"}:
            words = "አሉታዊ " + words
        elif sign == "+":
            words = "አዎንታዊ " + words
        exponent_words = cls()._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "አሉታዊ " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "አዎንታዊ " + exponent_words
        return f"{words} ሲባዛ አስር ርቢ {exponent_words}"

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        """Check scientific percentages using the Amharic scientific parser."""
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if match is None:
            return False
        return cls._scientific_components(match.group("number")) is not None

    @classmethod
    def _replace_scientific_percentages(cls, text: str) -> str:
        """Append the sourced Amharic percent phrase to scientific readings."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            cls._is_supported_scientific_percentage,
            cls._render_scientific_token,
            " በመቶ",
        )

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported expressions and admit validated Amharic forms."""
        text = cls._replace_etb_amounts(text)
        additional_pattern = regex.compile(
            rf"(?:{_AMHARIC_UNSUPPORTED_ETB_SCALED_PATTERN.pattern}|"
            rf"{_AMHARIC_UNSUPPORTED_ETB_PATTERN.pattern}|"
            rf"{_AMHARIC_UNSUPPORTED_ETB_SCIENTIFIC_PATTERN.pattern}|"
            rf"{_AMHARIC_ARITHMETIC_PATTERN.pattern})",
            flags=_AMHARIC_UNSUPPORTED_ETB_SCALED_PATTERN.flags
            | _AMHARIC_UNSUPPORTED_ETB_PATTERN.flags
            | _AMHARIC_UNSUPPORTED_ETB_SCIENTIFIC_PATTERN.flags
            | _AMHARIC_ARITHMETIC_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )

    def __call__(self, text: str) -> str:
        """Expand supported Amharic cardinals and numeric expressions.

        Args:
            text: Amharic text containing integer tokens.

        Returns:
            Text with supported numeric expressions spelled in Amharic.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_pattern_matches(
            text, _AMHARIC_CURRENCY_ARITHMETIC_PATTERN
        )
        text = self._replace_etb_amounts(text)
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_supported_expressions(text)
        return self.restore_protected_numbers(text, protected)

    def _replace_supported_expressions(self, text: str) -> str:
        """Render validated expressions while retaining calendar/clock contexts."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_numeric_expression(token):
                return token
            before = text[: match.start()]
            after = text[match.end() :]
            previous = re.search(r"([\w\u1200-\u137f]+)\s*$", before)
            following = re.match(r"\s*([\w\u1200-\u137f]+)", after)
            previous_word = previous.group(1) if previous else ""
            following_word = following.group(1) if following else ""
            if previous_word in _DATE_MONTHS or following_word in _DATE_MONTHS:
                return token
            if (
                previous_word in _TIME_CONTEXT_WORDS
                or following_word in _TIME_CONTEXT_WORDS
            ):
                return token
            if re.match(r"\s*ዓ\s*[/.:፡]?\s*ም(?:\b|$)", after):
                return token

            parsed = self._NUMERIC_PATTERN.fullmatch(token)
            assert parsed is not None
            integer = parsed.group("integer").replace(",", "")
            integer_digits = "".join(str(unicodedata.decimal(char)) for char in integer)
            words = self._spell(int(integer_digits))
            fraction = parsed.group("fraction")
            if fraction:
                fraction_digits = "".join(
                    str(unicodedata.decimal(char)) for char in fraction
                )
                fraction_words = (
                    " ".join(self._units[int(digit)] for digit in fraction_digits)
                    if "0" in fraction_digits
                    else self._spell(int(fraction_digits))
                )
                words += " ነጥብ " + fraction_words
            if parsed.group("percent"):
                words += " በመቶ"
            sign = parsed.group("sign") or ""
            if sign in {"-", "−"}:
                words = "አሉታዊ " + words
            elif sign == "+":
                words = "አዎንታዊ " + words
            return words

        return self._NUMERIC_PATTERN.sub(replace, text)

    def _replace_in_context(self, text: str, match: re.Match[str]) -> str:
        """Keep date and clock numerals numeric; those forms are unsupported."""
        before = text[: match.start()]
        after = text[match.end() :]
        previous = re.search(r"([\w\u1200-\u137f]+)\s*$", before)
        following = re.match(r"\s*([\w\u1200-\u137f]+)", after)
        previous_word = previous.group(1) if previous else ""
        following_word = following.group(1) if following else ""
        if previous_word in _DATE_MONTHS or following_word in _DATE_MONTHS:
            return match.group()
        if (
            previous_word in _TIME_CONTEXT_WORDS
            or following_word in _TIME_CONTEXT_WORDS
        ):
            return match.group()
        # Ethiopic calendar year markers are commonly written ዓ/ም, ዓ፡ም,
        # or ዓ.ም after the year. The periods/colon are stripped later by the
        # text normalizer, so recognize the marker before that cleanup.
        if re.match(r"\s*ዓ\s*[/.:፡።]?\s*ም(?:\b|$)", after):
            return match.group()
        return self._replace(match)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return "አስር" if value == 10 else f"አስራ {self._units[value - 10]}"
        tens, units = divmod(value, 10)
        result = self._tens[tens]
        return result if not units else f"{result} {self._units[units]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        result = f"{self._units[hundreds]} መቶ"
        return result if not remainder else f"{result} {self._under_100(remainder)}"

    def _under_1m(self, value: int) -> str:
        if value < 1000:
            return self._under_1000(value)
        thousands, remainder = divmod(value, 1000)
        result = f"{self._under_1000(thousands)} ሺህ"
        return result if not remainder else f"{result} {self._under_1000(remainder)}"

    def _spell(self, value: int) -> str:
        if value < 1_000_000:
            return self._under_1m(value)
        if value < 1_000_000_000:
            coefficient, remainder = divmod(value, 1_000_000)
            scale_words = "መቶ" if coefficient == 100 else self._under_1m(coefficient)
            words = f"{scale_words} ሚሊዮን"
        else:
            coefficient, remainder = divmod(value, 1_000_000_000)
            scale_words = "መቶ" if coefficient == 100 else self._under_1m(coefficient)
            words = f"{scale_words} ቢሊዮን"
        return words if not remainder else f"{words} {self._spell(remainder)}"


class AmharicWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert supported Amharic cardinal phrases to digits.

    The parser uses an explicit Amharic vocabulary and descending additive
    place-value grammar for units, tens, hundreds, thousands, millions, and
    billions through 999,999,999,999.
    It accepts only the renderer's established spelling forms and preserves
    unsupported or malformed expressions.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words renderer.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = AmharicDigitsToWordsNumberNormalizer
    max_value = AmharicDigitsToWordsNumberNormalizer.max_value
    _units = {word: value for value, word in _AMHARIC_UNITS.items()}
    # Appleyard's Colloquial Amharic number table lists ሦስት alongside the
    # more common spelling ሶስት.
    _units["ሦስት"] = 3
    _tens = {word: value * 10 for value, word in _AMHARIC_TENS.items()}
    # Independent sources list these orthographic alternatives alongside the
    # reverse renderer's canonical spellings (Appleyard; Omniglot; MetaAppz).
    _tens_aliases = {
        "ሃያ": 20,
        "ሠላሳ": 30,
        "ሃምሳ": 50,
        "ሀምሳ": 50,
        "ስድሳ": 60,
        "ሰማንያ": 80,
    }
    _scales = {
        "መቶ": 100,
        "ሺህ": 1_000,
        "ሺ": 1_000,
        "ሚሊዮን": 1_000_000,
        "ቢሊዮን": 1_000_000_000,
        "ቢልዮን": 1_000_000_000,
    }
    _ten = "አስር"
    # Omniglot spells ten ``አስር``; the MetaAppz Amharic/Geez table lists
    # ``አሥር``. Keep this as a targeted lexical alias rather than removing
    # Ethiopic marks from all input.
    _ten_aliases = {"አሥር"}
    _teens_prefix = "አስራ"
    _million = "ሚሊዮን"
    # The Harvard ELIAS lesson gives this orthographic alternative for
    # 1,300,000. Accept it as an input alias alongside the productive scale
    # construction supported by the Amhara Grade 4 mathematics textbook.
    _attested_compound_phrases = {("አንድ", "ሚሊዮን", "ሰዎስት", "መቶ", "ሺ"): 1_300_000}
    # These words identify constructions that this cardinal-only parser does
    # not convert. Guard both sides so e.g. a spoken decimal is not partially
    # normalized as two unrelated integers. Million and billion are supported
    # scales and therefore deliberately do not appear in this set.
    _unsupported_number_context_words = frozenset(
        {
            "ነጥብ",
            "በመቶ",
            "ብር",
            "ሳንቲም",
            "ዶላር",
            "ቀን",
            "ዓ",
            "ም",
            "ዓመተ",
            *_DATE_MONTHS,
            *_TIME_CONTEXT_WORDS,
        }
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in cls._units
            or word in cls._tens
            or word in cls._tens_aliases
            or word == cls._ten
            or word in cls._ten_aliases
            or word in cls._scales
            or word
            in {
                cls._teens_prefix,
                cls._million,
                "ሰዎስት",
                "ቢሊዮን",
                "ቢልዮን",
            }
        )

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        # አንድ is also used as a masculine indefinite determiner. Preserve the
        # isolated form and noun-modifier cases; retain it as a coefficient
        # only when a numeric scale or an explicit list separator makes the
        # cardinal reading clear.
        if words[start] != "አንድ" or end != start + 1:
            return True

        def word_at(index: int) -> str:
            if index < 0 or index >= len(matches):
                return ""
            return cls._normalize_word(matches[index].group())

        def gap_at(left: int, right: int) -> str:
            gap = text[matches[left].end() : matches[right].start()]
            return "" if cls._contains_sentence_boundary(gap) else gap

        commas = (",", "፣")
        next_word = word_at(start + 1)
        if next_word and cls._is_number_word(next_word):
            if any(mark in gap_at(start, start + 1) for mark in commas):
                return True

        previous_word = word_at(start - 1)
        following_gap = (
            text[matches[start].end() : matches[start + 1].start()]
            if start + 1 < len(matches)
            else ""
        )
        is_final_list_item = start + 1 == len(
            matches
        ) or cls._contains_sentence_boundary(following_gap)
        return (
            previous_word != ""
            and cls._is_number_word(previous_word)
            and any(mark in gap_at(start - 1, start) for mark in commas)
            and is_final_list_item
        )

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        for phrase, value in cls._attested_compound_phrases.items():
            if tuple(words[start : start + len(phrase)]) == phrase:
                return value, start + len(phrase)
        stop = start
        while stop < len(words) and words[stop] in cls._number_word_set():
            stop += 1
        phrase = words[start:stop]
        if not phrase:
            return None
        if not any(cls._scales.get(word, 0) >= 1_000 for word in phrase):
            value = cls._parse_under_1000(phrase)
            return None if value is None else (value, stop)
        total = 0
        group_start = 0
        previous_scale = cls.max_value + 1
        found_scale = False
        for index, word in enumerate(phrase):
            scale = cls._scales.get(word)
            if scale is None or scale < 1_000:
                continue
            if scale >= previous_scale:
                return None
            if index == group_start:
                if index != 0:
                    return None
                coefficient = 1
            else:
                coefficient = cls._parse_under_1000(phrase[group_start:index])
            if coefficient is None or coefficient == 0:
                return None
            total += coefficient * scale
            group_start = index + 1
            previous_scale = scale
            found_scale = True

        remainder_words = phrase[group_start:]
        if remainder_words:
            remainder = cls._parse_under_1000(remainder_words)
            if remainder is None or remainder == 0:
                return None
            total += remainder
        elif not found_scale:
            return None
        value = total
        if value > cls.max_value:
            return None
        return value, stop

    @classmethod
    def _number_word_set(cls) -> set[str]:
        return (
            cls._units.keys()
            | cls._tens.keys()
            | cls._tens_aliases.keys()
            | cls._scales.keys()
            | {
                cls._ten,
                *cls._ten_aliases,
                cls._teens_prefix,
                cls._million,
                "ሰዎስት",
                "ቢሊዮን",
                "ቢልዮን",
            }
        )

    @classmethod
    def _parse_under_1000(cls, words: list[str]) -> int | None:
        if not words:
            return 0
        if "መቶ" not in words:
            return cls._parse_under_100(words)

        hundred_index = words.index("መቶ")
        if words.count("መቶ") != 1:
            return None
        if hundred_index == 0:
            coefficient = 1
        elif hundred_index == 1:
            coefficient = cls._units.get(words[0])
            if coefficient is None or not 1 <= coefficient <= 9:
                return None
        else:
            return None

        remainder_words = words[hundred_index + 1 :]
        remainder = cls._parse_under_100(remainder_words)
        if remainder is None:
            return None
        if remainder_words and remainder == 0:
            return None
        return coefficient * 100 + remainder

    @classmethod
    def _parse_under_100(cls, words: list[str]) -> int | None:
        """Parse standard Amharic units, tens, and teens without free sums."""
        if not words:
            return 0
        if len(words) == 1:
            word = words[0]
            if word in cls._units:
                return cls._units[word]
            if word in cls._tens:
                return cls._tens[word]
            if word in cls._tens_aliases:
                return cls._tens_aliases[word]
            return 10 if word == cls._ten or word in cls._ten_aliases else None

        if len(words) == 2 and words[0] == cls._teens_prefix:
            unit = cls._units.get(words[1])
            return 10 + unit if unit is not None and 1 <= unit <= 9 else None

        if len(words) == 2:
            tens = cls._tens.get(words[0], cls._tens_aliases.get(words[0]))
            unit = cls._units.get(words[1])
            if tens is not None and unit is not None and 1 <= unit <= 9:
                return tens + unit
        return None
