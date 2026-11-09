"""Modern Persian cardinal integers in Persian script.

References:
https://persianlanguageonline.com/numbers/
https://www.dastur.info/persian-grammar/6-numerals/6%E2%80%A21-counting-numerals/6%E2%80%A21%E2%80%A21-cardinal-numerals/
https://www.rahbin.in/download/%D9%81%DB%8C%D8%B2%DB%8C%DA%A9%20%D9%BE%D8%A7%DB%8C%D9%87%20%D8%AF%D9%87%D9%85%20%D8%B1%D8%B4%D8%AA%D9%87%20%D8%B1%DB%8C%D8%A7%D8%B6%DB%8C%20%D9%81%DB%8C%D8%B2%DB%8C%DA%A9.pdf

Supports cardinal integers from zero through one trillion, signed decimal
numbers, percentages, and scientific notation. Explicit IRR, Iranian rial,
toman, and AFN amounts support exact decimal readings. AFN decimals are read
digitwise and retain the explicit afghani currency name; they are not converted
to pul because current circulating pul use is not established here. Currency
is never inferred from Persian text or locale. The
normalizer uses standard Iranian Persian written forms and does not infer Dari
variants. Scientific notation uses ``ضرب در ده به توان`` and preserves the
written exponent rather than evaluating it.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class PersianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Iranian Persian numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 1_000_000_000_000
    _amount = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    _currency_pattern = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>IRR|AFN)\s*(?P<prefix_amount>{_amount})|"
        rf"(?P<suffix_amount>{_amount})\s*"
        rf"(?P<suffix>IRR|AFN|ریال(?:\s+ایران)?|تومان))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )
    _unsupported_local_currency_pattern = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"[+\-−]?(?:{_amount}\s*(?:ریال(?:\s+ایران)?|تومان)|"
        rf"(?:IRR|AFN)\s*{_amount})(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )
    _unsupported_currency_scientific_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:IRR\s*[+\-−]?\s*|[+\-−]?)"
        r"(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        r"\s*(?:IRR|ریال(?:\s+ایران)?|تومان)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _currency_scientific_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"(?P<prefix_sign_before>[+\-−]?)(?P<prefix_code>IRR|AFN)\s*"
        r"(?P<prefix_sign_after>[+\-−]?)\s*"
        r"(?P<prefix_scientific>(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))|"
        r"(?P<suffix_scientific>[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))\s*"
        r"(?P<suffix_code>IRR|AFN|ریال(?:\s+ایران)?|تومان))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ones = ("صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")
    _teens = (
        "ده",
        "یازده",
        "دوازده",
        "سیزده",
        "چهارده",
        "پانزده",
        "شانزده",
        "هفده",
        "هجده",
        "نوزده",
    )
    _tens = ("", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود")
    _hundreds = (
        "",
        "صد",
        "دویست",
        "سیصد",
        "چهارصد",
        "پانصد",
        "ششصد",
        "هفتصد",
        "هشتصد",
        "نهصد",
    )
    _scales = ("", "هزار", "میلیون", "میلیارد", "تریلیون")

    def __call__(self, text: str) -> str:
        """Convert supported numbers, percentages, and identified IRR amounts.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported Iranian Persian numeric expressions.
        """
        text = text.translate(str.maketrans({"٪": "%", "٫": ".", "٬": ","}))
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_currency_scientific(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_currency_amounts(text)
        text = self._replace_positive_expressions(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="ممیز",
            negative_word="منفی",
            positive_word="مثبت",
            percent_words=" درصد",
            grouping_separators=(",",),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _numeric_expression_supported(cls, token: str) -> bool:
        if cls._currency_scientific_components(token) is not None:
            return True
        currency = cls._currency_pattern.fullmatch(token)
        if currency is not None:
            amount = currency.group("prefix_amount") or currency.group("suffix_amount")
            code = currency.group("prefix") or currency.group("suffix")
            # AFN has two ISO minor-unit digits. Read supported fractions as
            # exact decimals without inventing a Persian pul construction.
            if code.upper() == "AFN" and "." in amount:
                if len(amount.partition(".")[2]) > 2:
                    return False
            return cls._is_supported_decimal_percent(amount)
        if cls._is_supported_decimal_percent(token):
            return True
        if token.startswith("+") and cls._is_supported_decimal_percent(token[1:]):
            return True
        parts = cls._scientific_components(token)
        if parts is None:
            return False
        _, integer_digits, _, _, _ = parts
        return not (len(integer_digits) > 1 and integer_digits.startswith("0"))

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse scientific notation with Persian period-decimal syntax."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Speak the mantissa and signed power without evaluating the value."""
        rendered = self._render_scientific(match.group())
        return rendered if rendered is not None else match.group()

    def _render_scientific(self, token: str) -> str | None:
        """Render one Persian scientific literal, or return ``None`` if invalid."""
        parts = self._scientific_components(token)
        if parts is None:
            return None
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        mantissa = self._spell(int(integer_digits or "0"))
        if fraction_digits:
            mantissa += " ممیز " + " ".join(
                self._ones[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "منفی " + mantissa
        elif sign == "+":
            mantissa = "مثبت " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "منفی " + exponent
        elif exponent_sign == "+":
            exponent = "مثبت " + exponent
        return f"{mantissa} ضرب در ده به توان {exponent}"

    @classmethod
    def _currency_scientific_components(cls, token: str):
        """Validate an explicitly currency-marked Persian scientific literal."""
        match = cls._currency_scientific_pattern.fullmatch(token)
        if match is None:
            return None
        prefix_code = match.group("prefix_code")
        if prefix_code:
            sign_before = match.group("prefix_sign_before") or ""
            sign_after = match.group("prefix_sign_after") or ""
            if sign_before and sign_after:
                return None
            scientific = match.group("prefix_scientific")
            sign = sign_before or sign_after
            if sign:
                scientific = sign + scientific
            code = prefix_code.upper()
            unit = "ریال" if code == "IRR" else "افغانی افغانستان"
        else:
            scientific = match.group("suffix_scientific")
            code = match.group("suffix_code")
            if code.upper() == "IRR":
                unit = "ریال"
            elif code.upper() == "AFN":
                unit = "افغانی افغانستان"
            else:
                unit = code
        parts = cls._scientific_components(scientific)
        if parts is None:
            return None
        _, integer_digits, _, _, _ = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        return scientific, unit

    def _replace_currency_scientific(self, text: str) -> str:
        """Render supported scientific expressions with explicit currency units."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._currency_scientific_components(match.group())
            if parsed is None:
                return match.group()
            scientific, unit = parsed
            words = self._render_scientific(scientific)
            return f"{words} {unit}" if words is not None else match.group()

        return self._currency_scientific_pattern.sub(replace, text)

    @classmethod
    def _is_supported_decimal_percent(cls, token: str) -> bool:
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _replace_positive_expressions(cls, text: str) -> str:
        """Render explicit positive Persian cardinal, decimal, and percent forms."""
        pattern = regex.compile(
            r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−\p{Sc}\p{Sm}])"
            r"\+(?P<number>\p{Nd}+(?:,\p{Nd}{3})*(?:\.\p{Nd}+)?)"
            r"(?P<percent>[ \u00a0\u202f]*%)?"
            r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−\p{Sc}\p{Sm}]|[.,]\p{Nd})"
        )

        def replace(match: regex.Match[str]) -> str:
            number = match.group("number")
            percent = match.group("percent") or ""
            if not cls._is_supported_decimal_percent(number + percent.strip()):
                return match.group()
            rendered = BaseNumberNormalizer._replace_decimal_percent_expressions(
                number + percent,
                cls()._spell,
                max_value=cls.max_value,
                decimal_separator=".",
                decimal_word="ممیز",
                negative_word="منفی",
                positive_word="مثبت",
                percent_words=" درصد",
                grouping_separators=(",",),
                fractional_reading="digits",
                ambiguous_three_digit_fraction=False,
            )
            return "مثبت " + rendered

        return pattern.sub(replace, text)

    @classmethod
    def _replace_currency_amounts(cls, text: str) -> str:
        """Expand amounts marked with IRR or unambiguous Iranian unit names."""

        def replace(match: regex.Match[str]) -> str:
            sign = match.group("sign") or ""
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            if not cls._is_supported_decimal_percent(amount):
                return match.group()
            words = BaseNumberNormalizer._replace_decimal_percent_expressions(
                (sign if sign != "+" else "") + amount,
                cls()._spell,
                max_value=cls.max_value,
                decimal_separator=".",
                decimal_word="ممیز",
                negative_word="منفی",
                positive_word="مثبت",
                percent_words=" درصد",
                grouping_separators=(",",),
                fractional_reading="digits",
                ambiguous_three_digit_fraction=False,
            )
            unit = match.group("suffix") or match.group("prefix") or "ریال"
            if unit.upper() == "IRR":
                unit = "ریال"
            elif unit.upper() == "AFN":
                unit = "افغانی افغانستان"
            if sign == "+":
                words = "مثبت " + words
            return f"{words} {unit}"

        return cls._currency_pattern.sub(replace, text)

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Keep unsupported expressions intact while allowing supported forms."""
        text = text.translate(str.maketrans({"٪": "%", "٫": ".", "٬": ","}))
        additional_pattern = regex.compile(
            rf"(?:{self._unsupported_local_currency_pattern.pattern}|"
            rf"{self._unsupported_currency_scientific_pattern.pattern})",
            flags=self._unsupported_local_currency_pattern.flags
            | self._unsupported_currency_scientific_pattern.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._numeric_expression_supported,
            additional_pattern=regex.compile(
                rf"(?:{additional_pattern.pattern}|"
                rf"{self._currency_scientific_pattern.pattern})",
                flags=additional_pattern.flags
                | self._currency_scientific_pattern.flags,
            ),
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._ones[value]
        if value < 20:
            return self._teens[value - 10]
        tens, ones = divmod(value, 10)
        return (
            self._tens[tens] if not ones else f"{self._tens[tens]} و {self._ones[ones]}"
        )

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        hundreds, remainder = divmod(value, 100)
        prefix = self._hundreds[hundreds]
        return (
            prefix if not remainder else f"{prefix} و {self._under_hundred(remainder)}"
        )

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._ones[0]
        groups = []
        while value:
            groups.append(value % 1000)
            value //= 1000
        parts = []
        for index in range(len(groups) - 1, -1, -1):
            group = groups[index]
            if not group:
                continue
            if index:
                scale = self._scales[index]
                number_words = "یک" if group == 1 else self._under_thousand(group)
                if index == 1 and group == 1:
                    parts.append(scale)
                else:
                    parts.append(f"{number_words} {scale}")
            else:
                parts.append(self._under_thousand(group))
        return " و ".join(parts)


class PersianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Modern Iranian Persian cardinal words and conjunctions.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word class for API metadata.
        max_value: Largest cardinal integer accepted by the parser.
    """

    digits_to_words_normalizer_class = PersianDigitsToWordsNumberNormalizer
    max_value = PersianDigitsToWordsNumberNormalizer.max_value

    _ones = {
        "یک": 1,
        "دو": 2,
        "سه": 3,
        "چار": 4,
        "چهار": 4,
        "پنج": 5,
        "شش": 6,
        "هفت": 7,
        "هشت": 8,
        "نه": 9,
    }
    _teens = {
        "ده": 10,
        "یازده": 11,
        "دوازده": 12,
        "سیزده": 13,
        "چهارده": 14,
        "چارده": 14,
        "پانزده": 15,
        "پنزده": 15,
        "شانزده": 16,
        "هفده": 17,
        "هجده": 18,
        "هیچده": 18,
        "هژده": 18,
        "هشده": 18,
        "نوزده": 19,
        "نوازده": 19,
    }
    _tens = {
        "بیست": 20,
        "سی": 30,
        "چهل": 40,
        "چل": 40,
        "پنجاه": 50,
        "پنجه": 50,
        "شصت": 60,
        "شست": 60,
        "هفتاد": 70,
        "هشتاد": 80,
        "نود": 90,
    }
    _hundreds = {
        "صد": 100,
        "سد": 100,
        "دویست": 200,
        "سیصد": 300,
        "سیسد": 300,
        "تیرست": 300,
        "چهارصد": 400,
        "پانصد": 500,
        "پانسد": 500,
        "ششصد": 600,
        "هفتصد": 700,
        "هشتصد": 800,
        "نهصد": 900,
    }
    _scales = {
        "هزار": 1_000,
        "میلیون": 1_000_000,
        "میلیارد": 1_000_000_000,
        "تریلیون": 1_000_000_000_000,
    }
    _unsupported_context = {
        "دلار",
        "یورو",
        "پوند",
        "ریال",
        "تومان",
        "دینار",
        "درهم",
        "روبل",
        "لیر",
        "سنت",
        "درصد",
        "سال",
        "ساله",
        "ماه",
        "روز",
        "هفته",
        "ساعت",
        "دقیقه",
        "ثانیه",
        "متر",
        "کیلومتر",
        "کیلوگرم",
        "گرم",
        "ممیز",
        "منفی",
        "مثبت",
        "منهای",
        "نیم",
        "ربع",
        "سوم",
        "چهارم",
        "پنجم",
        "ششم",
        "اول",
        "دوم",
        "فروردین",
        "اردیبهشت",
        "خرداد",
        "تیر",
        "مرداد",
        "شهریور",
        "مهر",
        "آبان",
        "آذر",
        "دی",
        "بهمن",
        "اسفند",
        # Dastur.info §6.4 describes Persian ordinal formation with -om/-omin;
        # in compounds the suffix is attached to the final cardinal component.
        # These are context guards only: ordinal conversion is unsupported.
        # https://www.dastur.info/persian-grammar/6-numerals/6%E2%80%A24-ordinal-numerals/
        "یکم",
        "یکمین",
        "اولین",
        "نخست",
        "نخستین",
        "دومین",
        "سومین",
        "چهارمین",
        "پنجمین",
        "ششمین",
        "هفتم",
        "هفتمین",
        "هشتم",
        "هشتمین",
        "نهم",
        "نهمین",
        "دهم",
        "دهمین",
        "یازدهم",
        "یازدهمین",
        "دوازدهم",
        "دوازدهمین",
        "سیزدهم",
        "سیزدهمین",
        "چهاردهم",
        "چهاردهمین",
        "پانزدهم",
        "پانزدهمین",
        "شانزدهم",
        "شانزدهمین",
        "هفدهم",
        "هفدهمین",
        "هجدهم",
        "هجدهمین",
        "نوزدهم",
        "نوزدهمین",
        "بیستم",
        "بیستمین",
        "سی‌ام",
        "سی‌امین",
        "چهلم",
        "چهلمین",
        "پنجاهم",
        "پنجاهمین",
        "شصتم",
        "شصتمین",
        "هفتادم",
        "هفتادمین",
        "هشتادم",
        "هشتادمین",
        "نودم",
        "نودمین",
        "صدم",
        "صدمین",
        "هزارم",
        "هزارمین",
        "میلیونم",
        "میلیونمین",
        "میلیاردم",
        "میلیاردمین",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a Persian token can participate in a cardinal."""
        return (
            word == "صفر"
            or word in cls._ones
            or word in cls._teens
            or word in cls._tens
            or word in cls._hundreds
            or word in cls._scales
        )

    @classmethod
    def _is_number_linker(cls, word: str) -> bool:
        return word == "و"

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Preserve ambiguous ``یک`` and standalone ``سد`` outside numerals."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        # Dastur lists ``یک سد`` as a numeral phrase for 100, but the same
        # words naturally mean ``a dam``. Dehkhoda explains that the modern
        # cardinal spelling uses ``صد`` specifically to distinguish it from
        # ``سد`` meaning a barrier/dam. Preserve this two-token ambiguity; a
        # larger number construction such as ``سد هزار`` remains parseable.
        if end == start + 2 and words[start] in cls._ones and words[end - 1] == "سد":
            return False
        # ``سد`` is a sourced spelling of the cardinal ``صد`` (100), but it
        # is also the ordinary noun meaning “dam”. A bare occurrence is too
        # ambiguous to rewrite safely.
        if end == start + 1 and words[start] == "سد":
            return False
        if end != start + 1 or words[start] != "یک":
            return True

        def numeric_word(index: int) -> str:
            if index < 0 or index >= len(matches):
                return ""
            return cls._normalize_word(matches[index].group())

        def same_sentence_gap(left: int, right: int) -> str:
            gap = text[matches[left].end() : matches[right].start()]
            if cls._contains_sentence_boundary(gap):
                return ""
            return gap

        def has_list_comma(gap: str) -> bool:
            return "," in gap or "،" in gap

        next_word = numeric_word(end)
        if next_word and cls._is_number_word(next_word):
            if has_list_comma(same_sentence_gap(start, end)):
                return True
        if (
            end + 1 < len(matches)
            and next_word == "و"
            and cls._is_number_word(numeric_word(end + 1))
            and same_sentence_gap(start, end)
            and same_sentence_gap(end, end + 1)
        ):
            return True

        previous_word = numeric_word(start - 1)
        following_gap = (
            text[matches[start].end() : matches[start + 1].start()]
            if start + 1 < len(matches)
            else ""
        )
        is_final_list_item = start + 1 == len(
            matches
        ) or cls._contains_sentence_boundary(following_gap)
        if previous_word and cls._is_number_word(previous_word):
            if (
                has_list_comma(same_sentence_gap(start - 1, start))
                and is_final_list_item
            ):
                return True
        return (
            start > 1
            and numeric_word(start - 1) == "و"
            and cls._is_number_word(numeric_word(start - 2))
            and same_sentence_gap(start - 2, start - 1)
            and same_sentence_gap(start - 1, start)
            and is_final_list_item
        )

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse a Persian unit, teen, or tens-and-unit phrase.

        Args:
            words: Normalized Persian word tokens.
            start: Index of the first candidate token.

        Returns:
            The value and exclusive end index, or ``None`` if no phrase starts
            at ``start``.
        """
        if start >= len(words):
            return None
        word = words[start]
        if word == "صفر":
            return 0, start + 1
        if word in cls._ones:
            return cls._ones[word], start + 1
        # Explicit additive alternatives such as ``ده و دو`` for twelve.
        # This must precede the direct-ten match below.
        if (
            word == "ده"
            and start + 2 < len(words)
            and words[start + 1] == "و"
            and words[start + 2] in cls._ones
        ):
            return 10 + cls._ones[words[start + 2]], start + 3
        if word in cls._teens:
            return cls._teens[word], start + 1
        if word in cls._tens:
            value = cls._tens[word]
            if (
                start + 2 < len(words)
                and words[start + 1] == "و"
                and words[start + 2] in cls._ones
            ):
                return value + cls._ones[words[start + 2]], start + 3
            return value, start + 1
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one Persian cardinal group below one thousand.

        Args:
            words: Normalized tokens in the current phrase.
            start: Index of the first candidate token.

        Returns:
            The value and exclusive end index, or ``None`` if no valid group
            starts at ``start``.
        """
        if start >= len(words):
            return None
        word = words[start]
        if word in cls._hundreds:
            value, end = cls._hundreds[word], start + 1
        elif (
            word in cls._ones
            and start + 1 < len(words)
            and words[start + 1] in {"صد", "سد"}
        ):
            value, end = cls._ones[word] * 100, start + 2
        else:
            return cls._parse_under_hundred(words, start)

        if end < len(words) and words[end] == "و":
            remainder = cls._parse_under_hundred(words, end + 1)
            if remainder is None or remainder[0] == 0:
                return None
            return value + remainder[0], remainder[1]
        return value, end

    @classmethod
    def _is_valid_number_span(
        cls,
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
    ) -> bool:
        """Preserve cardinals inside dates, amounts, and other unsupported forms.

        Args:
            text: Original input text.
            matches: Word-token matches with source offsets.
            start: First token in the candidate expression.
            end: Exclusive token index after the candidate expression.

        Returns:
            Whether the original span is safe to normalize as a cardinal.
        """
        prefix = text[: matches[start].start()]
        suffix = text[matches[end - 1].end() :]
        if re.search(r"[$€£¥₹]\s*$", prefix) or re.match(r"\s*%", suffix):
            return False
        if any(
            not text[matches[index - 1].end() : matches[index].start()].isspace()
            for index in range(start + 1, end)
        ):
            return False
        context = []
        for index in range(max(0, start - 4), min(len(matches), end + 4)):
            if not (
                (
                    index < start
                    and cls._tokens_share_sentence(text, matches, index, start)
                )
                or (
                    index >= end
                    and cls._tokens_share_sentence(text, matches, end - 1, index)
                )
            ):
                continue
            word = cls._normalize_word(matches[index].group())
            context.append(word)
            # Persian often attaches the conjunction و to the following word;
            # expose its ordinal component to the same conservative guard.
            if word.startswith("و"):
                context.append(word[1:])
        return not any(word in cls._unsupported_context for word in context)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse a Persian cardinal expression with descending scale groups.

        Args:
            words: Normalized tokens in the current punctuation-bounded span.
            start: Index of the first candidate number word.

        Returns:
            The integer and exclusive end index, or ``None`` for invalid or
            ambiguous input.
        """
        index = start
        total = 0
        previous_scale = cls.max_value + 1
        saw_scale = False
        while index < len(words):
            if words[index] == "هزار":
                if saw_scale and previous_scale == cls._scales["هزار"]:
                    # Dastur records ``هزار هزار`` and ``سد هزار هزار`` as
                    # additive large-cardinal constructions (thousand ×
                    # thousand), so this repeated scale is multiplicative.
                    total *= cls._scales["هزار"]
                    previous_scale = 1_000_000
                    index += 1
                    continue
                group, scale, scale_end = 1, cls._scales["هزار"], index + 1
            else:
                parsed = cls._parse_under_thousand(words, index)
                if parsed is None:
                    break
                group, scale_end = parsed
                if scale_end < len(words) and words[scale_end] in cls._scales:
                    scale = cls._scales[words[scale_end]]
                    scale_end += 1
                else:
                    scale = None

            if scale is not None:
                if group == 0 or scale >= previous_scale:
                    return None
                total += group * scale
                previous_scale = scale
                saw_scale = True
                index = scale_end
                if index < len(words) and words[index] == "و":
                    next_index = index + 1
                    next_group = (
                        cls._parse_under_thousand(words, next_index)
                        if next_index < len(words)
                        else None
                    )
                    next_scale_index = next_group[1] if next_group else next_index
                    next_scale = (
                        cls._scales.get(words[next_scale_index])
                        if next_scale_index < len(words)
                        else None
                    )
                    if next_scale is not None and next_scale >= previous_scale:
                        # This is a conjunction between independent number
                        # expressions, not a valid descending-scale numeral.
                        break
                    if next_group is None and not (
                        next_index < len(words) and words[next_index] == "هزار"
                    ):
                        break
                    index = next_index
                elif index < len(words) and words[index] == "هزار" and scale == 1_000:
                    # Repeated ``هزار`` compounds 1,000 × 1,000 in sourced
                    # expressions such as ``سد هزار هزار``.
                    continue
                elif index < len(words) and cls._is_number_word(words[index]):
                    # Adjacent number groups without the required Persian
                    # conjunction are malformed; avoid partially consuming.
                    return None
                continue

            if saw_scale:
                if group == 0 or group >= previous_scale:
                    return None
                total += group
                index = scale_end
            else:
                total += group
                index = scale_end
            break

        if index == start or total > cls.max_value:
            return None
        return total, index
