"""Afrikaans numeric expressions following standard number-word formation.

References:
https://elon.io/grammar/afrikaans/numbers/cardinal
https://viva-afrikaans.org/nuus/item/1248-hoedjies-van-papier-reels-en-konvensies-vir-die-uitskryf-van-getalle
https://www.pinhok.com/cdn/kbpdf/english/afrikaans/numbers-in-afrikaans.pdf
https://elon.io/grammar/afrikaans/numbers/quantity-and-money
https://www.unicode.org/cldr/cldr-aux/charts/29/verify/numbers/af.html
https://www.education.gov.za/Portals/0/CD/National%20Curriculum%20Statements%20and%20Vocational/CAPS%20FET%20%20AFRIKAANS%20%20FISIESE%20WETENSKAP%20GR%2010-12%20%20web.pdf
https://www.education.gov.za/LinkClick.aspx?fileticket=HHeNLxOZKO0%3D&mid=10534&portalid=0&tabid=3137
https://schoolmanagementbooks.s3.af-south-1.amazonaws.com/school-books/workbooks/2022/g7-t12-numeracy-afrikaans.pdf
https://archive.gazettes.africa/archive/bw/1996/bw-government-gazette-dated-1996-10-22-no-65.pdf
https://catalogue.safaids.net/sites/default/files/publications/NagarDagra_AFewMoreDays_R.pdf

Supports cardinal integers through 999,999,999,999, decimal-comma numbers,
negative values, percentages, and explicitly marked South African rand,
Namibian dollar, and Botswana pula amounts.
Space-grouped and dot-grouped thousands are accepted. Explicit positive signs
use ``positief``. Scientific notation is read using ``maal met tien tot die
mag van`` without evaluating the exponent; unrecognized numeric forms are
preserved. Scientific percentages append ``persent`` to that reading as a
deterministic composition; currency-attached scientific percentages remain
unchanged.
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

_AFRIKAANS_UNITS = (
    "nul",
    "een",
    "twee",
    "drie",
    "vier",
    "vyf",
    "ses",
    "sewe",
    "agt",
    "nege",
)
_AFRIKAANS_TEENS = {
    10: "tien",
    11: "elf",
    12: "twaalf",
    13: "dertien",
    14: "veertien",
    15: "vyftien",
    16: "sestien",
    17: "sewentien",
    18: "agtien",
    19: "negentien",
}
_AFRIKAANS_TENS = {
    2: "twintig",
    3: "dertig",
    4: "veertig",
    5: "vyftig",
    6: "sestig",
    7: "sewentig",
    8: "tagtig",
    9: "negentig",
}


class AfrikaansDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Afrikaans numbers and South African rand amounts.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _units = _AFRIKAANS_UNITS
    _teens = {value: word for value, word in _AFRIKAANS_TEENS.items()}
    _tens = _AFRIKAANS_TENS
    _NUMBER_TEXT = (
        r"(?:\p{Nd}{1,3}(?:[ .\u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)" r"(?:,\p{Nd}{1,2})?"
    )
    _CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>BWP|ZAR|NAD|N\$|R)\s*(?P<prefix_amount>{_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_NUMBER_TEXT})\s*(?P<suffix>BWP|ZAR|NAD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _SCALED_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>BWP|ZAR|NAD|N\$|R)\s*"
        rf"(?P<prefix_amount>{_NUMBER_TEXT})\s*"
        rf"(?P<prefix_scale>duisend|miljoen|miljard)|"
        rf"(?P<suffix_amount>{_NUMBER_TEXT})\s*"
        rf"(?P<suffix_scale>duisend|miljoen|miljard)\s*"
        rf"(?P<suffix>BWP|ZAR|NAD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?P<sign>[+\-−]?)(?:(?:BWP|ZAR|NAD|N\$|R)\s*\p{{Nd}}+(?:[ .\u00a0\u202f,/:+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[ .\u00a0\u202f,/:+\-−]\p{{Nd}}+)*\s*(?:BWP|ZAR|NAD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_CURRENCY_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?(?:BWP|ZAR|NAD|N\$|R)\s*[+\-−]?\s*"
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))|"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))\s*(?:BWP|ZAR|NAD|N\$|R)"
        r")(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_EXPRESSION_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?"
        r"(?:(?:\s*[+*/×÷=]\s*|\s+[-−]\s+)"
        r"[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?)+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _MALFORMED_SIGN_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:[+\-−]\s*){2,}\p{Nd}+(?:[.,]\p{Nd}+)*"
        r"|(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:BWP|ZAR|NAD|N\$|R)\s*[+\-−]\s*"
        r"\p{Nd}+(?:[.,]\p{Nd}+)*(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = (
        BaseNumberNormalizer.scientific_currency_percent_candidate_pattern(
            r"(?:BWP|ZAR|NAD|N\$|R)"
        )
    )

    def __call__(self, text: str) -> str:
        """Convert supported integer tokens in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with integers spelled in Afrikaans.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_scaled_currency_amounts(text)
        text = self._replace_currency_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="komma",
            negative_word="negatief",
            positive_word="positief",
            percent_words=" persent",
            grouping_separators=(" ", "\u00a0", "\u202f", "."),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Afrikaans scientific notation with comma decimal marks."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Check a complete Afrikaans scientific, decimal, or currency token."""
        scientific_percent = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent is not None:
            parts = cls._scientific_components(scientific_percent.group("number"))
            return parts is not None and not (
                len(parts[1]) > 1 and parts[1].startswith("0")
            )
        if cls._parse_scaled_currency_amount(token) is not None:
            return True
        parts = cls._scientific_components(token)
        if parts is not None:
            _, integer_digits, _, _, _ = parts
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return False
            return True
        return cls._is_supported_decimal_percent(
            token
        ) or cls._is_supported_currency_amount(token)

    @classmethod
    def _replace_scientific_percentages(cls, text: str) -> str:
        """Append the Afrikaans percentage word to scientific expressions."""

        def replace(match: regex.Match[str]) -> str:
            number = match.group("number")
            parts = cls._scientific_components(number)
            if parts is None:
                return match.group()
            _, integer_digits, _, _, _ = parts
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return match.group()
            rendered = cls._render_scientific(number)
            return f"{rendered} persent"

        return cls._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation without evaluating the exponent."""
        rendered = self._render_scientific(match.group())
        return rendered if rendered is not None else match.group()

    @classmethod
    def _render_scientific(cls, token: str) -> str | None:
        """Render one validated scientific literal, or return ``None``."""
        parts = cls._scientific_components(token)
        if parts is None:
            return None
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        mantissa = integer_digits + ("," + fraction_digits if fraction_digits else "")
        normalizer = cls()
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            normalizer._spell,
            max_value=cls.max_value,
            decimal_separator=",",
            decimal_word="komma",
            negative_word="",
            percent_words="",
            grouping_separators=(" ", "\u00a0", "\u202f", "."),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        exponent = normalizer._spell(int(exponent_digits))
        if sign in {"-", "−"}:
            words = "negatief " + words
        elif sign == "+":
            words = "positief " + words
        if exponent_sign in {"-", "−"}:
            exponent = "negatief " + exponent
        elif exponent_sign == "+":
            exponent = "positief " + exponent
        return f"{words} maal met tien tot die mag van {exponent}"

    @classmethod
    def _is_supported_decimal_percent(cls, token: str) -> bool:
        """Validate one Afrikaans comma-decimal or percentage expression."""
        pattern = BaseNumberNormalizer._decimal_percent_expression_pattern(
            decimal_separators=(",",),
            grouping_separators=(" ", "\u00a0", "\u202f", "."),
            allow_positive_sign=True,
        )
        match = pattern.fullmatch(token)
        if match is None:
            return False
        integer = match.group("integer")
        if len({char for char in integer if char in " .\u00a0\u202f"}) > 1:
            return False
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(" ", "\u00a0", "\u202f", "."),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        )

    @classmethod
    def _parse_currency_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse one comma-decimal rand amount without rounding."""
        integer_text, decimal_mark, fraction_text = amount.partition(",")
        if decimal_mark and len(fraction_text) not in {1, 2}:
            return None
        if len({char for char in integer_text if char in " .\u00a0\u202f"}) > 1:
            return None
        groups = re.split(r"[ .\u00a0\u202f]", integer_text)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(digit))
                for digit in integer_text
                if digit not in " .\u00a0\u202f"
            )
            fraction = (
                "".join(str(unicodedata.decimal(digit)) for digit in fraction_text)
                if decimal_mark
                else None
            )
        except (TypeError, ValueError):
            return None
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        value = int(integer_digits)
        if value > cls.max_value:
            return None
        return value, fraction

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        """Check one explicitly marked regional currency amount."""
        match = cls._CURRENCY_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_currency_amount(amount) is not None

    @classmethod
    def _replace_currency_amounts(cls, text: str) -> str:
        """Render explicit ZAR, NAD, or BWP amounts in Afrikaans."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_currency_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = cls._parse_currency_amount(amount)
            cents = int(fraction.ljust(2, "0")) if fraction else 0
            marker = (match.group("prefix") or match.group("suffix") or "").upper()
            is_nad = marker in {"NAD", "N$"}
            is_bwp = marker == "BWP"
            parts: list[str] = []
            if is_bwp:
                major_name = "pula"
                minor_name = "thebe"
            elif is_nad:
                major_name = "Namibiese dollar"
                minor_name = "sent"
            else:
                major_name = "rand"
                minor_name = "sent"
            major_words = (
                "eenduisend" if is_nad and value == 1_000 else cls()._spell(value)
            )
            parts.append(f"{major_words} {major_name}")
            if cents:
                parts.append(f"{cls()._spell(cents)} {minor_name}")
            words = " en ".join(parts)
            if match.group("sign") in {"-", "−"}:
                words = "negatief " + words
            elif match.group("sign") == "+":
                words = "positief " + words
            return words

        return cls._CURRENCY_PATTERN.sub(replace, text)

    @classmethod
    def _parse_scaled_currency_amount(
        cls, token: str
    ) -> tuple[int, int, str, str] | None:
        """Parse an explicit regional currency amount followed by a scale."""
        match = cls._SCALED_CURRENCY_PATTERN.fullmatch(token)
        if match is None:
            return None
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        parsed = cls._parse_currency_amount(amount)
        if parsed is None:
            return None
        coefficient, fraction = parsed
        scale_word = (
            match.group("prefix_scale") or match.group("suffix_scale")
        ).lower()
        scale = {
            "duisend": 1_000,
            "miljoen": 1_000_000,
            "miljard": 1_000_000_000,
        }[scale_word]
        fraction_digits = fraction or ""
        denominator = 10 ** len(fraction_digits)
        coefficient_numerator = coefficient * denominator + (
            int(fraction_digits) if fraction_digits else 0
        )
        total_minor_units, remainder = divmod(
            coefficient_numerator * scale * 100, denominator
        )
        if remainder:
            return None
        value, cents = divmod(total_minor_units, 100)
        if value > cls.max_value:
            return None
        marker = (match.group("prefix") or match.group("suffix") or "").upper()
        return value, cents, marker, match.group("sign") or ""

    @classmethod
    def _replace_scaled_currency_amounts(cls, text: str) -> str:
        """Render supported scaled ZAR, NAD, and BWP amounts."""

        def replace(match: regex.Match[str]) -> str:
            parsed = cls._parse_scaled_currency_amount(match.group())
            if parsed is None:
                return match.group()
            value, cents, marker, sign = parsed
            if marker in {"NAD", "N$"}:
                major_name, minor_name = "Namibiese dollar", "sent"
            elif marker == "BWP":
                major_name, minor_name = "pula", "thebe"
            else:
                major_name, minor_name = "rand", "sent"
            major_words = (
                "eenduisend"
                if marker in {"NAD", "N$"} and value == 1_000
                else cls()._spell(value)
            )
            words = f"{major_words} {major_name}"
            if cents:
                words += f" en {cls()._spell(cents)} {minor_name}"
            if sign in {"-", "−"}:
                words = "negatief " + words
            elif sign == "+":
                words = "positief " + words
            return words

        return cls._SCALED_CURRENCY_PATTERN.sub(replace, text)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Keep supported numeric expressions available and shield the rest."""
        additional_pattern = regex.compile(
            rf"(?:{cls._SCALED_CURRENCY_PATTERN.pattern}|"
            rf"{cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
            rf"{cls._UNSUPPORTED_CURRENCY_SCIENTIFIC_PATTERN.pattern}|"
            rf"{cls._UNSUPPORTED_CURRENCY_PATTERN.pattern}|"
            rf"{cls._ARITHMETIC_EXPRESSION_PATTERN.pattern}|"
            rf"{cls._MALFORMED_SIGN_PATTERN.pattern})",
            flags=cls._UNSUPPORTED_CURRENCY_SCIENTIFIC_PATTERN.flags
            | cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags
            | cls._UNSUPPORTED_CURRENCY_PATTERN.flags
            | cls._ARITHMETIC_EXPRESSION_PATTERN.flags
            | cls._MALFORMED_SIGN_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return self._teens[value]
        tens, units = divmod(value, 10)
        if not units:
            return self._tens[tens]
        return f"{self._units[units]}-en-{self._tens[tens]}"

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        parts: list[str] = []
        if hundreds:
            parts.extend(
                ("honderd",) if hundreds == 1 else (self._units[hundreds], "honderd")
            )
        if remainder:
            parts.append(self._under_hundred(remainder))
        return " ".join(parts)

    def _spell(self, value: int) -> str:
        if value == 0:
            return "nul"
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = (
                "duisend"
                if thousands == 1
                else self._under_thousand(thousands) + " duisend"
            )
        elif value < 1_000_000_000:
            millions, remainder = divmod(value, 1_000_000)
            prefix = self._under_thousand(millions) + " miljoen"
        else:
            milliards, remainder = divmod(value, 1_000_000_000)
            prefix = self._under_thousand(milliards) + " miljard"
        return prefix if not remainder else prefix + " " + self._spell(remainder)


class AfrikaansWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert Afrikaans cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
    """

    digits_to_words_normalizer_class = AfrikaansDigitsToWordsNumberNormalizer
    max_value = AfrikaansDigitsToWordsNumberNormalizer.max_value
    _UNIT_VALUES = {word: value for value, word in enumerate(_AFRIKAANS_UNITS)}
    # VivA notes the standard spelling variants ``ag``/``agt`` for eight.
    # Keep ``ag`` out of ambiguous standalone contexts below.
    _UNIT_VALUES["ag"] = 8
    _TEEN_VALUES = {word: value for value, word in _AFRIKAANS_TEENS.items()}
    _TENS_VALUES = {word: value * 10 for value, word in _AFRIKAANS_TENS.items()}
    _NUMBER_WORDS = (
        set(_UNIT_VALUES)
        | set(_TEEN_VALUES)
        | set(_TENS_VALUES)
        | {"en", "honderd", "duisend", "miljoen", "miljard", "n"}
    )
    _unsupported_number_prefix_words = frozenset(
        {"minus", "negatief", "plus", "r", "tweeduisend"}
    )
    _unsupported_number_context_words = frozenset(
        {
            "komma",
            "punt",
            "persent",
            "persentasie",
            "rand",
            "sent",
            "derde",
            "derdes",
            "halwe",
            "helfte",
            "halwes",
            "kwart",
            "kwarte",
            "eerste",
            "tweede",
            "derde",
            "vierde",
            "vyfde",
            "sesde",
            "sewende",
            "agste",
            "agtste",
            "negende",
            "tiende",
            "honderdste",
            "duisendste",
            "miljoenste",
            "miljardste",
            "uur",
            "ure",
            "minuut",
            "minute",
            "sekonde",
            "sekondes",
            "januarie",
            "februarie",
            "maart",
            "april",
            "mei",
            "junie",
            "julie",
            "augustus",
            "september",
            "oktober",
            "november",
            "desember",
        }
    )

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if (
            start + 2 < len(words)
            and words[start + 1] == "en"
            and words[start + 2] in cls._TENS_VALUES
        ):
            unit = cls._UNIT_VALUES.get(word)
            if unit is not None and 1 <= unit <= 9:
                return unit + cls._TENS_VALUES[words[start + 2]], start + 3
            return None
        if word in cls._UNIT_VALUES:
            return cls._UNIT_VALUES[word], start + 1
        if word in cls._TEEN_VALUES:
            return cls._TEEN_VALUES[word], start + 1
        if word in cls._TENS_VALUES:
            return cls._TENS_VALUES[word], start + 1
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] == "honderd":
            value, end = 100, start + 1
        elif start + 1 < len(words) and words[start + 1] == "honderd":
            coefficient = cls._UNIT_VALUES.get(words[start])
            if coefficient is None or coefficient < 1:
                return None
            value, end = coefficient * 100, start + 2
        else:
            return cls._parse_under_hundred(words, start)
        if end < len(words):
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
        if start >= len(words):
            return None
        if words[start] == "duisend":
            value, end = 1000, start + 1
            remainder = cls._parse_under_thousand(words, end)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                value += remainder[0]
                end = remainder[1]
            return value, end
        elif (
            words[start] == "n"
            and start + 1 < len(words)
            and words[start + 1] == "miljoen"
        ):
            coefficient, end = 1, start + 1
        else:
            group = cls._parse_under_thousand(words, start)
            if group is None:
                return None
            coefficient, end = group

        if end < len(words) and words[end] == "duisend":
            if coefficient == 0:
                return None
            value = coefficient * 1000
            end += 1
            remainder = cls._parse_under_thousand(words, end)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                value += remainder[0]
                end = remainder[1]
            return value, end
        if end < len(words) and words[end] == "miljoen":
            if coefficient == 0:
                return None
            value = coefficient * 1_000_000
            end += 1
            remainder = cls._parse_number_words(words, end)
            if remainder is not None:
                if remainder[0] == 0 or remainder[0] >= 1_000_000:
                    return None
                value += remainder[0]
                end = remainder[1]
            return (value, end) if value <= cls.max_value else None
        if end < len(words) and words[end] == "miljard":
            if coefficient == 0:
                return None
            value = coefficient * 1_000_000_000
            end += 1
            remainder = cls._parse_number_words(words, end)
            if remainder is not None:
                if remainder[0] == 0 or remainder[0] >= 1_000_000_000:
                    return None
                value += remainder[0]
                end = remainder[1]
            return (value, end) if value <= cls.max_value else None
        return coefficient, end

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word != "en" and cls._is_number_word(word)

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        if end == start + 1 and words[start] == "ag":
            return False
        return super()._accept_number_span_in_text(text, matches, words, start, end)

    @classmethod
    def _is_joinable_gap(cls, gap: str) -> bool:
        if cls._contains_sentence_boundary(gap):
            return False
        return bool(gap) and (gap.isspace() or gap == "-")

    @classmethod
    def _is_valid_number_span(cls, text, matches, start: int, end: int) -> bool:
        for index in range(start, end):
            if matches[index].group().lower() != "en":
                continue
            if index == start or index + 1 >= end:
                return False
            left = text[matches[index - 1].end() : matches[index].start()]
            right = text[matches[index].end() : matches[index + 1].start()]
            hyphenated = left == "-" and right == "-"
            separated = left.isspace() and right.isspace()
            if not (hyphenated or separated):
                return False
        if matches[start].group().lower() == "n":
            return (
                matches[start].start() > 0 and text[matches[start].start() - 1] in "'’"
            )
        return True

    @classmethod
    def _replacement_offsets(
        cls, text, matches, start: int, end: int
    ) -> tuple[int, int]:
        offsets = super()._replacement_offsets(text, matches, start, end)
        if matches[start].group().lower() == "n" and offsets[0] > 0:
            return offsets[0] - 1, offsets[1]
        return offsets
