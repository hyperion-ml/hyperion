"""Sinhala cardinal normalization using contemporary standard forms.

The lexical forms follow the current ``sinhala-numwords`` examples; the
independently published Omniglot table is used only for explicitly listed
alternatives. Digitwise decimals, negative values, percentages, scientific
notation, and explicitly marked Sri Lankan rupees are also supported. Ordinals,
dates, and times remain outside the converter's scope. Digit-to-words
supports the billion scale through 999,999,999,999; word-to-digits remains
limited to its independently validated range.

Scientific notation references:
https://e-thaksalawa.moe.gov.lk/lcms/pluginfile.php/43424/mod_resource/content/2/EG9_Mat_tim.pdf
https://apegananpanthiya.lk/lessons/grade-11/indices-and-logarithms-2.html
"""

import re
from collections.abc import Callable

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_SINHALA_ONES = {
    "බිංදුව": 0,
    "එක": 1,
    "දෙක": 2,
    "තුන": 3,
    "හතර": 4,
    "පහ": 5,
    "හය": 6,
    "හත": 7,
    "අට": 8,
    "නවය": 9,
    "නමය": 9,
}
_SINHALA_TEENS = {
    "එකොළහ": 11,
    "දොළහ": 12,
    "දහතුන": 13,
    "දහහතර": 14,
    "දාහතර": 14,
    "පහළොව": 15,
    "දහසය": 16,
    "දාසය": 16,
    "දහහත": 17,
    "දාහත": 17,
    "දහඅට": 18,
    "දහනවය": 19,
    "දහනමය": 19,
}
_SINHALA_TENS = {
    "දහය": 10,
    "විස්ස": 20,
    "තිහ": 30,
    "හතළිහ": 40,
    "හතලිහ": 40,
    "පනහ": 50,
    "හැට": 60,
    "හැත්තෑව": 70,
    "අසූව": 80,
    "අනූව": 90,
}
_SINHALA_TENS_PREFIXES = {
    "විසි": 20,
    "තිස්": 30,
    "හතළිස්": 40,
    "හතලිස්": 40,
    "පනස්": 50,
    "හැට": 60,
    "හැත්තෑ": 70,
    "හැත්තැ": 70,
    "හැත්ත": 70,
    "අසූ": 80,
    "අනූ": 90,
    "දහ": 10,
}
_SINHALA_COMBINING_ONES = {
    "එක්": 1,
    "දෙ": 2,
    "තුන්": 3,
    "හාර": 4,
    "පන්": 5,
    "හය": 6,
    "හත්": 7,
    "අට": 8,
    "නව": 9,
    "දස": 10,
}
_SINHALA_COMBINING_TEENS = {
    "එකොළොස්": 11,
    "දොළොස්": 12,
    "දහතුන්": 13,
    "දාහතර": 14,
    "පහළොස්": 15,
    "පාළොස්": 15,
    "දාසය": 16,
    "දාහත්": 17,
    "දහඅට": 18,
    "දහනව": 19,
}
_SINHALA_HUNDREDS = {
    "සියය": 100,
    "සිය": 100,
    "එකසිය": 100,
    "එකසීය": 100,
    "දෙසිය": 200,
    "තුන්සිය": 300,
    "හාරසිය": 400,
    "පන්සිය": 500,
    "හයසිය": 600,
    "හත්සිය": 700,
    "අටසිය": 800,
    "නවසිය": 900,
    "සීය": 100,
    "දෙසීය": 200,
    "තුන්සීය": 300,
    "හරසීය": 400,
    "හාරසීය": 400,
    "පන්සීය": 500,
    "හයසීය": 600,
    "හත්සීය": 700,
    "අටසීය": 800,
    "නවසීය": 900,
    "නමසීය": 900,
}
_SINHALA_SEPARATED_HUNDREDS = {
    "තුන්": 300,
    "හාර": 400,
    "පන්": 500,
    "හය": 600,
    "හත්": 700,
    "අට": 800,
    "නම": 900,
}
_SINHALA_SCALE_VALUES = {
    "දහස්": 1_000,
    "දාස්": 1_000,
    "දාහ": 1_000,
    "ලක්ෂ": 100_000,
    "ලක්ෂය": 100_000,
    "කෝටි": 10_000_000,
    "කෝටිය": 10_000_000,
}
_SINHALA_COMBINING_ONES_BY_VALUE = {
    value: word for word, value in _SINHALA_COMBINING_ONES.items()
}
_SINHALA_COMBINING_TEENS_BY_VALUE = {
    value: word for word, value in _SINHALA_COMBINING_TEENS.items()
}
_SINHALA_TENS_PREFIXES_BY_VALUE = {
    value: word for word, value in _SINHALA_TENS_PREFIXES.items()
}
_SINHALA_FUSED_SCALE_VALUES = {
    "එකදාහ": 1_000,
    "දෙදහස්": 2_000,
    "දෙදාස්": 2_000,
    "දෙදාහ": 2_000,
    "තුන්දාහ": 3_000,
    "හරදාහ": 4_000,
    "හාරදාහ": 4_000,
    "පන්දාහ": 5_000,
    "හයදාහ": 6_000,
    "හත්දාහ": 7_000,
    "අටදාහ": 8_000,
    "නවදාහ": 9_000,
    "නමදාහ": 9_000,
    "දහදාහ": 10_000,
    "එකොළොස්දාහ": 11_000,
    "දොළොස්දාහ": 12_000,
    "දහතුන්දාහ": 13_000,
    "දහතරදාහ": 14_000,
    "පහළොස්දාහ": 15_000,
    "දසයදාහ": 16_000,
    "දහත්දාහ": 17_000,
    "දහඅටදාහ": 18_000,
    "දහනවදාහ": 19_000,
    "දහනමදාහ": 19_000,
    "විසිදාහ": 20_000,
    "තිස්දාහ": 30_000,
    "හතලිස්දාහ": 40_000,
    "පනස්දාහ": 50_000,
    "හැටදාහ": 60_000,
    "හැත්තදාහ": 70_000,
    "අසූදාහ": 80_000,
    "අනූදාහ": 90_000,
    "දෙලක්ෂ": 200_000,
    # Omniglot lists one million as the fused ``දසලක්‍ෂය`` form.  The
    # underlying phrasebook also attests the separated ``දස ලක්ෂය`` form.
    "දසලක්ෂය": 1_000_000,
    "දෙකෝටි": 20_000_000,
}
_SINHALA_ALTERNATIVE_PHRASES = {
    ("මිලියනය",): 1_000_000,
    ("මිලියන", "දෙක"): 2_000_000,
    ("මිලියන", "දහය"): 10_000_000,
    ("මිලියන", "එකොළහ"): 11_000_000,
    ("බිලියනය",): 1_000_000_000,
    ("බිලියනයක්",): 1_000_000_000,
    ("බිලියන", "දෙක"): 2_000_000_000,
}
_SINHALA_UNSUPPORTED_CONTEXT_WORDS = {
    "රුපියල්",
    "ශත",
    "ඍණ",
    "දශම",
    "වෙනි",
    "වැනි",
    "සියයට",
    "ප්‍රතිශත",
    "ප්‍රතිශතයක්",
    "අඩක්",
    "බාගයක්",
    "කාලක්",
    "පෙරවරු",
    "පස්වරු",
    "ජනවාරි",
    "පෙබරවාරි",
    "මාර්තු",
    "අප්‍රේල්",
    "මැයි",
    "ජූනි",
    "ජූලි",
    "අගෝස්තු",
    "සැප්තැම්බර්",
    "ඔක්තෝබර්",
    "නොවැම්බර්",
    "දෙසැම්බර්",
}


class SinhalaDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Sinhala cardinals and supported numeric expressions.

    Attributes:
        max_value: Largest supported nonnegative cardinal integer.
    """

    max_value = 999_999_999_999
    _number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d))"
    )
    _lkr_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>LKR|රු\.?)\s*(?P<prefix_amount>"
        r"\p{Nd}{1,3}(?:,\p{Nd}{3})*|\p{Nd}+)"
        r"(?:\.(?P<prefix_fraction>\p{Nd}{1,2}))?|"
        r"(?P<suffix_amount>\p{Nd}{1,3}(?:,\p{Nd}{3})*|\p{Nd}+)"
        r"(?:\.(?P<suffix_fraction>\p{Nd}{1,2}))?\s*"
        r"(?P<suffix>LKR|රු\.?))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _percent_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<number>[+\-−]?(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}+)?)[ \u00a0\u202f]*[%％]"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _lkr_candidate_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:LKR|රු\.?)\s*[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?"
        r"|(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?\s*(?:LKR|රු\.?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _lkr_scientific_number_text = (
        r"[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
    )
    _lkr_scientific_pattern = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>LKR|රු\.?)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_lkr_scientific_number_text})|"
        rf"(?P<suffix_amount>{_lkr_scientific_number_text})\s*"
        rf"(?P<suffix>LKR|රු\.?))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%％‰]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _lkr_scientific_candidate_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:LKR|රු\.?)\s*[+\-−]?\s*[+\-−]?"
        r"(?:\p{Nd}+(?:\.\p{Nd}*)?|\.\p{Nd}*)"
        r"(?:[eE][+\-−]?\p{Nd}*|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}*)?)|"
        r"[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}*)?|\.\p{Nd}*)"
        r"(?:[eE][+\-−]?\p{Nd}*|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}*)?)"
        r"\s*(?:LKR|රු\.?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _under_20 = (
        "බිංදුව",
        "එක",
        "දෙක",
        "තුන",
        "හතර",
        "පහ",
        "හය",
        "හත",
        "අට",
        "නවය",
        "දහය",
        "එකොළහ",
        "දොළහ",
        "දහතුන",
        "දහහතර",
        "පහළොව",
        "දහසය",
        "දහහත",
        "දහඅට",
        "දහනවය",
    )
    _tens = {
        20: "විස්ස",
        30: "තිහ",
        40: "හතළිහ",
        50: "පනහ",
        60: "හැට",
        70: "හැත්තෑව",
        80: "අසූව",
        90: "අනූව",
    }
    _hundreds = {
        1: "එකසිය",
        2: "දෙසිය",
        3: "තුන්සිය",
        4: "හාරසිය",
        5: "පන්සිය",
        6: "හයසිය",
        7: "හත්සිය",
        8: "අටසිය",
        9: "නවසිය",
    }

    def __call__(self, text: str) -> str:
        """Expand supported numerals and canonicalize listed word variants.

        Args:
            text: Sinhala transcript containing cardinal integers.

        Returns:
            Text with supported numerals and recognized alternate forms
            normalized.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._lkr_scientific_pattern.sub(self._replace_lkr_scientific, text)
        text = self._lkr_pattern.sub(self._replace_lkr, text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._percent_pattern.sub(self._replace_percent, text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="දශම",
            negative_word="ඍණ",
            percent_words="",
            grouping_separators=(",",),
            fractional_reading="digits",
        )
        text = self._number_pattern.sub(self._replace, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(
        cls,
        text: str,
        supported_pattern: regex.Pattern[str] | Callable[[str], bool] | None = None,
        additional_pattern: regex.Pattern[str] | None = None,
    ) -> tuple[str, list[str]]:
        """Preserve unsupported numeric forms while exposing validated ones."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=supported_pattern or cls._is_supported_numeric_expression,
            additional_pattern=additional_pattern
            or regex.compile(
                rf"(?:{cls._lkr_candidate_pattern.pattern}|"
                rf"{cls._lkr_scientific_candidate_pattern.pattern})",
                flags=regex.IGNORECASE,
            ),
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate complete scientific, currency, decimal, and percent forms."""
        currency_scientific = cls._lkr_scientific_pattern.fullmatch(token)
        if currency_scientific is not None:
            amount = currency_scientific.group(
                "prefix_amount"
            ) or currency_scientific.group("suffix_amount")
            signs = [
                currency_scientific.group("sign_before"),
                currency_scientific.group("sign_after"),
            ]
            signs = [sign for sign in signs if sign]
            if len(signs) > 1:
                return False
            amount_parts = cls._scientific_components(amount)
            if amount_parts is None or (signs and amount_parts[0]):
                return False
            return cls._valid_scientific_amount(amount)
        scientific = cls._scientific_components(token)
        if scientific is not None:
            return cls._valid_scientific_amount(token)
        lkr_match = cls._lkr_pattern.fullmatch(token)
        if lkr_match is not None:
            return cls._parse_lkr_match(lkr_match) is not None
        percent_match = cls._percent_pattern.fullmatch(token)
        if percent_match is not None:
            token = percent_match.group("number")
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=True,
        )

    @classmethod
    def _valid_scientific_amount(cls, token: str) -> bool:
        parts = cls._scientific_components(token)
        if parts is None:
            return False
        _, integer_digits, fraction_digits, _, _ = parts
        try:
            integer_value = int(integer_digits)
        except ValueError:
            return False
        return (
            len(integer_digits) == 1
            and 1 <= integer_value < 10
            and len(fraction_digits) <= 18
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Sinhala period-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Read scientific notation without evaluating the exponent."""
        original = match.group()
        if not self._is_supported_numeric_expression(original):
            return original
        return self._render_scientific(original)

    def _render_scientific(self, original: str) -> str:
        parts = self._scientific_components(original)
        if parts is None:
            return original
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            digits = " ".join(self._spell(int(digit)) for digit in fraction_digits)
            mantissa += f" දශම {digits}"
        if sign in {"-", "−"}:
            mantissa = f"ඍණ {mantissa}"
        elif sign == "+":
            mantissa = f"ධන {mantissa}"

        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = f"ඍණ {exponent}"
        elif exponent_sign == "+":
            exponent = f"ධන {exponent}"
        # The government guide defines a×10ⁿ notation and the Sinhala glossary
        # gives බලය for power. This fixed scoring phrase is not the sole oral form.
        return f"{mantissa} ගුණ කළ දහයේ බලය {exponent}"

    def _replace_lkr_scientific(self, match: regex.Match[str]) -> str:
        original = match.group()
        if not self._is_supported_numeric_expression(original):
            return original
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        sign = match.group("sign_before") or match.group("sign_after")
        scientific = self._render_scientific(amount)
        words = f"රුපියල් {scientific}"
        if sign in {"-", "−"}:
            return f"ඍණ {words}"
        if sign == "+":
            return f"ධන {words}"
        return words

    @classmethod
    def _parse_lkr_match(
        cls, match: regex.Match[str]
    ) -> tuple[int, str | None, str] | None:
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        fraction = match.group("prefix_fraction") or match.group("suffix_fraction")
        parsed = BaseNumberNormalizer._parse_euro_amount(
            amount + ("." + fraction if fraction else ""),
            max_value=cls.max_value,
            decimal_separator=".",
            grouping_separators=(",",),
        )
        if parsed is None:
            return None
        return parsed[0], parsed[1], match.group("sign")

    def _replace_lkr(self, match: regex.Match[str]) -> str:
        parsed = self._parse_lkr_match(match)
        if parsed is None:
            return match.group()
        value, fraction, sign = parsed
        words = "රුපියලයි" if value == 1 else f"රුපියල් {self._spell(value)}යි"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_words = "ශතය" if cents == 1 else f"ශත {self._spell(cents)}"
                words = cents_words if value == 0 else f"{words} {cents_words}"
        if sign in {"-", "−"}:
            return f"ඍණ {words}"
        if sign == "+":
            return f"ධන {words}"
        return words

    def _replace_percent(self, match: regex.Match[str]) -> str:
        number = match.group("number")
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            number,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="දශම",
            negative_word="ඍණ",
            percent_words="",
            grouping_separators=(",",),
            fractional_reading="digits",
        )
        return match.group() if words == number else f"සියයට {words}"

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_100(self, value: int) -> str:
        if value < 20:
            return self._under_20[value]
        tens, ones = divmod(value, 10)
        if not ones:
            return self._tens[value]
        stem = {
            2: "විසි",
            3: "තිස්",
            4: "හතළිස්",
            5: "පනස්",
            6: "හැට",
            7: "හැත්ත",
            8: "අසූ",
            9: "අනූ",
        }[tens]
        return f"{stem} {self._under_20[ones]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, rest = divmod(value, 100)
        prefix = self._hundreds[hundreds]
        return prefix if not rest else f"{prefix} {self._under_100(rest)}"

    def _scale_group(self, value: int, scale_word: str) -> str:
        """Render a coefficient using the combining form required before a scale."""
        if value > 99:
            return f"{self._under_1000(value)} {scale_word}"
        if value == 1:
            return f"එක් {scale_word}"
        if value == 2:
            return f"දෙ{scale_word}"
        if value < 10:
            return f"{_SINHALA_COMBINING_ONES_BY_VALUE[value]} {scale_word}"
        if value == 10:
            return f"දස {scale_word}"
        if value < 20:
            return f"{_SINHALA_COMBINING_TEENS_BY_VALUE[value]} {scale_word}"

        tens, ones = divmod(value, 10)
        prefix = _SINHALA_TENS_PREFIXES_BY_VALUE[tens * 10]
        if not ones:
            return f"{prefix} {scale_word}"
        return f"{prefix} {_SINHALA_COMBINING_ONES_BY_VALUE[ones]} {scale_word}"

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._under_20[0]
        if value >= 1_000_000_000:
            billions, rest = divmod(value, 1_000_000_000)
            prefix = (
                "බිලියනයක්" if billions == 1 else f"බිලියන {self._under_1000(billions)}"
            )
            return prefix if not rest else f"{prefix} {self._spell(rest)}"
        if value < 1000:
            if value == 100:
                return "සියය"
            return self._under_1000(value)
        if value < 100_000:
            thousands, rest = divmod(value, 1000)
            prefix = self._scale_group(thousands, "දහස්")
            return prefix if not rest else f"{prefix} {self._under_1000(rest)}"
        if value < 10_000_000:
            lakhs, rest = divmod(value, 100_000)
            prefix = self._scale_group(lakhs, "ලක්ෂ")
            return prefix if not rest else f"{prefix} {self._spell(rest)}"
        crores, rest = divmod(value, 10_000_000)
        prefix = self._scale_group(crores, "කෝටි")
        return prefix if not rest else f"{prefix} {self._spell(rest)}"


class SinhalaWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse validated contemporary Sinhala cardinal expressions.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = SinhalaDigitsToWordsNumberNormalizer
    # Sinhala may write the conjunct in lakṣa with a zero-width joiner. Keep
    # it inside the source token so the targeted lexical alias can match while
    # the base parser retains correct original-text offsets.
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:\u200d[\p{L}\p{M}]+)*")
    _zero_words = frozenset(["බිංදුව"])
    # The forward parser remains within its independently validated range.
    max_value = 9_999_999_999
    _number_words = (
        set(_SINHALA_ONES)
        | set(_SINHALA_TEENS)
        | set(_SINHALA_COMBINING_TEENS)
        | set(_SINHALA_TENS)
        | set(_SINHALA_TENS_PREFIXES)
        | set(_SINHALA_COMBINING_ONES)
        | set(_SINHALA_HUNDREDS)
        | set(_SINHALA_SCALE_VALUES)
        | set(_SINHALA_FUSED_SCALE_VALUES)
        | {"සිය", "නම", "මිලියන", "මිලියනය", "බිලියන", "බිලියනය", "බිලියනයක්"}
    )

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Normalize sourced Sinhala spelling variants for grammar lookup."""
        word = super()._normalize_word(word)
        return {
            # A Kelaniya University article on Sinhala orthographic variants
            # pairs ``බිංදුව`` and ``බින්දුව``; Omniglot prints the latter with
            # a zero-width joiner between න and ද.
            "බින්දුව": "බිංදුව",
            "බින්\u200dදුව": "බිංදුව",
            "ලක්\u200dෂය": "ලක්ෂය",
            "දසලක්\u200dෂය": "දසලක්ෂය",
        }.get(word, word)

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int, end: int, *, allow_combining: bool = False
    ) -> int | None:
        if end - start == 1:
            word = words[start]
            if word in _SINHALA_ONES:
                return _SINHALA_ONES[word]
            if word in _SINHALA_TEENS:
                return _SINHALA_TEENS[word]
            if word in _SINHALA_TENS:
                return _SINHALA_TENS[word]
            if allow_combining:
                return (
                    _SINHALA_COMBINING_ONES.get(word)
                    or _SINHALA_COMBINING_TEENS.get(word)
                    or _SINHALA_TENS_PREFIXES.get(word)
                )
            return None
        if end - start == 2:
            tens = _SINHALA_TENS_PREFIXES.get(words[start])
            ones = _SINHALA_ONES.get(words[start + 1])
            if words[start] == "දහ" and words[start + 1] == "නම":
                return 19
            if allow_combining and ones is None:
                ones = _SINHALA_COMBINING_ONES.get(words[start + 1])
            if tens is not None and ones is not None and 1 <= ones <= 9:
                return tens + ones
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int, *, allow_combining: bool = False
    ) -> int | None:
        if end <= start:
            return None
        if end - start == 1:
            word = words[start]
            if word in _SINHALA_HUNDREDS:
                return _SINHALA_HUNDREDS[word]
            return cls._parse_under_hundred(
                words, start, end, allow_combining=allow_combining
            )

        hundred = _SINHALA_HUNDREDS.get(words[start])
        remainder_start = start + 1
        if hundred is None and end - start >= 2:
            # The independently attested phrasebook uses separated forms such
            # as ``තුන් සීය`` and ``හාර සීය``. Keep this list explicit:
            # ``දස`` is a scale coefficient (for example, ``දස ලක්ෂය``), not
            # evidence for an unlisted ``ten hundred`` construction.
            coefficient = _SINHALA_SEPARATED_HUNDREDS.get(words[start])
            if words[start + 1] in {"සීය", "සිය"} and coefficient is not None:
                hundred = coefficient
                remainder_start = start + 2
        if hundred is None:
            if allow_combining and end - start == 1:
                return _SINHALA_COMBINING_ONES.get(words[start])
            return cls._parse_under_hundred(
                words, start, end, allow_combining=allow_combining
            )
        if remainder_start == end:
            return hundred
        remainder = cls._parse_under_hundred(words, remainder_start, end)
        if remainder is None or remainder == 0:
            return None
        return hundred + remainder

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None

        alternative = _SINHALA_ALTERNATIVE_PHRASES.get(tuple(words[start:end]))
        if alternative is not None:
            return alternative, end

        total = 0
        group_start = start
        previous_scale = cls.max_value + 1
        saw_scale = False
        for index in range(start, end):
            fused_value = _SINHALA_FUSED_SCALE_VALUES.get(words[index])
            if fused_value is not None:
                scale = next(
                    scale
                    for scale in (10_000_000, 100_000, 1_000)
                    if fused_value % scale == 0
                )
                if scale >= previous_scale or index != group_start:
                    return None
                total += fused_value
                group_start = index + 1
                previous_scale = scale
                saw_scale = True
                continue

            scale = _SINHALA_SCALE_VALUES.get(words[index])
            if scale is None:
                continue
            if scale >= previous_scale:
                return None
            if index == group_start:
                coefficient = 1
            else:
                coefficient = cls._parse_under_thousand(
                    words, group_start, index, allow_combining=True
                )
                if coefficient is None or coefficient == 0:
                    return None
            total += coefficient * scale
            group_start = index + 1
            previous_scale = scale
            saw_scale = True

        if group_start < end:
            remainder = cls._parse_under_thousand(words, group_start, end)
            if remainder is None:
                return None
            total += remainder
        elif not saw_scale:
            return None

        if not saw_scale:
            value = cls._parse_under_thousand(words, start, end)
            if value is None:
                return None
            total = value
        if total > cls.max_value:
            return None
        return total, end

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        # Standalone ``එක`` is also used as a determiner; accept it only when
        # it participates in a clearly numeric multiword expression. Clear
        # list contexts are handled with source offsets below, since commas
        # divide the token stream into separate parser spans.
        return words[start] != "එක" or (
            start + 1 < len(words) and cls._is_number_word(words[start + 1])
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
        base_accepted = super()._accept_number_span_in_text(
            text, matches, words, start, end
        )
        if words[start] != "එක" or end != start + 1:
            return base_accepted

        all_words = [cls._normalize_word(match.group()) for match in matches]

        def is_number_item(index: int) -> bool:
            if not 0 <= index < len(matches):
                return False
            phrase_start = index
            while (
                phrase_start > 0
                and cls._is_number_word(all_words[phrase_start - 1])
                and cls._is_joinable_gap(
                    text[
                        matches[phrase_start - 1].end() : matches[phrase_start].start()
                    ]
                )
            ):
                phrase_start -= 1
            phrase_end = index + 1
            while (
                phrase_end < len(matches)
                and cls._is_number_word(all_words[phrase_end])
                and cls._is_joinable_gap(
                    text[matches[phrase_end - 1].end() : matches[phrase_end].start()]
                )
            ):
                phrase_end += 1
            parsed = cls._parse_number_words(all_words[:phrase_end], phrase_start)
            return parsed is not None and parsed[1] == phrase_end

        def same_sentence(left: int, right: int) -> bool:
            gap = text[matches[left].end() : matches[right].start()]
            return (
                bool(gap) and gap.isspace() and not cls._contains_sentence_boundary(gap)
            )

        def final_list_item(index: int) -> bool:
            if index + 1 == len(matches):
                return True
            gap = text[matches[index].end() : matches[index + 1].start()]
            return cls._contains_sentence_boundary(gap)

        if start + 1 < len(matches) and is_number_item(start + 1):
            gap = text[matches[start].end() : matches[start + 1].start()]
            if "," in gap and not cls._contains_sentence_boundary(gap):
                return True
        if (
            start + 2 < len(matches)
            and all_words[start + 1] == "සහ"
            and is_number_item(start + 2)
            and same_sentence(start, start + 1)
            and same_sentence(start + 1, start + 2)
        ):
            return True
        if start > 0 and is_number_item(start - 1):
            gap = text[matches[start - 1].end() : matches[start].start()]
            if "," in gap and final_list_item(start):
                return True
        return (
            start > 1
            and all_words[start - 1] == "සහ"
            and is_number_item(start - 2)
            and same_sentence(start - 2, start - 1)
            and same_sentence(start - 1, start)
            and final_list_item(start)
        )

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        previous = cls._previous_word_in_sentence(text, matches, start) or ""
        following = cls._following_word_in_sentence(text, matches, end) or ""
        # The paired source renders ordinals with the productive suffix
        # ``වෙනි`` attached to the final numeric word (for example,
        # ``තිස් පස්වෙනි`` for 35th). That final token is not itself in the
        # cardinal vocabulary, so guard it here to avoid converting a scale
        # prefix and leaving the ordinal suffix behind.
        if following.endswith(("වෙනි", "වැනි")):
            return False
        if previous in _SINHALA_UNSUPPORTED_CONTEXT_WORDS:
            return False
        if following in _SINHALA_UNSUPPORTED_CONTEXT_WORDS:
            return False
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        return True
