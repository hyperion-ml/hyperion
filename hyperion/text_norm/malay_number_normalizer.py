"""Malay cardinals and explicitly identified regional currencies.

References:
https://spm.um.edu.my/student/bahasa-melayu/
https://ekamus.dbp.gov.my/Makna.aspx?kid=232289
https://prpm.dbp.gov.my/Cari1?d=175768&keyword=nombor
https://www.bnm.gov.my/significant-milestones-in-the-malaysian-foreign-exchange-market
https://www.bdcb.gov.bn/consumer/financial-education/central-bank/currency-issuance-and-management
https://sso.agc.gov.sg/Act/CA1967?ProvIds=P13-
https://www.bi.go.id/en/publikasi/ruang-media/news-release/Pages/sp_232521.aspx
https://balaibahasaprovinsimaluku.kemendikdasmen.go.id/2018/11/bahasa-melayu-cikal-bahasa-bahasa-indonesia/
https://elon.io/grammar/malay/numerals/very-large
https://filmot.com/sidebyside/dD71fFNwVJw/en/ms/English/Malay/Speed%2Bof%2Blight%2Band%2Bdistance%2Bfrom%2Bsun%2B%28scientific%2Bnotation%2Bword%2Bproblem%29%2B%7C%2BPre-Algebra%2B%7C%2BKhan

Supports cardinal integers through 999,999,999, signed values, period-decimal
and comma-grouped numbers, percentages, and explicitly marked Malaysian ringgit,
Brunei dollar, Singapore dollar, and Indonesian rupiah amounts. Decimal fractions are read as
cardinals when they contain no zero and digitwise otherwise, retaining written
precision. MYR, BND, SGD, and explicitly marked IDR amounts accept up to two
fractional digits rendered as sen without rounding. IDR subunit wording follows
Indonesian currency-law and EYD examples; no currency is inferred from Malay.
Scientific notation accepts ``e``/``E`` and multiplication-by-ten power forms,
using ``darab sepuluh kuasa`` and preserving, rather than evaluating, the
exponent. Other numeric forms and unsupported amounts are preserved.
Scientific percentages compose this sourced scientific readout with
``peratus`` without evaluating the exponent; currency-attached scientific
percentages remain unchanged.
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

_MALAY_UNITS = (
    "sifar",
    "satu",
    "dua",
    "tiga",
    "empat",
    "lima",
    "enam",
    "tujuh",
    "lapan",
    "sembilan",
)


class MalayDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Malay cardinals and explicitly marked MYR, BND, SGD, and IDR values.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_NUMBER = (
        r"(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _units = _MALAY_UNITS
    _tens = {
        2: "dua puluh",
        3: "tiga puluh",
        4: "empat puluh",
        5: "lima puluh",
        6: "enam puluh",
        7: "tujuh puluh",
        8: "lapan puluh",
        9: "sembilan puluh",
    }
    _CURRENCY_NUMBER_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)" r"(?:\.\p{Nd}{1,2})?"
    )
    _CURRENCY_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>RM|MYR|BND|SGD|IDR|B\$|S\$)\s*"
        rf"(?P<prefix_amount>{_CURRENCY_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CURRENCY_NUMBER_TEXT})\s*"
        rf"(?P<suffix>MYR|BND|SGD|IDR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})"
        rf"(?!\s*(?:ribu|juta|bilion)\b)",
        flags=regex.IGNORECASE,
    )
    _SCALED_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>RM|MYR|BND|SGD|IDR|B\$|S\$)\s*"
        rf"(?P<prefix_amount>\p{{Nd}}+(?:\.\p{{Nd}}+)?)\s*"
        rf"(?P<prefix_scale>ribu|juta|bilion)|"
        rf"(?P<suffix_amount>\p{{Nd}}+(?:\.\p{{Nd}}+)?)\s*"
        rf"(?P<suffix_scale>ribu|juta|bilion)\s*"
        rf"(?P<suffix>MYR|BND|SGD|IDR|RM|B\$|S\$))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?:(?P<sign>[+\-−]?)(?:(?:RM|MYR|BND|SGD|IDR|B\$|S\$)\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*(?:MYR|BND|SGD|IDR)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}*|\s*[xX×*·⋅]\s*\p{Nd}+(?:\^|\*\*)[+\-−]?\p{Nd}*)"
        r"(?:\s*(?:[%％]|(?i:MYR|BND|SGD|IDR|RM|B\$|S\$)))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:RM|MYR|BND|SGD|IDR|B\$|S\$)"
        rf"\s*[+\-−]?\s*{_SCIENTIFIC_NUMBER}[%％]|"
        rf"[+\-−]?{_SCIENTIFIC_NUMBER}\s*(?:RM|MYR|BND|SGD|IDR|B\$|S\$)"
        r"[%％]|"
        rf"[+\-−]?{_SCIENTIFIC_NUMBER}[%％]\s*(?:RM|MYR|BND|SGD|IDR|B\$|S\$))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Convert supported Malay numeric expressions in text.

        Args:
            text: Text containing integer tokens.

        Returns:
            Text with supported numbers spelled in Malay.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            r"MYR|BND|SGD|IDR|RM|Rp|B\$|S\$",
            scale_pattern=r"ribu|juta|bilion|trilion",
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="perpuluhan",
            negative_word="negatif",
            percent_words=" peratus",
            grouping_separators=(",",),
            fractional_reading="cardinal",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_decimal_percent(cls, token: str) -> bool:
        """Validate one Malay period-decimal or percentage expression."""
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse a Malay scientific literal without evaluating its exponent."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate a supported decimal, percentage, or scientific literal."""
        if cls._is_supported_decimal_percent(token):
            return True
        if cls._is_supported_scientific_percentage(token):
            return True
        parts = cls._scientific_components(token)
        return parts is not None and not (
            len(parts[1]) > 1 and parts[1].startswith("0")
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        if match is None:
            return False
        parts = cls._scientific_components(match.group("number"))
        return parts is not None and not (
            len(parts[1]) > 1 and parts[1].startswith("0")
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render Malay scientific percentages without evaluating exponents."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_percentage(token):
                return token
            number = match.group("number")
            scientific = regex.fullmatch(rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", number)
            if scientific is None:
                return token
            return f"{self._replace_scientific_expression(scientific)} peratus"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render scientific notation and retain its written exponent."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent_digits = parts
        if len(integer) > 1 and integer.startswith("0"):
            return match.group()
        mantissa = integer
        if fraction:
            mantissa += "." + fraction
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="perpuluhan",
            negative_word="negatif",
            percent_words="",
            grouping_separators=(),
            fractional_reading="cardinal",
            ambiguous_three_digit_fraction=False,
        )
        if sign in {"-", "−"}:
            words = "negatif " + words
        elif sign == "+":
            words = "positif " + words
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "negatif " + exponent
        elif exponent_sign == "+":
            exponent = "positif " + exponent
        return f"{words} darab sepuluh kuasa {exponent}"

    @classmethod
    def _parse_currency_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse comma-grouped, period-decimal currency notation."""
        integer_text, decimal_mark, fraction_text = amount.partition(".")
        if decimal_mark and len(fraction_text) not in {1, 2}:
            return None
        groups = integer_text.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(digit))
                for digit in integer_text
                if digit != ","
            )
            fraction = (
                "".join(str(unicodedata.decimal(digit)) for digit in fraction_text)
                if decimal_mark
                else None
            )
        except (TypeError, ValueError):
            return None
        if len(integer_digits) > 1 and integer_digits[0] == "0":
            return None
        value = int(integer_digits)
        if value > cls.max_value:
            return None
        return value, fraction

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        """Check an explicitly marked currency amount against its syntax."""
        match = cls._CURRENCY_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        parsed = cls._parse_currency_amount(amount)
        if parsed is None:
            return False
        value, fraction = parsed
        currency = (match.group("prefix") or match.group("suffix")).upper()
        # "sen" alone does not retain which of the Brunei or Singapore
        # currencies the explicit code identified.
        return not (currency in {"BND", "B$", "SGD", "S$"} and value == 0 and fraction)

    @classmethod
    def _replace_currency_amounts(cls, text: str) -> str:
        """Render explicit supported currency amounts with Malay unit names."""
        normalizer = cls()

        def replace_scaled(match: regex.Match[str]) -> str:
            scale = match.group("prefix_scale") or match.group("suffix_scale")
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            currency = (match.group("prefix") or match.group("suffix")).upper()
            parsed = cls._parse_scaled_currency_amount(amount, scale)
            if parsed is None:
                return match.group()
            value, sen = parsed
            return normalizer._render_currency_amount(
                value,
                f"{sen:02d}" if sen else None,
                match.group("sign") in {"-", "−"},
                positive=match.group("sign") == "+",
                currency=currency,
            )

        text = cls._SCALED_CURRENCY_PATTERN.sub(replace_scaled, text)

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_currency_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = cls._parse_currency_amount(amount)
            marker = (match.group("prefix") or match.group("suffix")).upper()
            return normalizer._render_currency_amount(
                value,
                fraction,
                match.group("sign") in {"-", "−"},
                positive=match.group("sign") == "+",
                currency=marker,
            )

        return cls._CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_scaled_currency_amount(
        cls, amount: str, scale_word: str
    ) -> tuple[int, int] | None:
        """Return exact major-unit and sen values for a scaled amount."""
        scale = {"ribu": 1_000, "juta": 1_000_000, "bilion": 1_000_000_000}.get(
            scale_word.casefold()
        )
        if scale is None:
            return None
        integer_text, decimal_mark, fraction_text = amount.partition(".")
        try:
            integer_digits = "".join(str(unicodedata.decimal(c)) for c in integer_text)
            fraction_digits = (
                "".join(str(unicodedata.decimal(c)) for c in fraction_text)
                if decimal_mark
                else ""
            )
        except (TypeError, ValueError):
            return None
        if len(integer_digits) > 1 and integer_digits[0] == "0":
            return None
        denominator = 10 ** len(fraction_digits)
        coefficient = int(integer_digits) * denominator + (
            int(fraction_digits) if fraction_digits else 0
        )
        sen_total, remainder = divmod(coefficient * scale * 100, denominator)
        if remainder:
            return None
        major, sen = divmod(sen_total, 100)
        if major > cls.max_value:
            return None
        return major, sen

    def _render_currency_amount(
        self,
        value: int,
        fraction: str | None,
        negative: bool,
        *,
        positive: bool = False,
        currency: str = "MYR",
    ) -> str:
        """Render an amount with exact sen and without rounding."""
        sen = int(fraction.ljust(2, "0")) if fraction is not None else 0
        major_unit = {
            "RM": "ringgit",
            "MYR": "ringgit",
            "B$": "dolar brunei",
            "BND": "dolar brunei",
            "S$": "dolar singapura",
            "SGD": "dolar singapura",
            "IDR": "rupiah",
        }[currency]
        if value == 0 and sen:
            words = ""
        else:
            words = f"{self._spell(value)} {major_unit}"
        if sen:
            words = f"{words} {self._spell(sen)} sen".strip()
        if negative:
            return f"negatif {words}"
        return f"positif {words}" if positive else words

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Convert supported currency amounts and shield unsupported forms."""
        text = MalayDigitsToWordsNumberNormalizer._replace_currency_amounts(text)
        additional_pattern = regex.compile(
            rf"(?:{MalayDigitsToWordsNumberNormalizer._UNSUPPORTED_CURRENCY_PATTERN.pattern}|"
            rf"{MalayDigitsToWordsNumberNormalizer._SCALED_CURRENCY_PATTERN.pattern}|"
            rf"{MalayDigitsToWordsNumberNormalizer._UNSUPPORTED_SCIENTIFIC_PATTERN.pattern}|"
            rf"{MalayDigitsToWordsNumberNormalizer._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern})",
            flags=MalayDigitsToWordsNumberNormalizer._UNSUPPORTED_CURRENCY_PATTERN.flags
            | MalayDigitsToWordsNumberNormalizer._UNSUPPORTED_SCIENTIFIC_PATTERN.flags
            | MalayDigitsToWordsNumberNormalizer._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=MalayDigitsToWordsNumberNormalizer._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value == 10:
            return "sepuluh"
        if value == 11:
            return "sebelas"
        if value < 20:
            return f"{self._units[value - 10]} belas"
        tens, units = divmod(value, 10)
        prefix = self._tens[tens]
        return prefix if not units else f"{prefix} {self._units[units]}"

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = "seratus" if hundreds == 1 else f"{self._units[hundreds]} ratus"
        return prefix if not remainder else f"{prefix} {self._under_hundred(remainder)}"

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = "seribu" if thousands == 1 else f"{self._spell(thousands)} ribu"
            return (
                prefix
                if not remainder
                else f"{prefix} {self._under_thousand(remainder)}"
            )
        if value >= 1_000_000_000:
            billions, remainder = divmod(value, 1_000_000_000)
            prefix = (
                "satu bilion" if billions == 1 else f"{self._spell(billions)} bilion"
            )
            return prefix if not remainder else f"{prefix} {self._spell(remainder)}"
        millions, remainder = divmod(value, 1_000_000)
        prefix = "sejuta" if millions == 1 else f"{self._spell(millions)} juta"
        return prefix if not remainder else f"{prefix} {self._spell(remainder)}"


class MalayWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert Malay cardinal integer expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest cardinal integer accepted by this parser.
    """

    digits_to_words_normalizer_class = MalayDigitsToWordsNumberNormalizer
    max_value = MalayDigitsToWordsNumberNormalizer.max_value
    _UNIT_VALUES = {word: value for value, word in enumerate(_MALAY_UNITS)}
    # DBP lists ``kosong`` as a zero synonym in numeric contexts. Since it is
    # also the ordinary adjective "empty", accept it only after explicit
    # number-label context in _accept_number_span_in_text.
    _UNIT_VALUES["kosong"] = 0
    _zero_words = frozenset({"sifar", "kosong"})
    _zero_label_context = frozenset({"angka", "nombor"})
    _NUMBER_WORDS = set(_UNIT_VALUES) | {
        "sepuluh",
        "sebelas",
        "belas",
        "puluh",
        "seratus",
        "ratus",
        "seribu",
        "ribu",
        "sejuta",
        "juta",
        "bilion",
    }
    _unsupported_number_prefix_words = frozenset(
        {"negatif", "tolak", "ke", "pukul", "rm"}
    )
    _unsupported_number_context_words = frozenset(
        {
            "perpuluhan",
            "titik",
            "peratus",
            "peratusan",
            "ringgit",
            "sen",
            "per",
            "setengah",
            "separuh",
            "suku",
            "pertama",
            "kedua",
            "ketiga",
            "keempat",
            "kelima",
            "keenam",
            "ketujuh",
            "kelapan",
            "kesembilan",
            "kesepuluh",
            "pukul",
            "jam",
            "minit",
            "saat",
            "pagi",
            "petang",
            "malam",
            "tengah",
            "januari",
            "februari",
            "mac",
            "april",
            "mei",
            "jun",
            "julai",
            "ogos",
            "september",
            "oktober",
            "november",
            "disember",
            "jan",
            "feb",
            "sept",
            "okt",
            "nov",
            "dis",
        }
    )

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word == "sepuluh":
            return 10, start + 1
        if word == "sebelas":
            return 11, start + 1
        if start + 1 < len(words) and words[start + 1] == "belas":
            unit = cls._UNIT_VALUES.get(word)
            return (10 + unit, start + 2) if unit is not None and unit >= 2 else None
        if start + 1 < len(words) and words[start + 1] == "puluh":
            tens = cls._UNIT_VALUES.get(word)
            if tens is None or tens < 2:
                return None
            value, end = tens * 10, start + 2
            if end < len(words):
                unit = cls._UNIT_VALUES.get(words[end])
                if unit is not None and 1 <= unit <= 9:
                    return value + unit, end + 1
            return value, end
        unit = cls._UNIT_VALUES.get(word)
        return None if unit is None else (unit, start + 1)

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] == "seratus":
            value, end = 100, start + 1
        elif (
            start + 1 < len(words)
            and words[start + 1] == "ratus"
            and cls._UNIT_VALUES.get(words[start]) in range(1, 10)
        ):
            value, end = cls._UNIT_VALUES[words[start]] * 100, start + 2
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
        if start >= len(words):
            return None
        if words[start] == "seribu":
            value, end = 1000, start + 1
            remainder = cls._parse_under_thousand(words, end)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                value += remainder[0]
                end = remainder[1]
            return value, end
        if words[start] == "sejuta":
            value, end = 1_000_000, start + 1
            remainder = cls._parse_number_words(words, end)
            if remainder is not None:
                if remainder[0] == 0 or remainder[0] >= 1_000_000:
                    return None
                value += remainder[0]
                end = remainder[1]
            return value, end

        if (
            start + 1 < len(words)
            and words[start] == "satu"
            and words[start + 1] == "bilion"
        ):
            value, end = 1_000_000_000, start + 2
            remainder = cls._parse_number_words(words, end)
            if remainder is not None:
                if remainder[0] == 0 or remainder[0] >= 1_000_000_000:
                    return None
                value += remainder[0]
                end = remainder[1]
            return value, end

        group = cls._parse_under_thousand(words, start)
        if group is None:
            return None
        coefficient, end = group
        if end < len(words) and words[end] == "ribu":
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
        if end < len(words) and words[end] == "juta":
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
        if end < len(words) and words[end] == "bilion":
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
        if words[start:end] == ["kosong"]:
            previous = cls._previous_word_in_sentence(text, matches, start)
            return previous in cls._zero_label_context
        return True
