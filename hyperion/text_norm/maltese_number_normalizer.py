"""Maltese cardinal and numeric-expression normalization.

Digit-to-words supports composition in the independently sourced cardinal
range through 1,999,999, plus listed billion anchors, decimal values,
percentages, signs, scientific notation, and explicitly marked EUR amounts.
Currency conversion supports two minor-unit digits and retains additional
million-scale amounts only where complete source-attested forms are available.
The configured cardinal limit does not imply that every value within it has
been independently validated. Detailed sources, examples, and limitations
are recorded in ``docs/text_norm_language_support.rst`` under Maltese.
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

_MALTESE_THOUSAND_PREFIXES = {
    1: "elf",
    2: "elfejn",
    3: "tlitt elef",
    4: "erbat elef",
    5: "ħamest elef",
    6: "sitt elef",
    7: "sebat elef",
    8: "tmint elef",
    9: "disat elef",
    10: "għaxart elef",
    11: "ħdax-il elf",
    12: "tnax-il elf",
    13: "tlettax-il elf",
    14: "erbatax-il elf",
    15: "ħmistax-il elf",
    16: "sittax-il elf",
    17: "sbatax-il elf",
    18: "tmintax-il elf",
    19: "dsatax-il elf",
}
_MALTESE_EUR_DOT_AMOUNT = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}])(?P<sign_before>[+\-−]?)(?P<currency>€|EUR)\s*"
    r"(?P<sign>[+\-−]?)\s*(?P<integer>\d{1,3}(?:,\d{3})+|\d+)"
    r"\.(?P<fraction>\d{1,2})(?![\p{L}\p{M}\p{N}]|[.,]\d)",
    flags=regex.IGNORECASE,
)
_MALTESE_EUR_DOT_SUFFIX_AMOUNT = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}])(?P<sign>[+\-−]?)(?P<integer>"
    r"\d{1,3}(?:,\d{3})+|\d+)\.(?P<fraction>\d{1,2})\s*"
    r"(?P<currency>€|EUR)(?![\p{L}\p{M}\p{N}]|[.,]\d)",
    flags=regex.IGNORECASE,
)
_MALTESE_ARITHMETIC_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Nd}+(?:[.,]\p{Nd}+)?"
    r"\s*[+\-−*/×÷]\s*[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
)


class MalteseDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Maltese cardinals and supported numeric expressions.

    Attributes:
        max_value: Largest compositional range (through 1,999,999). Independently
            attested billion cardinals from one through nine billion are also
            supported.
    """

    max_value = 1_999_999
    max_currency_value = max_value
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    # Exact scaled EUR forms independently attested by the Maltese National
    # Council for the Maltese Language and the Government Gazette. These do
    # not establish a productive renderer for every million coefficient.
    _ATTESTED_SCALED_EURO_AMOUNTS = {
        1_000_000: "miljun ewro",
        # The Malta Government attests ``miljun u nofs ewro`` for 1.5m.
        1_500_000: "miljun u nofs ewro",
        2_000_000: "żewġ miljun ewro",
        5_000_000: "ħames miljun ewro",
        7_000_000: "seba’ miljun ewro",
        11_000_000: "ħdax-il miljun ewro",
        12_000_000: "tnax-il miljun ewro",
        13_000_000: "tlettax-il miljun ewro",
        20_000_000: "għoxrin miljun ewro",
        30_000_000: "tletin miljun ewro",
        32_000_000: "tnejn u tletin miljun ewro",
    }
    _SCALED_EURO_INTEGER = r"(?:\p{Nd}{1,3}(?:[, .\u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    _SCALED_EURO_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}])(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>EUR|€)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_SCALED_EURO_INTEGER})|"
        rf"(?P<suffix_amount>{_SCALED_EURO_INTEGER})\s*(?P<suffix>EUR|€))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _ATTESTED_HIGH_CARDINALS = {
        # Aquilina's Maltese numeral grammar gives ``żewġ miljuni`` for
        # 2,000,000 and ``ħames miljuni u ħames mitt elf`` for 5,500,000.
        # Keep these source-backed forms finite; they do not establish a
        # productive composition rule for every value above the limit.
        2_000_000: "żewġ miljuni",
        5_500_000: "ħames miljuni u ħames mitt elf",
        1_000_000_000: "biljun",
        2_000_000_000: "żewġ biljuni",
        3_000_000_000: "tliet biljuni",
        4_000_000_000: "erba’ biljuni",
        5_000_000_000: "ħames biljuni",
        6_000_000_000: "sitt biljuni",
        7_000_000_000: "seba’ biljuni",
        8_000_000_000: "tmien biljuni",
        9_000_000_000: "disa’ biljuni",
        # The Maltese Parliament's 2021 appropriation act independently gives
        # this mixed billion/million/thousand cardinal in running legal text.
        1_083_657_987: (
            "biljun tlieta u tmenin miljun sitt mija u sebgħa u ħamsin elf "
            "disa’ mija u sebgħa u tmenin"
        ),
        # Malta Parliament's 2026 appropriation reading gives this complete
        # mixed billion/million/thousand composition in Maltese.
        7_152_935_500: (
            "seba’ biljun mija u tnejn u ħamsin miljun "
            "disa’ mija u ħames u tletin elf u ħames mitt"
        ),
    }
    _HIGH_CARDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc},./:])"
        r"(?P<sign>[+\-−]?)(?P<value>5500000|2000000|7152935500|1083657987|1000000000|2000000000|3000000000|"
        r"4000000000|5000000000|6000000000|7000000000|8000000000|9000000000)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc},./:])"
    )
    _ATTESTED_HIGH_EURO_AMOUNT = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])€\s*7,152,935,500" r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _CURRENCY_CONTEXT = regex.compile(
        r"(?:\b(?:AED|AUD|CAD|CHF|CNY|EUR|GBP|INR|JPY|NZD|USD)\s*|"
        r"[$€£¥₹₩])\Z|\A\s*(?:\b(?:AED|AUD|CAD|CHF|CNY|EUR|GBP|INR|"
        r"JPY|NZD|USD)\b|(?:[A-Z]{1,3}\s*)?[$€£¥₹₩])",
        flags=regex.IGNORECASE,
    )
    _units = (
        "żero",
        "wieħed",
        "tnejn",
        "tlieta",
        "erbgħa",
        "ħamsa",
        "sitta",
        "sebgħa",
        "tmienja",
        "disgħa",
    )
    _teens = {
        10: "għaxra",
        11: "ħdax",
        12: "tnax",
        13: "tlettax",
        14: "erbatax",
        15: "ħmistax",
        16: "sittax",
        17: "sbatax",
        18: "tmintax",
        19: "dsatax",
    }
    _tens = {
        20: "għoxrin",
        30: "tletin",
        40: "erbgħin",
        50: "ħamsin",
        60: "sittin",
        70: "sebgħin",
        80: "tmenin",
        90: "disgħin",
    }
    _hundreds = {
        1: "mija",
        2: "mitejn",
        3: "tliet mija",
        4: "erba’ mija",
        5: "ħames mija",
        6: "sitt mija",
        7: "seba’ mija",
        8: "tmien mija",
        9: "disa’ mija",
    }
    thousand_prefixes = _MALTESE_THOUSAND_PREFIXES
    _thousand_prefixes = thousand_prefixes

    def __call__(self, text: str) -> str:
        """Expand supported Maltese cardinal, decimal, percent, and EUR tokens.

        Args:
            text: Maltese text containing supported numeric expressions.

        Returns:
            Text with supported numeric expressions spelled in Maltese.
        """
        text, currency_arithmetic = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            r"EUR|€",
            scale_pattern=r"(?:million|miljun|biljun|billion)",
        )
        text = _MALTESE_EUR_DOT_AMOUNT.sub(
            lambda match: (
                (
                    f"{match.group('currency')}"
                    f"{match.group('sign_before') or match.group('sign')}"
                    f"{match.group('integer').replace(',', '')},{match.group('fraction')}"
                )
                if self._can_rewrite_dot_euro_amount(match)
                else match.group()
            ),
            text,
        )
        text = _MALTESE_EUR_DOT_SUFFIX_AMOUNT.sub(
            lambda match: (
                (
                    f"{match.group('currency')}{match.group('sign')}"
                    f"{match.group('integer').replace(',', '')},{match.group('fraction')}"
                )
                if self._can_rewrite_dot_euro_amount(match)
                else match.group()
            ),
            text,
        )
        text = self._replace_attested_scaled_euro_amounts(text)
        text = self._ATTESTED_HIGH_EURO_AMOUNT.sub(
            self._ATTESTED_HIGH_CARDINALS[7_152_935_500] + " Euro", text
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            currency_arithmetic, protected
        )
        text = self._HIGH_CARDINAL_PATTERN.sub(self._replace_high_cardinal, text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="plus",
        )
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="punt",
            negative_word="nieqes",
            positive_word="plus",
            percent_words=" fil-mija",
            grouping_separators=(",", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _can_rewrite_dot_euro_amount(cls, match: regex.Match[str]) -> bool:
        """Allow notation rewriting only when the EUR value is supported."""
        sign_before = match.groupdict().get("sign_before") or ""
        sign_after = match.groupdict().get("sign") or ""
        if sign_before and sign_after:
            return False
        integer = match.group("integer")
        groups = integer.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        try:
            digits = "".join(
                str(unicodedata.decimal(char)) for group in groups for char in group
            )
            value = int(digits)
        except (TypeError, ValueError):
            return False
        return value <= cls.max_currency_value

    @classmethod
    def _parse_attested_scaled_euro_integer(cls, amount: str) -> int | None:
        """Parse an explicitly grouped integer for finite sourced EUR forms."""
        separators = {char for char in amount if not char.isdecimal()}
        if not separators:
            digits = "".join(str(unicodedata.decimal(char)) for char in amount)
            return int(digits)
        if len(separators) != 1:
            return None
        separator = next(iter(separators))
        groups = amount.split(separator)
        if not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:]):
            return None
        try:
            digits = "".join(
                str(unicodedata.decimal(char)) for group in groups for char in group
            )
        except (TypeError, ValueError):
            return None
        return int(digits)

    @classmethod
    def _replace_attested_scaled_euro_amounts(cls, text: str) -> str:
        """Render only the exact scaled EUR amounts with sourced Maltese forms."""

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            if "+" in (sign_before, sign_after):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value = cls._parse_attested_scaled_euro_integer(amount)
            words = cls._ATTESTED_SCALED_EURO_AMOUNTS.get(value)
            if words is None:
                return match.group()
            sign = sign_before or sign_after
            return f"nieqes {words}" if sign in {"-", "−"} else words

        return cls._SCALED_EURO_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Return whether a complete Maltese decimal/percent or EUR token parses."""
        if cls._HIGH_CARDINAL_PATTERN.fullmatch(token) is not None:
            return True
        if cls._is_supported_scientific_percentage(token):
            return True
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer, _, _, exponent = scientific
            return (
                len(integer) == 1 and integer != "0" and cls._spellable(int(exponent))
            )
        maltese_euro_match = _MALTESE_EUR_DOT_AMOUNT.fullmatch(token)
        if maltese_euro_match is None:
            maltese_euro_match = _MALTESE_EUR_DOT_SUFFIX_AMOUNT.fullmatch(token)
        if maltese_euro_match is not None:
            sign_before = maltese_euro_match.groupdict().get("sign_before") or ""
            sign_after = maltese_euro_match.groupdict().get("sign") or ""
            if sign_before and sign_after:
                return False
            amount = (
                maltese_euro_match.group("integer").replace(",", "")
                + ","
                + maltese_euro_match.group("fraction")
            )
            parsed = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(" ", "\u00a0", "\u202f"),
            )
            return parsed is not None and cls._spellable(parsed[0])
        euro_match = BaseNumberNormalizer._EURO_AMOUNT_PATTERN.fullmatch(token)
        if euro_match is not None and BaseNumberNormalizer._is_supported_euro_amount(
            token,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
        ):
            amount = euro_match.group("prefix_amount") or euro_match.group(
                "suffix_amount"
            )
            parsed = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(" ", "\u00a0", "\u202f"),
            )
            return parsed is not None and cls._spellable(parsed[0])
        if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(" ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            ambiguous_three_digit_fraction=False,
        ):
            return False
        match = BaseNumberNormalizer._decimal_percent_expression_pattern(
            decimal_separators=(".",),
            grouping_separators=(",", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
        ).fullmatch(token)
        if match is None:
            return False
        integer = match.group("integer")
        for separator in (",", " ", "\u00a0", "\u202f"):
            integer = integer.replace(separator, "")
        digits = "".join(str(unicodedata.decimal(char)) for char in integer)
        return cls._spellable(int(digits))

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        """Check scientific percentages against Maltese number limits."""
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        return match is not None and cls._is_supported_numeric_expression(
            match.group("number")
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Append the attested Maltese ``fil-mija`` percentage phrase."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_scientific_percentage,
            self._render_scientific_token,
            " fil-mija",
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Maltese scientific notation with a period decimal mark."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render normalized scientific notation as a Maltese scoring phrase.

        The exponent is spoken as a power and is never evaluated. The canonical
        wording composes attested Maltese math terms; it is a deterministic
        normalization convention rather than a claim that this is the only
        natural spoken reading.
        """
        return self._render_scientific_token(match.group())

    def _render_scientific_token(self, token: str) -> str:
        """Render a scientific number without an attached percent marker."""
        parts = self._scientific_components(token)
        if parts is None:
            return token
        sign, integer, fraction, exponent_sign, exponent = parts
        if len(integer) != 1 or integer == "0" or not self._spellable(int(exponent)):
            return token

        mantissa = self._spell(int(integer))
        if fraction:
            mantissa += " punt " + " ".join(
                self._spell(int(digit)) for digit in fraction
            )
        if sign in {"-", "−"}:
            mantissa = "nieqes " + mantissa
        elif sign == "+":
            mantissa = "plus " + mantissa

        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "nieqes " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "plus " + exponent_words
        return f"{mantissa} darbiet għaxra għall-qawwa ta’ {exponent_words}"

    @classmethod
    def _spellable(cls, value: int) -> bool:
        return value <= cls.max_value and not 1_000_000 < value < 1_001_000

    @classmethod
    def _replace_high_cardinal(cls, match: regex.Match[str]) -> str:
        """Render independently attested billion cardinals and optional minus."""
        if cls._CURRENCY_CONTEXT.search(match.string[: match.start()]) or (
            cls._CURRENCY_CONTEXT.search(match.string[match.end() :])
        ):
            return match.group()
        value = int(match.group("value"))
        phrase = cls._ATTESTED_HIGH_CARDINALS[value]
        sign = match.group("sign")
        if sign in {"-", "−"}:
            return f"nieqes {phrase}"
        return f"plus {phrase}" if sign == "+" else phrase

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Keep unsupported expressions intact through Maltese text cleanup."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=MalteseDigitsToWordsNumberNormalizer._is_supported_numeric_expression,
            additional_pattern=_MALTESE_ARITHMETIC_PATTERN,
        )

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicitly marked EUR using Maltese major/minor unit forms."""
        if value == 1:
            words = "ewro"
        else:
            words = f"{self._counted_number(value)} ewro"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_form = "ċenteżmu" if cents == 1 or cents > 10 else "ċenteżmi"
                cents_words = (
                    cents_form
                    if cents == 1
                    else f"{self._counted_number(cents)} {cents_form}"
                )
                words = f"{words} u {cents_words}" if value else cents_words
        return f"nieqes {words}" if negative else words

    def _counted_number(self, value: int) -> str:
        """Use attested short forms before a Maltese currency noun."""
        counted = {
            1: "wieħed",
            2: "żewġ",
            3: "tliet",
            4: "erba’",
            5: "ħames",
            6: "sitt",
            7: "seba’",
            8: "tmien",
            9: "disa’",
            10: "għaxar",
            11: "ħdax-il",
            12: "tnax-il",
            13: "tlettax-il",
            14: "erbatax-il",
            15: "ħmistax-il",
            16: "sittax-il",
            17: "sbatax-il",
            18: "tmintax-il",
            19: "dsatax-il",
        }
        if value in counted:
            return counted[value]
        if value == 100:
            return "mitt"
        if value == 1000:
            return "elf"
        if 100 <= value < 1000:
            hundreds, remainder = divmod(value, 100)
            if hundreds == 1:
                prefix = "mitt"
            elif hundreds == 2:
                prefix = "mitejn"
            elif hundreds == 5:
                prefix = "ħames mitt"
            else:
                prefix = f"{counted[hundreds]} mija"
            return prefix if not remainder else f"{prefix} u {self._spell(remainder)}"
        return self._spell(value)

    def _replace_euro_amounts(self, text: str, render, **kwargs) -> str:
        return BaseNumberNormalizer._replace_euro_amounts(text, render, **kwargs)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        if value > self.max_value:
            return match.group()
        if 1_000_000 < value < 1_001_000:
            return match.group()
        return self._spell(value)

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return self._teens[value]
        tens = value // 10 * 10
        remainder = value % 10
        if not remainder:
            return self._tens[tens]
        return f"{self._units[remainder]} u {self._tens[tens]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        prefix = self._hundreds[hundreds]
        return prefix if not remainder else f"{prefix} u {self._under_100(remainder)}"

    def _thousands(self, value: int) -> str:
        thousands, remainder = divmod(value, 1000)
        if thousands == 100:
            prefix = "mitt elf"
        elif thousands <= 19:
            prefix = self.thousand_prefixes[thousands]
        else:
            prefix = f"{self._under_1000(thousands)} elf"
        return prefix if not remainder else f"{prefix} {self._under_1000(remainder)}"

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_1000(value)
        if value < 1_000_000:
            return self._thousands(value)
        remainder = value - 1_000_000
        prefix = "miljun"
        return prefix if not remainder else f"{prefix} {self._thousands(remainder)}"


class MalteseWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Maltese cardinals through 1,999,999 using explicit composition.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest value in the validated compositional range.
    """

    digits_to_words_normalizer_class = MalteseDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["żero"])
    max_value = 1_999_999
    _unsupported_number_prefix_words = frozenset(
        {"il", "l", "l’", "iċ", "id", "in", "ir", "is", "it", "ix", "iz", "iż"}
    )
    _unsupported_number_context_words = frozenset(
        {
            "dollar",
            "dollars",
            "ewro",
            "ewros",
            "euro",
            "euros",
            "lira",
            "liri",
        }
    )
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:[-‐‑'’][\p{L}\p{M}]+)*['’]?")

    _under_100 = {
        "żero": 0,
        "wieħed": 1,
        "tnejn": 2,
        "tlieta": 3,
        "erbgħa": 4,
        "ħamsa": 5,
        "sitta": 6,
        "sebgħa": 7,
        "tmienja": 8,
        "disgħa": 9,
        "għaxra": 10,
        "ħdax": 11,
        "tnax": 12,
        "tlettax": 13,
        "erbatax": 14,
        "ħmistax": 15,
        "sittax": 16,
        "sbatax": 17,
        "tmintax": 18,
        "dsatax": 19,
        "għoxrin": 20,
        "tletin": 30,
        "erbgħin": 40,
        "ħamsin": 50,
        "sittin": 60,
        "sebgħin": 70,
        "tmenin": 80,
        "disgħin": 90,
    }
    _unit_forms = {
        1: "wieħed",
        2: "tnejn",
        3: "tlieta",
        4: "erbgħa",
        5: "ħamsa",
        6: "sitta",
        7: "sebgħa",
        8: "tmienja",
        9: "disgħa",
    }
    _tens_forms = {
        20: "għoxrin",
        30: "tletin",
        40: "erbgħin",
        50: "ħamsin",
        60: "sittin",
        70: "sebgħin",
        80: "tmenin",
        90: "disgħin",
    }
    for _tens, _tens_word in _tens_forms.items():
        for _unit, _unit_word in _unit_forms.items():
            _under_100[f"{_unit_word} u {_tens_word}"] = _tens + _unit

    _hundred_forms = {
        1: "mija",
        2: "mitejn",
        3: "tliet mija",
        4: "erba’ mija",
        5: "ħames mija",
        6: "sitt mija",
        7: "seba’ mija",
        8: "tmien mija",
        9: "disa’ mija",
    }
    _under_1000 = dict(_under_100)
    for _hundreds, _prefix in _hundred_forms.items():
        _under_1000[_prefix] = 100 * _hundreds
        for _remainder_phrase, _remainder_value in _under_100.items():
            if _remainder_value:
                _under_1000[f"{_prefix} u {_remainder_phrase}"] = (
                    100 * _hundreds + _remainder_value
                )

    _thousand_prefix_values = {
        phrase: value * 1_000 for value, phrase in _MALTESE_THOUSAND_PREFIXES.items()
    }
    _thousand_prefix_values.update(
        {
            "elf": 1_000,
            "mitt elf": 100_000,
            # The cited civil-court judgment uses the attributive form
            # ``ħames mitt elf`` (500,000) in a million-scale amount.
            "ħames mitt elf": 500_000,
        }
    )
    _number_words = (
        {word for phrase in _under_1000 for word in phrase.split()}
        | {word for phrase in _thousand_prefix_values for word in phrase.split()}
        | {"elf", "elef", "miljun"}
    )

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Normalize case, apostrophe variants, and canonical Unicode composition."""
        word = word.lower().replace("'", "’").replace("‘", "’")
        word = word.replace("‐", "-").replace("‑", "-")
        return unicodedata.normalize("NFC", word)

    @classmethod
    def _is_joinable_gap(cls, gap: str) -> bool:
        """Allow whitespace and the glossary's comma between scale groups."""
        if cls._contains_sentence_boundary(gap):
            return False
        return bool(gap) and (
            gap.isspace() or re.fullmatch(r"\s*,\s*", gap) is not None
        )

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Permit a comma only after a complete thousand or million scale."""
        for index in range(start + 1, end):
            gap = text[matches[index - 1].end() : matches[index].start()]
            if "," not in gap:
                continue
            if re.fullmatch(r"\s*,\s*", gap) is None:
                return False
            previous = cls._normalize_word(matches[index - 1].group())
            if previous not in {"elf", "elef", "miljun"}:
                return False
        return True

    @classmethod
    def _is_number_boundary_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Treat a comma after a parsed cardinal as a list boundary."""
        gap = text[matches[end - 1].end() : matches[end].start()]
        return "," in gap or super()._is_number_boundary_in_text(
            text, matches, words, start, end
        )

    @classmethod
    def _parse_under_1000(cls, words: list[str], start: int, end: int) -> int | None:
        """Parse one exact Maltese under-thousand expression."""
        return cls._under_1000.get(" ".join(words[start:end]))

    @classmethod
    def _parse_thousands(cls, words: list[str], start: int, end: int) -> int | None:
        """Parse a sourced thousand construction and its optional remainder."""
        for split in range(start + 1, end + 1):
            prefix = cls._thousand_prefix_values.get(" ".join(words[start:split]))
            if prefix is None:
                continue
            remainder = 0 if split == end else cls._parse_under_1000(words, split, end)
            if remainder is not None:
                return prefix + remainder

        scales = [i for i in range(start, end) if words[i] in {"elf", "elef"}]
        if len(scales) != 1:
            return None
        scale = scales[0]
        if scale == start:
            if words[scale] != "elf":
                return None
            coefficient = 1
        else:
            coefficient = cls._parse_under_1000(words, start, scale)
        remainder = (
            0 if scale + 1 == end else cls._parse_under_1000(words, scale + 1, end)
        )
        if (
            coefficient is None
            or (scale > start and coefficient < 20)
            or remainder is None
        ):
            return None
        return coefficient * 1_000 + remainder

    @classmethod
    def _parse_cardinal_span(cls, words: list[str], start: int, end: int) -> int | None:
        """Parse one exact cardinal span within the validated scale range."""
        direct = cls._parse_under_1000(words, start, end)
        if direct is not None:
            # Bare ``wieħed`` can mean a person/pronoun; numeral compounds
            # still use it when the complete phrase disambiguates its role.
            if end == start + 1 and words[start] == "wieħed":
                return None
            return direct

        if words[start] == "miljun":
            if end == start + 1:
                return 1_000_000
            remainder_start = start + 1
            has_additive_linker = words[remainder_start] == "u"
            if has_additive_linker:
                remainder_start += 1
            remainder = cls._parse_thousands(words, remainder_start, end)
            if has_additive_linker and (remainder is None or remainder < 1_000):
                # A Maltese court judgment independently attests
                # ``miljun u ħames mitt elf`` (1,500,000). Keep this
                # linker rule limited to a complete thousand group; the
                # available source does not validate ``miljun u`` plus a
                # sub-thousand remainder.
                return None
            return 1_000_000 + remainder if remainder is not None else None

        direct_thousands = cls._thousand_prefix_values.get(" ".join(words[start:end]))
        if direct_thousands is not None:
            return direct_thousands
        return cls._parse_thousands(words, start, end)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Match the longest valid Maltese cardinal span."""
        # Bound longest-match attempts to one connected numeric phrase. The
        # base scanner also supplies later ordinary sentence words, which
        # otherwise make every numeral rescan the rest of the sentence.
        phrase_end = start
        while phrase_end < len(words) and (
            cls._is_number_word(words[phrase_end])
            or cls._is_number_linker(words[phrase_end])
        ):
            phrase_end += 1
        for end in range(phrase_end, start, -1):
            value = cls._parse_cardinal_span(words, start, end)
            if value is None:
                continue
            if value > cls.max_value or 1_000_000 < value < 1_001_000:
                continue
            return value, end
        return None

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Recognize tokens which may belong to a Maltese number phrase."""
        return word in cls._number_words

    @classmethod
    def _is_number_linker(cls, word: str) -> bool:
        """Recognize Maltese ``u`` when it links numeric components."""
        return word == "u"
