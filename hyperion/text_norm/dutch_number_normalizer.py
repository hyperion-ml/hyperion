"""Dutch nonnegative cardinal integers, based on num2words rules.

References and independent examples:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_NL.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_nl.py
https://taalportaal.org/taalportaal/topic/pid/topic-13998813299103445
https://www.dutchacademyeindhoven.nl/learn-dutch-online/dutch-for-beginners/dutch-numbers/

Digit-to-words supports ungrouped integers from zero through
999,999,999,999. Word-to-digits remains bounded at 999,999,999. It also
supports negative cardinals, comma decimals, percentages, and scientific
notation. Scientific percentages append ``procent`` without evaluating the
exponent; currency-attached scientific percentages remain unchanged.
Digit-to-words also supports explicitly marked EUR amounts with
up to two fractional digits, and explicitly coded AWG, USD, and XCG amounts
with up to two fractional digits. Explicit unary positive signs on those
currency amounts use ``plus`` as a deterministic scoring convention. Decimal
digits are spoken individually to retain
precision and zeros; this convention is independently exemplified by Dutch
Taaladvies and Taalportaal.
https://taaladvies.net/komma-of-punt-bij-decimale-getallen/
https://taalportaal.org/taalportaal/topic/pid/topic-13998813299103445
https://taaladvies.net/euro-of-eur-of-euroteken/
https://taalportaal.org/taalportaal/topic/pid/topic-14286558771861111
https://anw.ivdnt.org/article/maal
https://www.cbvs.sr/financieel-systeem/munten-en-biljetten-in-circulatie
https://gov.sr/wp-content/uploads/2023/10/VOORUIT-MET-REKENEN-1-Leerjr-7.pdf
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


def _with_dutch_positive_sign(words: str, sign: str) -> str:
    """Retain an explicit unary positive sign in Dutch scoring text."""
    return f"plus {words}" if sign == "+" else words


_DUTCH_UNITS = (
    "nul",
    "een",
    "twee",
    "drie",
    "vier",
    "vijf",
    "zes",
    "zeven",
    "acht",
    "negen",
    "tien",
    "elf",
    "twaalf",
    "dertien",
    "veertien",
    "vijftien",
    "zestien",
    "zeventien",
    "achttien",
    "negentien",
)
_DUTCH_TENS = {
    2: "twintig",
    3: "dertig",
    4: "veertig",
    5: "vijftig",
    6: "zestig",
    7: "zeventig",
    8: "tachtig",
    9: "negentig",
}


def _dutch_under_hundred(value: int) -> str:
    if value < 20:
        return _DUTCH_UNITS[value]
    tens, unit = divmod(value, 10)
    if not unit:
        return _DUTCH_TENS[tens]
    unit_word = "een" if unit == 1 else _DUTCH_UNITS[unit]
    conjunction = "ën" if unit_word.endswith("e") else "en"
    return unit_word + conjunction + _DUTCH_TENS[tens]


def _dutch_under_thousand(value: int) -> str:
    hundreds, remainder = divmod(value, 100)
    if not hundreds:
        return _dutch_under_hundred(remainder)
    prefix = "honderd" if hundreds == 1 else _DUTCH_UNITS[hundreds] + "honderd"
    return prefix + (_dutch_under_hundred(remainder) if remainder else "")


_DUTCH_UNDER_THOUSAND = {_dutch_under_thousand(value): value for value in range(1000)}


class DutchDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Dutch cardinals and explicit EUR, SRD, AWG, USD, and XCG amounts.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_NUMBER = (
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*\s*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _units = _DUTCH_UNITS
    _tens = _DUTCH_TENS
    _NUMERIC_ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<value>\p{Nd}{1,2})"
        r"(?P<suffix>e|de|ste)(?![\p{L}\p{M}\p{N}\p{Pc}]|[+\-−]\p{Nd})"
    )
    _SCALED_EURO_NUMBER = (
        r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)" r"(?:,\p{Nd}+)?"
    )
    _SRD_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>SRD)\s*"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>"
        r"(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)|(?P<suffix_amount>"
        r"(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)\s*(?P<suffix>SRD))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _SRD_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"(?:[+\-−]\s*)*SRD\s*[+\-−]*\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*"
        r"(?:[eE][+\-−]?\p{Nd}+)?|"
        r"(?:[+\-−]\s*)*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*"
        r"(?:[eE][+\-−]?\p{Nd}+)?\s*SRD"
        r")(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _REGIONAL_CURRENCY_NAMES = {
        "AWG": ("Arubaanse florin", "Arubaanse florins", False),
        "USD": ("Amerikaanse dollar", "Amerikaanse dollars", False),
        "XCG": ("Caribische gulden", "Caribische gulden", True),
    }
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:EUR|€|SRD|USD|US\$|AWG|XCG)"
        rf"\s*[+\-−]?\s*{_SCIENTIFIC_NUMBER}|[+\-−]?{_SCIENTIFIC_NUMBER}"
        r"\s*(?:EUR|€|SRD|USD|US\$|AWG|XCG))%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _REGIONAL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>AWG|USD|XCG)\s*"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>"
        r"(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)|(?P<suffix_amount>"
        r"(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)\s*(?P<suffix>AWG|USD|XCG))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _REGIONAL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"(?:[+\-−]\s*)*(?:AWG|USD|XCG)\s*[+\-−]*\s*\p{Nd}+"
        r"(?:[.,:/+\-−]\p{Nd}+)*|"
        r"(?:[+\-−]\s*)*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*"
        r"(?:AWG|USD|XCG))(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _SCALED_EURO_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>EUR|€)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_SCALED_EURO_NUMBER})\s*"
        r"(?P<prefix_scale>miljoen|miljard)(?:\s+euro)?|"
        rf"(?P<suffix_amount>{_SCALED_EURO_NUMBER})\s*"
        r"(?P<suffix_scale>miljoen|miljard)\s*"
        r"(?P<suffix>EUR|€|euro))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _SCALED_EURO_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?(?:EUR|€)\s*[+\-−]?\s*\p{Nd}+(?:[., \u00a0\u202f]\p{Nd}+)*\s*"
        r"(?:miljoen(?:en)?|miljard(?:en)?|biljoen(?:en)?|biljard(?:en)?|"
        r"triljoen(?:en)?|billion(?:s)?)(?:\s+euro)?|"
        r"[+\-−]?\s*\p{Nd}+(?:[., \u00a0\u202f]\p{Nd}+)*\s*"
        r"(?:miljoen(?:en)?|miljard(?:en)?|biljoen(?:en)?|biljard(?:en)?|"
        r"triljoen(?:en)?|billion(?:s)?)\s*(?:EUR|€|euro))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Convert supported integer tokens in text.

        Args:
            text: Text containing integer tokens.

        Returns:
            Text with supported integer tokens spelled in Dutch.
        """
        text = self._replace_numeric_ordinals(text)
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            r"EUR|€|SRD|USD|US\$|euro",
            scale_pattern=r"miljoen(?:en)?|miljard(?:en)?|biljoen(?:en)?|biljard(?:en)?|triljoen(?:en)?|billion(?:s)?",
        )
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=lambda token: (
                self._scientific_components(token) is not None
                or self._is_supported_scientific_percentage(token)
                or self._is_supported_srd_amount(token)
                or self._is_supported_regional_amount(token)
                or self._is_supported_scaled_euro_amount(token)
                or BaseNumberNormalizer._is_supported_euro_amount(
                    token,
                    max_value=self.max_value,
                    decimal_separator=",",
                    grouping_separators=(".", " ", "\u00a0", "\u202f"),
                    allow_positive_sign=True,
                )
                or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                    token,
                    max_value=self.max_value,
                    decimal_separators=(",",),
                    grouping_separators=(".",),
                    ambiguous_three_digit_fraction=False,
                )
            ),
            currency_markers=("*",),
            additional_pattern=self._additional_currency_candidate_pattern(),
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_srd_amounts(text)
        text = self._replace_regional_amounts(text)
        text = self._replace_scaled_euro_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="plus",
        )
        text = self._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="komma",
            negative_word="min",
            percent_words=" procent",
            fractional_reading="cardinal",
            grouping_separators=(".",),
            ambiguous_three_digit_fraction=False,
        )
        return self.restore_protected_numbers(text, protected)

    def _replace_numeric_ordinals(self, text: str) -> str:
        """Expand Dutch ordinal abbreviations for values from 1 through 99.

        The Dutch spelling guidance accepts the compact ``-e`` form (for
        example, ``1e``) and the longer ``-de``/``-ste`` forms. The longer
        forms are accepted only when they agree with the ordinal ending
        generated by the Dutch ordinal rules used here.
        """

        def replace(match: regex.Match[str]) -> str:
            raw_value = match.group("value")
            value = int(raw_value)
            if value == 0 or (len(raw_value) > 1 and raw_value.startswith("0")):
                return match.group()
            suffix = match.group("suffix").casefold()
            valid_suffixes = {"e"}
            if value == 1:
                valid_suffixes.add("ste")
            elif value in {2, 3}:
                valid_suffixes.add("de")
            elif value == 8:
                valid_suffixes.add("ste")
            elif value >= 20:
                valid_suffixes.add("ste")
            else:
                valid_suffixes.add("de")
            if suffix not in valid_suffixes:
                return match.group()
            if value == 1:
                return "eerste"
            if value == 2:
                return "tweede"
            if value == 3:
                return "derde"
            cardinal = self._spell(value)
            if value >= 20 or value == 8:
                return cardinal + "ste"
            return cardinal + "de"

        return self._NUMERIC_ORDINAL_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        return (
            match is not None
            and cls._scientific_components(match.group("number")) is not None
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render Dutch scientific percentages without evaluating exponents."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_percentage(token):
                return token
            number = match.group("number")
            scientific = regex.fullmatch(rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", number)
            if scientific is None:
                return token
            return f"{self._replace_scientific(scientific)} procent"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("," + fraction if fraction else "")
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="komma",
            negative_word="",
            percent_words="",
            fractional_reading="cardinal",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )
        exponent_words = self._spell(int(exponent))
        if sign in {"-", "−"}:
            words = "min " + words
        elif sign == "+":
            words = "plus " + words
        if exponent_sign in {"-", "−"}:
            exponent_words = "min " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "plus " + exponent_words
        return f"{words} maal tien tot de macht {exponent_words}"

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render an explicitly identified euro amount in Dutch."""
        words = f"{self._spell(value)} euro"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cent_words = f"{self._spell(cents)} cent"
                words = f"{words} en {cent_words}"
        return f"min {words}" if negative else words

    @classmethod
    def _parse_scaled_euro_amount(
        cls, token: str
    ) -> tuple[int, str | None, bool, bool] | None:
        """Parse a marked Dutch euro amount with an exact million/milliard scale."""
        match = cls._SCALED_EURO_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return None
        raw = match.group("prefix_amount") or match.group("suffix_amount")
        scale = match.group("prefix_scale") or match.group("suffix_scale")
        parsed = BaseNumberNormalizer._parse_euro_amount(
            raw,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            max_fraction_digits=18,
        )
        if parsed is None:
            return None
        whole, fractional = parsed
        fractional_digits = "".join(str(int(char)) for char in (fractional or ""))
        if len(fractional_digits) > 18:
            return None
        scale_value = 1_000_000 if scale.casefold() == "miljoen" else 1_000_000_000
        precision = 10 ** len(fractional_digits)
        scaled_cents_numerator = (
            (whole * precision + int(fractional_digits or "0")) * scale_value * 100
        )
        if scaled_cents_numerator % precision:
            return None
        total_cents = scaled_cents_numerator // precision
        major, minor = divmod(total_cents, 100)
        if major > cls.max_value:
            return None
        minor_text = f"{minor:02d}" if minor else None
        sign = match.group("sign_before") or match.group("sign_after") or ""
        return major, minor_text, sign in {"-", "−"}, sign == "+"

    @classmethod
    def _is_supported_scaled_euro_amount(cls, token: str) -> bool:
        return cls._parse_scaled_euro_amount(token) is not None

    def _replace_scaled_euro_amounts(self, text: str) -> str:
        """Expand explicitly identified Dutch euro amounts using large scales."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_scaled_euro_amount(match.group())
            if parsed is None:
                return match.group()
            value, fraction, negative, positive = parsed
            words = self._render_euro_amount(value, fraction, negative)
            return f"plus {words}" if positive else words

        return self._SCALED_EURO_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_srd_amount(cls, token: str) -> bool:
        """Check an explicit SRD amount using Dutch decimal-comma syntax."""
        match = cls._SRD_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return (
            BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f", "'", "’"),
            )
            is not None
        )

    def _replace_srd_amounts(self, text: str) -> str:
        """Render explicit Surinamese dollar amounts in Dutch."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_srd_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=self.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f", "'", "’"),
            )
            cents = int(fraction.ljust(2, "0")) if fraction is not None else 0
            words = f"{self._spell(value)} Surinaamse dollar"
            if cents:
                cent_words = f"{self._spell(cents)} cent"
                words = f"{words} en {cent_words}"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                return f"min {words}"
            return _with_dutch_positive_sign(words, sign)

        return self._SRD_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_regional_amount(cls, token: str) -> bool:
        """Check an explicitly identified AWG, USD, or XCG amount."""
        match = cls._REGIONAL_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return (
            BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f", "'", "’"),
            )
            is not None
        )

    def _replace_regional_amounts(self, text: str) -> str:
        """Render explicitly coded dollar, florin, and Caribbean-guilder amounts."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_regional_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=self.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f", "'", "’"),
            )
            code = (match.group("prefix") or match.group("suffix")).upper()
            singular, plural, invariant = self._REGIONAL_CURRENCY_NAMES[code]
            unit = singular if value == 1 or invariant else plural
            words = f"{self._spell(value)} {unit}"
            if fraction is not None:
                cents = int(fraction.ljust(2, "0"))
                if cents:
                    words = f"{words} en {self._spell(cents)} cent"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                return f"min {words}"
            return _with_dutch_positive_sign(words, sign)

        return self._REGIONAL_AMOUNT_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Pass supported Dutch decimal and percent literals to the renderer."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=lambda token: (
                DutchDigitsToWordsNumberNormalizer._scientific_components(token)
                is not None
                or DutchDigitsToWordsNumberNormalizer._is_supported_scientific_percentage(
                    token
                )
                or DutchDigitsToWordsNumberNormalizer._is_supported_srd_amount(token)
                or DutchDigitsToWordsNumberNormalizer._is_supported_regional_amount(
                    token
                )
                or DutchDigitsToWordsNumberNormalizer._is_supported_scaled_euro_amount(
                    token
                )
                or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                    token,
                    max_value=999_999_999_999,
                    decimal_separators=(",",),
                    grouping_separators=(".",),
                    ambiguous_three_digit_fraction=False,
                )
                or BaseNumberNormalizer._is_supported_euro_amount(
                    token,
                    max_value=DutchDigitsToWordsNumberNormalizer.max_value,
                    decimal_separator=",",
                    grouping_separators=(".", " ", "\u00a0", "\u202f"),
                    allow_positive_sign=True,
                )
            ),
            additional_pattern=DutchDigitsToWordsNumberNormalizer._additional_currency_candidate_pattern(),
        )

    @classmethod
    def _additional_currency_candidate_pattern(cls) -> regex.Pattern:
        """Match complete candidate amounts for currencies requiring validation."""
        return regex.compile(
            rf"(?:{cls._SRD_CANDIDATE_PATTERN.pattern}|"
            rf"{cls._REGIONAL_CANDIDATE_PATTERN.pattern}|"
            rf"{cls._SCALED_EURO_CANDIDATE_PATTERN.pattern}|"
            rf"{cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern})",
            flags=cls._SRD_CANDIDATE_PATTERN.flags
            | cls._REGIONAL_CANDIDATE_PATTERN.flags
            | cls._SCALED_EURO_CANDIDATE_PATTERN.flags
            | cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags,
        )

    def _under_hundred(self, value: int) -> str:
        if value < 20:
            return self._units[value]
        tens, unit = divmod(value, 10)
        if not unit:
            return self._tens[tens]
        unit_word = "een" if unit == 1 else self._units[unit]
        conjunction = "ën" if unit_word.endswith("e") else "en"
        return unit_word + conjunction + self._tens[tens]

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = "honderd" if hundreds == 1 else self._units[hundreds] + "honderd"
        return prefix + (self._under_hundred(remainder) if remainder else "")

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = (
                "duizend"
                if thousands == 1
                else self._under_thousand(thousands) + "duizend"
            )
            if 0 < remainder < 10:
                # E-ANS notes that ``duizend en een`` can mean either exactly
                # 1,001 or an unspecified large quantity. Use ``duizend een``
                # for the exact count, and keep the ambiguous wording intact
                # in the forward parser below.
                if thousands == 1 and remainder == 1:
                    return prefix + " een"
                return prefix + " en " + self._under_thousand(remainder)
            return prefix + (self._under_thousand(remainder) if remainder else "")
        if value < 1_000_000_000:
            millions, remainder = divmod(value, 1_000_000)
            prefix = (
                "een miljoen"
                if millions == 1
                else self._under_thousand(millions) + " miljoen"
            )
            if remainder:
                prefix += " " + self._spell(remainder)
            return prefix
        billions, remainder = divmod(value, 1_000_000_000)
        prefix = (
            "een miljard"
            if billions == 1
            else self._under_thousand(billions) + " miljard"
        )
        if remainder:
            prefix += " " + self._spell(remainder)
        return prefix


class DutchWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert Dutch cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
    """

    digits_to_words_normalizer_class = DutchDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["nul"])
    max_value = 999_999_999
    _unsupported_number_prefix_words = frozenset({"min", "minus", "negatief"})
    _unsupported_number_context_words = frozenset(
        {
            "komma",
            "punt",
            "procent",
            "euro",
            "cent",
            "derde",
            "derden",
            "helft",
            "kwart",
            "dollar",
            "dollars",
            "gulden",
        }
    )
    _NUMBER_WORDS = set(_DUTCH_UNDER_THOUSAND) | {"duizend", "miljoen"}

    @classmethod
    def _parse_compact(cls, word: str) -> int | None:
        """Parse Dutch unit/tens, hundred, or thousand compounds."""
        if word == "een":
            return None
        if word in _DUTCH_UNDER_THOUSAND:
            return _DUTCH_UNDER_THOUSAND[word]
        if word.startswith("duizend"):
            suffix = word[len("duizend") :]
            remainder = 0 if not suffix else _DUTCH_UNDER_THOUSAND.get(suffix)
            return None if remainder is None else 1000 + remainder
        position = word.find("duizend")
        if position > 0:
            coefficient = _DUTCH_UNDER_THOUSAND.get(word[:position])
            suffix = word[position + len("duizend") :]
            remainder = 0 if not suffix else _DUTCH_UNDER_THOUSAND.get(suffix)
            if coefficient is not None and coefficient >= 2 and remainder is not None:
                return coefficient * 1000 + remainder
        return None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        word = words[start]
        if start + 1 < len(words) and words[start + 1] == "miljoen":
            # "een" is ambiguous by itself but unambiguous as a scale
            # coefficient in "een miljoen".
            coefficient = 1 if word == "een" else _DUTCH_UNDER_THOUSAND.get(word)
            if coefficient is None or coefficient < 1:
                return None
            value = coefficient * 1_000_000
            end = start + 2
            if end < len(words):
                # ``een`` is ambiguous as a standalone article, but after a
                # million-scale group it can be the units remainder (for
                # example, ``een miljoen een`` for 1,000,001).
                if words[end] == "een":
                    value += 1
                    end += 1
                else:
                    remainder = cls._parse_number_words(words, end)
                    if remainder is not None:
                        # A million-scale group may be followed by a lower
                        # remainder, but never another million-scale group.
                        # Also reject leftover adjacent number words so a
                        # malformed run is not partially consumed.
                        if remainder[0] >= 1_000_000 or (
                            remainder[1] < len(words)
                            and cls._is_number_word(words[remainder[1]])
                        ):
                            return None
                        value += remainder[0]
                        end = remainder[1]
            return (value, end) if value <= cls.max_value else None

        compact = cls._parse_compact(word)
        if compact is None:
            return None
        end = start + 1
        # Dutch scale compounds may be followed by a separate lower group,
        # e.g. ``tweeduizend tweeëntwintig``. Do not add arbitrary adjacent
        # numeral groups; only a validated thousand compound licenses this.
        if compact >= 1000:
            if end + 1 < len(words) and words[end] == "en":
                remainder = _DUTCH_UNDER_THOUSAND.get(words[end + 1])
                if remainder is not None and 0 < remainder < 10:
                    compact += remainder
                    end += 2
            elif end < len(words):
                remainder = _DUTCH_UNDER_THOUSAND.get(words[end])
                if remainder is not None:
                    compact += remainder
                    end += 1
        return compact, end

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS or word.endswith("duizend")

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        # Standalone "een" is also the common indefinite article. It is only
        # interpreted numerically in compounds or before a scale noun.
        return word != "een" and cls._is_number_word(word)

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
        # E-ANS distinguishes exact ``duizend en een`` from the hyphenated
        # idiom ``duizend-en-een`` ('a great many'). The shared tokenizer
        # splits at hyphens, so reject the first token to avoid rewriting only
        # the thousand part of that idiom.
        if words[start] == "duizend" and start + 2 < len(words):
            first_gap = text[matches[start].end() : matches[start + 1].start()]
            second_gap = text[matches[start + 1].end() : matches[start + 2].start()]
            if (
                "-" in first_gap
                and words[start + 1] == "en"
                and "-" in second_gap
                and words[start + 2] == "een"
            ):
                return False
        return True
