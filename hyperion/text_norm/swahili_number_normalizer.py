"""Swahili cardinal integers using standard East African number words.

References:
https://www.langmedia.fivecolleges.edu/resources/tanzania/basic-communications/numbers
https://nulib-oer.github.io/swahili/topics/numbers/
https://www.ugent.be/lw/nl/toekomstige-student/infomomenten/infodag/cursussen/afri/swahili_i_-_ii-pdf/%40%40download/file/Swahili_I_%26_II.pdf
https://www.tepu.co.tz/images/books/4/book8415php2c0YuF.pdf
https://docs.steinhardt.nyu.edu/pdfs/metrocenter/atn293/msmath/middle_school_6-8_math_swahili.pdf
https://www.ncdc.go.ug/wp-content/uploads/2024/02/Kiswahili-Textbook.pdf
https://swahili-dictionary.com/swahili-english/kipeo_kipeo
https://unicode.org/cldr/charts/49/summary/sw.html
https://www.bot.go.tz/Currency?lang=sw
https://kiswahili.ku.edu/sites/kiswahili/files/documents/lessons/Lesson%201-10/all.pdf
https://www.swahilipod101.com/lesson/3minute-swahili-11-how-to-read-prices
https://boss.gov.ss/exchange-rates/
https://hist.hse.ru/data/2021/06/13/1440903528/Kamusi%20ya%20Kiswahili%20-%20Kiingereza.pdf
https://time.luft.co.jp/sw/currency/africa/malawi/
https://time.luft.co.jp/sw/currency/africa/zambia/
https://malawilii.org/akn/mw/act/1989/8/eng%402014-12-31
https://www.boz.zm/currency/currency-history

Supports cardinal integers through 999,999,999,999, period decimals, negative
and positive numbers, percentages, and base-ten scientific notation. Explicit KES, TZS, and
USD amounts accept up to two fractional digits and use ``senti``. MWK and ZMW
amounts also accept up to two fractional digits, using ``tambala`` and
``ngwee`` respectively. Explicit UGX, RWF, BIF, CDF, KMF, MZN, SOS, and SSP
amounts are supported only as whole units. UGX also accepts attested
``milioni`` and ``bilioni`` phrases in currency-name/scale/coefficient order.
Currencies without a validated Swahili subunit name remain whole-unit only. Subunit-only
amounts retain a zero major-unit phrase to preserve the explicit currency.
KSh/KSH and TSh/TSH are qualified aliases for KES and TZS, and US$ is an alias
for USD.
Other currencies and unqualified ``$``/``Sh`` symbols are preserved. Positive
signs use the source-attested ``chanya`` prefix; its placement on currency and
percentage phrases is a deterministic scoring convention. Standalone
numeral forms are used; noun-class agreement is not inferred, and country
currency is never inferred from the language.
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


class SwahiliDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Swahili cardinals and numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _units = (
        "sifuri",
        "moja",
        "mbili",
        "tatu",
        "nne",
        "tano",
        "sita",
        "saba",
        "nane",
        "tisa",
    )
    _tens = {
        2: "ishirini",
        3: "thelathini",
        4: "arobaini",
        5: "hamsini",
        6: "sitini",
        7: "sabini",
        8: "themanini",
        9: "tisini",
    }
    _CURRENCY_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix>USD|US\$|KES|KSh|TZS|TSh|UGX|RWF|BIF|CDF|KMF|MZN|SOS|SSP|MWK|ZMW)\s*"
        r"(?P<prefix_amount>(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}{1,2})?)\s*"
        r"(?P<suffix>USD|US\$|KES|KSh|TZS|TSh|UGX|RWF|BIF|CDF|KMF|MZN|SOS|SSP|MWK|ZMW))"
        r"(?!\s*(?:milioni|bilioni|million|millions|billion|billions|trilioni|trillions))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _SCALED_CURRENCY_SCALES = r"(?:milioni|bilioni)"
    _SCALED_CURRENCY_CANDIDATE_SCALES = (
        r"(?:milioni|bilioni|million|millions|billion|billions|trilioni|trillions)"
    )
    _SCALED_CURRENCY_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?:(?P<ugx_marker>UGX|Shilingi\s+za\s+Uganda(?:\s*\(UGX\))?)\s*"
        rf"(?P<ugx_scale>{_SCALED_CURRENCY_SCALES})\s*"
        r"(?P<ugx_amount>\p{Nd}+)|"
        r"(?P<prefix>USD|US\$|KES|KSh|TZS|TSh)\s*"
        r"(?P<prefix_amount>\p{Nd}+(?:\.\p{Nd}{1,2})?)\s*"
        rf"(?P<prefix_scale>{_SCALED_CURRENCY_SCALES})|"
        r"(?P<suffix_amount>\p{Nd}+(?:\.\p{Nd}{1,2})?)\s*"
        rf"(?P<suffix_scale>{_SCALED_CURRENCY_SCALES})\s*"
        r"(?P<suffix>USD|US\$|KES|KSh|TZS|TSh))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_SCALED_CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:(?:UGX|Shilingi\s+za\s+Uganda(?:\s*\(UGX\))?)\s*"
        rf"{_SCALED_CURRENCY_CANDIDATE_SCALES}\s*(?:\p{{Nd}}{{1,3}}(?:,\p{{Nd}}{{3}})+|\p{{Nd}}+)(?:\.\p{{Nd}}+)?|"
        r"(?:USD|US\$|KES|KSh|TZS|TSh|UGX|RWF|BIF|CDF|KMF|MZN|SOS|SSP|MWK|ZMW)\s*"
        r"\p{Nd}+(?:\.\p{Nd}+)?\s*"
        rf"{_SCALED_CURRENCY_CANDIDATE_SCALES}|"
        r"\p{Nd}+(?:\.\p{Nd}+)?\s*"
        rf"{_SCALED_CURRENCY_CANDIDATE_SCALES}\s*(?:USD|US\$|KES|KSh|TZS|TSh|UGX|RWF|BIF|CDF|KMF|MZN|SOS|SSP|MWK|ZMW))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)(?:(?:USD|US\$|KES|KSh|TZS|TSh|UGX|RWF|BIF|CDF|KMF|MZN|SOS|SSP|MWK|ZMW|Sh)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:USD|US\$|KES|KSh|TZS|TSh|UGX|RWF|BIF|CDF|KMF|MZN|SOS|SSP|MWK|ZMW|Sh))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _MALFORMED_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"[eE][+\-−]?(?!\p{Nd})"
    )
    _MALFORMED_SIGN_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]{2,}\s*(?:(?:USD|US\$|KES|KSh|TZS|TSh|UGX|RWF|BIF|CDF|KMF|MZN|SOS|SSP|MWK|ZMW)\s*)?"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*(?:\s*(?:USD|US\$|KES|KSh|TZS|TSh|UGX|RWF|BIF|CDF|KMF|MZN|SOS|SSP|MWK|ZMW))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_EXPRESSION_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?"
        r"(?:\s+[+\-−*/×÷=]\s+[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?)+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _PERCENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−\p{Sc}])"
        r"(?P<sign>[+\-−]?)(?P<number>\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"\s*(?P<percent>%|％)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _CURRENCY_NAMES = {
        "KES": ("shilingi ya Kenya", "shilingi za Kenya", "senti"),
        "TZS": ("shilingi ya Tanzania", "shilingi za Tanzania", "senti"),
        "UGX": ("shilingi ya Uganda", "shilingi za Uganda", None),
        "RWF": ("faranga ya Rwanda", "faranga za Rwanda", None),
        "BIF": ("faranga ya Burundi", "faranga za Burundi", None),
        "CDF": ("faranga ya Kongo", "faranga za Kongo", None),
        "USD": ("dola ya Marekani", "dola za Marekani", "senti"),
        "KMF": ("faranga ya Komoro", "faranga za Komoro", None),
        "MZN": ("metikali ya Msumbiji", "metikali za Msumbiji", None),
        "SOS": ("shilingi ya Somalia", "shilingi za Somalia", None),
        "SSP": ("pauni ya Sudan Kusini", "pauni za Sudan Kusini", None),
        "MWK": ("kwacha ya Malawi", "kwacha za Malawi", "tambala"),
        "ZMW": ("kwacha ya Zambia", "kwacha za Zambia", "ngwee"),
    }
    _CURRENCY_ALIASES = {"KSH": "KES", "TSH": "TZS", "US$": "USD"}

    @classmethod
    def _currency_code(cls, marker: str) -> str:
        """Resolve a validated country-specific currency marker to its code."""
        marker = marker.upper()
        return cls._CURRENCY_ALIASES.get(marker, marker)

    def __call__(self, text: str) -> str:
        """Convert supported Swahili numeric expressions in text.

        Args:
            text: Text containing numeric expressions or cardinal integers.

        Returns:
            Text with supported numeric expressions spelled in Swahili.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_scaled_currency_amounts(text)
        text = self._replace_currency_amounts(text)
        text = self._replace_percentages(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            negative_word="hasi",
            positive_word="chanya",
            decimal_word="nukta",
            percent_words="",
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Check supported integer, decimal, percent, and currency expressions."""
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer, _, _, _ = scientific
            return not (len(integer) > 1 and integer.startswith("0"))
        if (
            cls._is_supported_scaled_currency_amount(token)
            or cls._is_supported_currency_amount(token)
            or cls._is_supported_percent(token)
        ):
            return True
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse an ungrouped base-ten scientific literal."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render scientific notation without evaluating its exponent."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        if len(integer) > 1 and integer.startswith("0"):
            return match.group()
        mantissa_text = ("-" if sign in {"-", "−"} else "") + integer
        if fraction:
            mantissa_text += "." + fraction
        mantissa = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa_text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="nukta",
            negative_word="hasi",
            percent_words="",
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "hasi " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "chanya " + exponent_words
        if sign == "+":
            mantissa = "chanya " + mantissa
        return f"{mantissa} mara kumi kipeo cha {exponent_words}"

    @classmethod
    def _is_supported_percent(cls, token: str) -> bool:
        match = cls._PERCENT_PATTERN.fullmatch(token)
        if match is None:
            return False
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            (match.group("sign") or "") + match.group("number"),
            max_value=cls.max_value,
            decimal_separators=(".",),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        )

    @classmethod
    def _parse_currency_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse an ungrouped period-decimal amount exactly."""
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
                str(unicodedata.decimal(char)) for group in groups for char in group
            )
            fraction = (
                "".join(str(unicodedata.decimal(char)) for char in fraction_text)
                if decimal_mark
                else None
            )
        except (TypeError, ValueError):
            return None
        if not integer_digits or (
            len(integer_digits) > 1 and integer_digits.startswith("0")
        ):
            return None
        value = int(integer_digits)
        if value > cls.max_value:
            return None
        return value, fraction

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        match = cls._CURRENCY_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        currency = cls._currency_code(match.group("prefix") or match.group("suffix"))
        parsed = cls._parse_currency_amount(amount)
        if parsed is None:
            return False
        _, fraction = parsed
        # Only currencies with a sourced Swahili subunit name accept decimals.
        return cls._CURRENCY_NAMES[currency][2] is not None or fraction is None

    @classmethod
    def _is_supported_scaled_currency_amount(cls, token: str) -> bool:
        """Validate sourced explicit currency amounts followed by a scale."""
        match = cls._SCALED_CURRENCY_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        currency = (
            "UGX"
            if match.group("ugx_marker")
            else cls._currency_code(match.group("prefix") or match.group("suffix"))
        )
        if currency not in {"KES", "TZS", "USD", "UGX"}:
            return False
        amount = (
            match.group("ugx_amount")
            or match.group("prefix_amount")
            or match.group("suffix_amount")
        )
        parsed = cls._parse_currency_amount(amount)
        if parsed is None:
            return False
        value, fraction = parsed
        scale = (
            match.group("ugx_scale")
            or match.group("prefix_scale")
            or match.group("suffix_scale")
        )
        multiplier = 1_000_000 if scale.casefold() == "milioni" else 1_000_000_000
        fractional_digits = fraction or ""
        denominator = 10 ** len(fractional_digits)
        scaled_numerator = (
            value * denominator + int(fractional_digits or "0")
        ) * multiplier
        return scaled_numerator <= cls.max_value * denominator

    @classmethod
    def _replace_scaled_currency_amounts(cls, text: str) -> str:
        """Render explicitly marked KES/TZS/USD and sourced UGX scale forms."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not cls._is_supported_scaled_currency_amount(token):
                return token
            amount = (
                match.group("ugx_amount")
                or match.group("prefix_amount")
                or match.group("suffix_amount")
            )
            scale = (
                match.group("ugx_scale")
                or match.group("prefix_scale")
                or match.group("suffix_scale")
            )
            currency = (
                "UGX"
                if match.group("ugx_marker")
                else cls._currency_code(match.group("prefix") or match.group("suffix"))
            )
            value, fraction = cls._parse_currency_amount(amount) or (0, None)
            number_words = cls()._spell(value)
            if fraction:
                number_words += " nukta " + " ".join(
                    cls._units[int(digit)] for digit in fraction
                )
            plural_currency = cls._CURRENCY_NAMES[currency][1]
            words = f"{plural_currency} {scale.lower()} {number_words}"
            sign = match.group("sign") or ""
            if sign in {"-", "−"}:
                words = "hasi " + words
            elif sign == "+":
                words = "chanya " + words
            return words

        return cls._SCALED_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_currency_amounts(cls, text: str) -> str:
        """Render explicitly identified currency codes in Swahili."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_currency_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = cls._parse_currency_amount(amount)
            assert parsed is not None
            value, fraction = parsed
            currency = cls._currency_code(
                match.group("prefix") or match.group("suffix")
            )
            singular, plural, minor_unit = cls._CURRENCY_NAMES[currency]
            if minor_unit is None:
                words = f"{singular if value == 1 else plural} {cls()._spell(value)}"
                if match.group("sign") in {"-", "−"}:
                    words = "hasi " + words
                elif match.group("sign") == "+":
                    words = "chanya " + words
                return words
            cents = int(fraction.ljust(2, "0")) if fraction else 0
            parts = []
            currency_name = singular if value == 1 else plural
            # Retain the explicitly identified currency even for a fractional
            # amount below one major unit.
            parts.append(currency_name + " " + cls()._spell(value))
            if cents:
                parts.append(minor_unit + " " + cls()._spell(cents))
            words = " na ".join(parts)
            if match.group("sign") in {"-", "−"}:
                words = "hasi " + words
            elif match.group("sign") == "+":
                words = "chanya " + words
            return words

        return cls._CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_percentages(cls, text: str) -> str:
        """Render percentages using Swahili's prefix ``asilimia`` construction."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not cls._is_supported_percent(token):
                return token
            number = match.group("number")
            sign = match.group("sign") or ""
            spoken = BaseNumberNormalizer._replace_decimal_percent_expressions(
                number,
                cls()._spell,
                max_value=cls.max_value,
                decimal_separator=".",
                negative_word="",
                decimal_word="nukta",
                percent_words="",
                fractional_reading="digits",
                ambiguous_three_digit_fraction=False,
            )
            sign_word = (
                "hasi " if sign in {"-", "−"} else "chanya " if sign == "+" else ""
            )
            return sign_word + "asilimia " + spoken

        return cls._PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Keep supported numbers available and shield unsupported expressions."""
        additional = regex.compile(
            rf"(?:{cls._UNSUPPORTED_SCALED_CURRENCY_PATTERN.pattern}|"
            rf"{cls._SCALED_CURRENCY_AMOUNT_PATTERN.pattern}|"
            rf"{cls._UNSUPPORTED_CURRENCY_PATTERN.pattern}|"
            rf"{cls._CURRENCY_AMOUNT_PATTERN.pattern}|"
            rf"{cls._MALFORMED_SCIENTIFIC_PATTERN.pattern}|"
            rf"{cls._MALFORMED_SIGN_PATTERN.pattern}|"
            rf"{cls._ARITHMETIC_EXPRESSION_PATTERN.pattern})",
            flags=cls._UNSUPPORTED_CURRENCY_PATTERN.flags
            | cls._UNSUPPORTED_SCALED_CURRENCY_PATTERN.flags
            | cls._SCALED_CURRENCY_AMOUNT_PATTERN.flags
            | cls._CURRENCY_AMOUNT_PATTERN.flags
            | cls._MALFORMED_SCIENTIFIC_PATTERN.flags
            | cls._MALFORMED_SIGN_PATTERN.flags
            | cls._ARITHMETIC_EXPRESSION_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=additional,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            remainder = value - 10
            return "kumi" if not remainder else "kumi na " + self._units[remainder]
        tens, units = divmod(value, 10)
        return (
            self._tens[tens]
            if not units
            else f"{self._tens[tens]} na {self._units[units]}"
        )

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = "mia " + self._units[hundreds]
        return (
            prefix
            if not remainder
            else prefix + " na " + self._under_hundred(remainder)
        )

    def _under_hundred_thousand(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        thousands, remainder = divmod(value, 1000)
        prefix = "elfu " + self._under_hundred(thousands)
        return (
            prefix
            if not remainder
            else prefix + " na " + self._under_thousand(remainder)
        )

    def _under_million(self, value: int) -> str:
        if value < 100_000:
            return self._under_hundred_thousand(value)
        lakhs, remainder = divmod(value, 100_000)
        prefix = "laki " + self._units[lakhs]
        return (
            prefix
            if not remainder
            else prefix + " na " + self._under_hundred_thousand(remainder)
        )

    def _under_billion(self, value: int) -> str:
        if value < 1_000_000:
            return self._under_million(value)
        millions, remainder = divmod(value, 1_000_000)
        prefix = "milioni " + self._under_thousand(millions)
        if not remainder:
            return prefix
        joiner = " na " if remainder < 1000 else " "
        return prefix + joiner + self._under_million(remainder)

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._units[0]
        if value < 1_000_000_000:
            return self._under_billion(value)

        billions, remainder = divmod(value, 1_000_000_000)
        if billions >= 10:
            # Almasi et al. describe coefficient-before-scale order as a way
            # to disambiguate larger quantities and attest ``mia moja
            # bilioni`` for 100 billion. Keep the same order for multi-digit
            # billion coefficients.
            prefix = self._under_thousand(billions) + " bilioni"
        else:
            prefix = "bilioni " + self._under_thousand(billions)
        if not remainder:
            return prefix
        joiner = " na " if remainder < 1000 else " "
        return prefix + joiner + self._under_billion(remainder)


class SwahiliWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert standard Swahili cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = SwahiliDigitsToWordsNumberNormalizer
    # Keep the reverse parser's established range independent from the
    # expanded digit-to-words renderer until billion-scale word parsing is
    # separately validated.
    max_value = 999_999_999

    _units = {
        "sifuri": 0,
        "moja": 1,
        "mbili": 2,
        "tatu": 3,
        "nne": 4,
        "tano": 5,
        "sita": 6,
        "saba": 7,
        "nane": 8,
        "tisa": 9,
    }
    _tens = {
        "kumi": 10,
        "ishirini": 20,
        "thelathini": 30,
        "arobaini": 40,
        "hamsini": 50,
        "sitini": 60,
        "sabini": 70,
        "themanini": 80,
        "tisini": 90,
    }
    _scales = {"mia": 100, "elfu": 1_000, "laki": 100_000, "milioni": 1_000_000}
    _number_words = set(_units) | set(_tens) | set(_scales) | {"na"}
    _unsupported_context = {
        "nukta",
        "desimali",
        "hasi",
        "asilimia",
        "shilingi",
        "dola",
        "senti",
        "tarehe",
        "mwaka",
        "saa",
        "dakika",
        "sekunde",
        # Billions are a documented but out-of-range scale for this parser.
        "bilioni",
        "januari",
        "februari",
        "marchi",
        "aprili",
        "mei",
        "juni",
        "julai",
        "agosti",
        "septemba",
        "oktoba",
        "novemba",
        "desemba",
    }

    @classmethod
    def _parse_under_hundred(cls, words: list[str]) -> int | None:
        if len(words) == 1:
            return cls._units.get(words[0], cls._tens.get(words[0]))
        if len(words) == 3 and words[1] == "na":
            first = cls._tens.get(words[0])
            unit = cls._units.get(words[2])
            if first is not None and unit is not None and 10 <= first < 100:
                return first + unit
        return None

    @classmethod
    def _parse_scaled(
        cls,
        words: list[str],
        scale_word: str,
        scale: int,
        coefficient_parser,
        remainder_parser,
        max_coefficient: int,
    ) -> int | None:
        if not words or words[0] != scale_word:
            return None
        coefficient_words = words[1:]
        values: set[int] = set()
        for split in range(len(coefficient_words), 0, -1):
            coefficient = coefficient_parser(coefficient_words[:split])
            if coefficient is None or not 1 <= coefficient <= max_coefficient:
                continue
            remainder_words = coefficient_words[split:]
            if remainder_words and remainder_words[0] == "na":
                remainder_words = remainder_words[1:]
            if not remainder_words:
                values.add(coefficient * scale)
                continue
            remainder = remainder_parser(remainder_words)
            if remainder is not None and 0 < remainder < scale:
                values.add(coefficient * scale + remainder)

        # With the ordinary post-scale order, ``elfu kumi na nne`` can mean
        # either 10,004 or 14,000. Do not choose a reading when the grammar
        # permits more than one value.
        return values.pop() if len(values) == 1 else None

    @classmethod
    def _parse_under_thousand(cls, words: list[str]) -> int | None:
        if "mia" not in words:
            return cls._parse_under_hundred(words)
        return cls._parse_scaled(
            words,
            "mia",
            100,
            cls._parse_under_hundred,
            cls._parse_under_hundred,
            9,
        )

    @classmethod
    def _parse_under_hundred_thousand(cls, words: list[str]) -> int | None:
        if "laki" in words:
            return cls._parse_scaled(
                words,
                "laki",
                100_000,
                cls._parse_under_hundred,
                cls._parse_under_hundred_thousand,
                9,
            )
        if "elfu" in words:
            return cls._parse_scaled(
                words,
                "elfu",
                1_000,
                cls._parse_under_hundred,
                cls._parse_under_thousand,
                99,
            )
        return cls._parse_under_thousand(words)

    @classmethod
    def _parse_under_million(cls, words: list[str]) -> int | None:
        return cls._parse_under_hundred_thousand(words)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and words[end] in cls._number_words:
            end += 1
        if end == start:
            return None
        phrase = words[start:end]
        # Swahili speakers may place a scale's coefficient before its noun to
        # disambiguate expressions such as ``elfu kumi na nne`` (10,004 or
        # 14,000). Almasi et al. explicitly gives ``kumi na nne elfu`` for
        # 14,000 and says this ordering is also used with millions and
        # billions. Keep the accepted scale set bounded by this parser's
        # existing cardinal range.
        if phrase[-1] in {"elfu", "milioni"} and len(phrase) > 1:
            coefficient = cls._parse_under_thousand(phrase[:-1])
            scale = 1_000 if phrase[-1] == "elfu" else 1_000_000
            if coefficient is not None and 1 <= coefficient <= 999:
                value = coefficient * scale
                return (value, end) if value <= cls.max_value else None
        if "milioni" in phrase:
            value = cls._parse_scaled(
                phrase,
                "milioni",
                1_000_000,
                cls._parse_under_thousand,
                cls._parse_under_million,
                999,
            )
        else:
            value = cls._parse_under_million(phrase)
        return None if value is None else (value, end)

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word in cls._number_words and word != "na"

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        # A comma may group scale components of one cardinal, as in the
        # University of Rwanda textbook's ``elfu thelathini na nne, mia nane,
        # tisini na tisa`` (34,899). Since commas can also mark lists, preserve
        # the entire contiguous comma-separated number phrase whenever a scale
        # makes the grouping ambiguous. Do not convert only its final chunk.
        words = [cls._normalize_word(match.group()) for match in matches]
        region_start = start
        while region_start > 0 and cls._is_number_word(words[region_start - 1]):
            gap = text[matches[region_start - 1].end() : matches[region_start].start()]
            if cls._contains_sentence_boundary(gap) or (
                not gap.isspace() and re.fullmatch(r"\s*,\s*", gap) is None
            ):
                break
            region_start -= 1

        region_end = end
        while region_end < len(matches) and cls._is_number_word(words[region_end]):
            gap = text[matches[region_end - 1].end() : matches[region_end].start()]
            if cls._contains_sentence_boundary(gap) or (
                not gap.isspace() and re.fullmatch(r"\s*,\s*", gap) is None
            ):
                break
            region_end += 1

        has_comma = any(
            "," in text[matches[index].end() : matches[index + 1].start()]
            for index in range(region_start, region_end - 1)
        )
        if has_comma and any(
            cls._normalize_word(matches[index].group()) in cls._scales
            for index in range(region_start, region_end)
        ):
            return False

        # A comma can separate a list, but LangMedia also prints one inside a
        # single number (91,580): ``elfu tisini na moja, mia tano na ...``.
        # Do not normalize either side independently when the comma joins
        # scale groups, since that would partially rewrite an ambiguous span.
        scale_words = set(cls._scales)
        if end < len(matches):
            gap = text[matches[end - 1].end() : matches[end].start()]
            if "," in gap and cls._normalize_word(matches[end].group()) in scale_words:
                if any(
                    cls._normalize_word(matches[index].group()) in scale_words
                    for index in range(start, end)
                ):
                    return False
        if start > 0:
            gap = text[matches[start - 1].end() : matches[start].start()]
            if (
                "," in gap
                and cls._normalize_word(matches[start].group()) in scale_words
            ):
                previous_start = start - 1
                while previous_start > 0:
                    previous_gap = text[
                        matches[previous_start - 1]
                        .end() : matches[previous_start]
                        .start()
                    ]
                    if not cls._is_joinable_gap(previous_gap):
                        break
                    previous_word = cls._normalize_word(
                        matches[previous_start - 1].group()
                    )
                    if not cls._is_number_word(previous_word):
                        break
                    previous_start -= 1
                if any(
                    cls._normalize_word(matches[index].group()) in scale_words
                    for index in range(previous_start, start)
                ):
                    return False

        # ``moja kwa moja`` is a fixed adverbial meaning “straight/directly,”
        # not a pair of independent cardinal ones. Keep both words intact.
        sequence = None
        sequence_start = None
        if start + 2 < len(matches):
            sequence = [
                cls._normalize_word(matches[index].group())
                for index in range(start, start + 3)
            ]
            sequence_start = start
        if start >= 2:
            previous_sequence = [
                cls._normalize_word(matches[index].group())
                for index in range(start - 2, start + 1)
            ]
            if previous_sequence == ["moja", "kwa", "moja"]:
                sequence = previous_sequence
                sequence_start = start - 2
        if sequence == ["moja", "kwa", "moja"] and sequence_start is not None:
            if all(
                text[matches[index].end() : matches[index + 1].start()].isspace()
                for index in range(sequence_start, sequence_start + 2)
            ):
                return False

        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        # Swahili dates introduce the year and counted month with ``mwaka wa``
        # and ``mwezi wa``. The number is two tokens after the context noun, so
        # the immediate-neighbor check alone would partially rewrite it.
        if start >= 2:
            prefix = [
                cls._normalize_word(matches[index].group())
                for index in range(start - 2, start)
            ]
            if prefix in (["mwaka", "wa"], ["mwezi", "wa"]):
                return False
        # A phone-number label makes a following spoken digit sequence
        # ambiguous. Keep that protection local to the current sentence and
        # only while the intervening words are the label or number words;
        # an unrelated mention earlier in the sentence must not suppress a
        # later cardinal.
        sentence_start = cls._sentence_start_offset(text, matches[start].start())
        context_matches = [
            match for match in matches[:start] if match.start() >= sentence_start
        ]
        context_words = [
            cls._normalize_word(match.group()) for match in context_matches
        ]
        phone_label = None
        for index in range(len(context_words) - 2):
            if context_words[index : index + 3] == ["nambari", "ya", "simu"]:
                phone_label = index + 3
            elif context_words[index : index + 3] == ["tarakimu", "za", "simu"]:
                phone_label = index + 3
        phone_sequence = False
        if phone_label is not None:
            tail = context_words[phone_label:]
            if tail[:1] == ["ni"]:
                tail = tail[1:]
            phone_sequence = all(word in cls._number_words for word in tail)
        return (
            previous not in cls._unsupported_context
            and following not in cls._unsupported_context
            and not phone_sequence
        )
