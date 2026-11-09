"""German cardinal integers checked against num2words test vectors.

The examples are from the upstream tests at:
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_de.py
The composition rules are implemented directly from the explicit German
unit–tens, hundred, thousand, and long-scale forms in this module.
Decimal and monetary readings follow Duden's number spelling guidance
(including ``742,85`` as ``siebenhundertzweiundvierzig Komma fünfundachtzig``)
and the cardinal examples in LEO German Grammar §1.4.4.1.
https://www.duden.de/sprachwissen/sprachratgeber/Schreibung-von-Zahlen
https://dict.leo.org/grammatik/deutsch/Wort/Adjektiv/Zahlen/Kardinal.html
Cardinal integers below one trillion, decimal-comma values, negative values,
percentages, and explicitly marked EUR amounts are supported. Ordinary
fractional groups are read as cardinals; groups containing zeros are read
digitwise to preserve written precision. Scientific notation is rendered as
``<mantissa> mal zehn hoch <signed exponent>`` without evaluating the exponent.
https://www.duden.de/rechtschreibung/plus_Adverb
https://www.aukom.info/fileadmin/Webdata/el/deutsch/elearning/01Einheiten/vorsaetze.html
Explicit CHF amounts use ``Schweizer Franken`` and ``Rappen``. Only the
unambiguous ISO code is used to identify Swiss francs; decimal commas and the
Swiss decimal point are accepted in these explicitly marked amounts. Swiss
SECO documents CHF pricing and the 100-Rappen subdivision:
https://www.seco.admin.ch/de/faq-pbv
Explicit NAD/N$ amounts use the CLDR German name ``Namibia-Dollar`` and
``Cent``; explicit ZAR amounts use ``Rand`` and ``Cent``. The German-Namibian
Society identifies German as a language used in Namibia and documents ``N$``
and the 100-Cent subdivision. Namibia's Ministry of Environment and Tourism
also identifies ZAR as legal tender alongside NAD.
https://unicode.org/cldr/charts/49/summary/de.html
https://www.dngev.de/wp-content/uploads/2024/11/DNG-Ausstellung_A4_2021.pdf
https://meft.gov.na/visit-namibia/currency-and-getting-around/101/
Explicit EUR amounts written with a decimal coefficient and ``Million(en)`` or
``Milliarde(n)`` are converted only when they denote a whole-Euro amount, the
scale word agrees with one versus multiple scale units, and the EUR identity
is explicit as ``EUR``, ``€``, or ``Euro``. This covers Duden's attested
``0,8 Millionen`` and ``1,8 Millionen [Euro]`` pattern without guessing a
currency for bare scaled numbers. Coefficients are limited to 999 and six
fractional places; values above the cardinal limit, fractional-Euro results,
and malformed scale agreement remain unchanged. This is a deterministic
normalization convention based on Duden's examples, not a general German
currency grammar for every scaled or abbreviated construction.
https://www.duden.de/rechtschreibung/Million
https://www.duden.de/sprachwissen/sprachratgeber/Schreibung-von-Zahlen

Scientific notation can be combined with explicitly identified EUR, CHF, NAD,
and ZAR amounts. The deterministic reading appends the configured major-unit
name to the scientific reading; it preserves the exponent and does not convert
minor units or evaluate the amount.
"""

import re
import unicodedata

import regex

_ONES = (
    "null",
    "eins",
    "zwei",
    "drei",
    "vier",
    "fünf",
    "sechs",
    "sieben",
    "acht",
    "neun",
    "zehn",
    "elf",
    "zwölf",
    "dreizehn",
    "vierzehn",
    "fünfzehn",
    "sechzehn",
    "siebzehn",
    "achtzehn",
    "neunzehn",
)
_TENS = {
    20: "zwanzig",
    30: "dreißig",
    40: "vierzig",
    50: "fünfzig",
    60: "sechzig",
    70: "siebzig",
    80: "achtzig",
    90: "neunzig",
}


def _under_thousand(value: int) -> str:
    if value < 20:
        return _ONES[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        if ones == 0:
            return _TENS[value]
        unit = "ein" if ones == 1 else _ONES[ones]
        return f"{unit}und{_TENS[tens * 10]}"
    hundreds, remainder = divmod(value, 100)
    prefix = "einhundert" if hundreds == 1 else f"{_ONES[hundreds]}hundert"
    return prefix if remainder == 0 else prefix + _under_thousand(remainder)


def _cardinal(value: int) -> str:
    if value < 0:
        return f"minus {_cardinal(-value)}"
    if value < 1000:
        return _under_thousand(value)
    if value < 1_000_000:
        thousands, remainder = divmod(value, 1000)
        prefix = (
            "eintausend" if thousands == 1 else _under_thousand(thousands) + "tausend"
        )
        return prefix if remainder == 0 else prefix + _under_thousand(remainder)
    if value < 1_000_000_000:
        millions, remainder = divmod(value, 1_000_000)
        prefix = "eine Million" if millions == 1 else f"{_cardinal(millions)} Millionen"
        return prefix if remainder == 0 else f"{prefix} {_cardinal(remainder)}"
    if value < 1_000_000_000_000:
        billions, remainder = divmod(value, 1_000_000_000)
        prefix = (
            "eine Milliarde" if billions == 1 else f"{_cardinal(billions)} Milliarden"
        )
        return prefix if remainder == 0 else f"{prefix} {_cardinal(remainder)}"
    return str(value)


from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class GermanDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Convert supported numerals and explicit currency scientific forms to German."""

    max_value = 999_999_999_999
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}+)?(?:\s*\+\s*"
        r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}+)?)+(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _SCIENTIFIC_NUMBER = (
        r"\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*\s*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:EUR|Euro|€|CHF|NAD|N\$|ZAR))\s*"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_number>"
        rf"{_SCIENTIFIC_NUMBER})|(?P<suffix_number>{_SCIENTIFIC_NUMBER})"
        r"\s*(?P<suffix>(?i:EUR|Euro|€|CHF|NAD|N\$|ZAR)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰٪]|[.,]\p{Nd})"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _SCIENTIFIC_CURRENCY_PERCENT_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        rf"(?:(?:[+\-−]?(?:EUR|Euro|€|CHF|NAD|N\$|ZAR)\s*[+\-−]?\s*{_SCIENTIFIC_NUMBER})|"
        rf"(?:[+\-−]?{_SCIENTIFIC_NUMBER}\s*(?:EUR|Euro|€|CHF|NAD|N\$|ZAR)))%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _SCALED_EURO_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix>EUR|€)\s*)?"
        r"(?P<coefficient>\p{Nd}+(?:,\p{Nd}{1,18})?)\s*"
        r"(?P<scale>Million(?:en)?|Milliarde(?:n)?)"
        r"(?:\s*(?P<suffix>EUR|€|Euro))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _CHF_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:CHF))\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)\s*(?P<suffix>(?i:CHF)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _REGIONAL_CURRENCY_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:NAD|N\$|ZAR))\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:[. '\u2019\u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)\s*(?P<suffix>(?i:NAD|ZAR)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _REGIONAL_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:(?:NAD|N\$|ZAR)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-− \u00a0\u202f]\p{Nd}+)*|"
        r"[+\-−]?\s*\p{Nd}+(?:[.,:/+\-− \u00a0\u202f]\p{Nd}+)*\s*(?:NAD|ZAR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Verbalize supported cardinal, decimal, negative, and percent forms.

        Args:
            text: Input text containing Arabic numerals.

        Returns:
            Text with numerals written as German words.
        """

        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            r"EUR|€|CHF|NAD|N\$|ZAR",
            scale_pattern=r"Million(?:en)?|Milliarde(?:n)?|Billion(?:en)?",
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_scientific_currency_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_scaled_euro_amounts(text)
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="plus",
        )
        text = self._replace_chf_amounts(text)
        text = self._replace_regional_currency_amounts(text)
        text = self._replace_decimal_percent_expressions(
            text,
            _cardinal,
            max_value=999_999_999_999,
            decimal_separator=",",
            decimal_word="komma",
            negative_word="minus",
            positive_word="plus",
            percent_words=" Prozent",
            fractional_reading="cardinal",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _scientific_components(cls, token: str):
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_scientific_currency(cls, token: str) -> bool:
        token = token.strip()
        match = cls._SCIENTIFIC_CURRENCY_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        number = match.group("prefix_number") or match.group("suffix_number")
        return cls._scientific_components(number) is not None

    def _replace_scientific_currency_amounts(self, text: str) -> str:
        """Render explicit currency scientific notation without evaluating it."""
        currency_names = {
            "EUR": "Euro",
            "EURO": "Euro",
            "€": "Euro",
            "CHF": "Schweizer Franken",
            "NAD": "Namibia-Dollar",
            "N$": "Namibia-Dollar",
            "ZAR": "Rand",
        }

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_currency(token):
                return token
            number = match.group("prefix_number") or match.group("suffix_number")
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign:
                number = sign + number
            scientific_match = regex.fullmatch(
                rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", number
            )
            if scientific_match is None:
                return token
            words = self._replace_scientific(scientific_match)
            raw_unit = match.group("prefix") or match.group("suffix")
            unit = "NAD" if raw_unit.upper() == "N$" else raw_unit.upper()
            return f"{words} {currency_names[unit]}"

        return self._SCIENTIFIC_CURRENCY_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        return (
            match is not None
            and cls._scientific_components(match.group("number")) is not None
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render a scientific percentage without evaluating its exponent."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_scientific_percentage(match.group()):
                return match.group()
            number = match.group("number")
            numeric = regex.fullmatch(rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", number)
            if numeric is None:
                return match.group()
            return f"{self._replace_scientific(numeric)} Prozent"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_scientific(cls, match: regex.Match[str]) -> str:
        parts = cls._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("," + fraction if fraction else "")
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            _cardinal,
            max_value=cls.max_value,
            decimal_separator=",",
            decimal_word="komma",
            negative_word="",
            percent_words="",
            fractional_reading="cardinal",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )
        exponent_words = _cardinal(int(exponent))
        if sign in {"-", "−"}:
            words = "minus " + words
        elif sign == "+":
            words = "plus " + words
        if exponent_sign in {"-", "−"}:
            exponent_words = "minus " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "plus " + exponent_words
        return f"{words} mal zehn hoch {exponent_words}"

    @classmethod
    def _parse_scaled_euro_amount(cls, token: str) -> tuple[str, int] | None:
        """Parse explicit, exactly representable German million-scale EUR."""
        match = cls._SCALED_EURO_PATTERN.fullmatch(token)
        if (
            match is None
            or (match.group("prefix") is None and match.group("suffix") is None)
            or (match.group("prefix") is not None and match.group("suffix") is not None)
        ):
            return None
        coefficient = "".join(
            str(unicodedata.decimal(char)) if char.isdecimal() else char
            for char in match.group("coefficient")
        )
        integer, _, fraction = coefficient.partition(",")
        if len(fraction) > 6:
            return None
        coefficient_numerator = int(integer + fraction)
        denominator = 10 ** len(fraction)
        if coefficient_numerator > 999 * denominator:
            return None
        scale_name = match.group("scale").lower()
        if scale_name.startswith("million"):
            scale = 1_000_000
            singular = scale_name == "million"
        else:
            scale = 1_000_000_000
            singular = scale_name == "milliarde"
        if singular != (coefficient_numerator == denominator):
            return None
        numerator = coefficient_numerator * scale
        if numerator % denominator:
            return None
        value = numerator // denominator
        if value > cls.max_value:
            return None
        return match.group("sign"), value

    @classmethod
    def _is_supported_scaled_euro_amount(cls, token: str) -> bool:
        return cls._parse_scaled_euro_amount(token) is not None

    def _replace_scaled_euro_amounts(self, text: str) -> str:
        """Render sourced decimal million/milliard Euro amounts exactly."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_scaled_euro_amount(match.group())
            if parsed is None:
                return match.group()
            sign, value = parsed
            words = self._render_euro_amount(value, None, sign in {"-", "−"})
            return f"plus {words}" if sign == "+" else words

        return self._SCALED_EURO_PATTERN.sub(replace, text)

    @staticmethod
    def _render_euro_amount(value: int, fraction: str | None, negative: bool) -> str:
        """Render an explicitly identified euro amount in German."""
        words = ""
        if value:
            words = "ein Euro" if value == 1 else f"{_cardinal(value)} Euro"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_words = "ein Cent" if cents == 1 else f"{_cardinal(cents)} Cent"
                words = f"{words} und {cents_words}" if words else cents_words
        if not words:
            words = "null Euro"
        return f"minus {words}" if negative else words

    @classmethod
    def _parse_chf_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse German or Swiss decimal notation for an explicit CHF amount."""
        if regex.fullmatch(r"\p{Nd}{1,3}\.\p{Nd}{3}", amount):
            # This may be German thousands grouping or unsupported Swiss
            # three-place decimal notation, so do not choose an interpretation.
            return None
        for decimal_separator in (",", "."):
            grouping = (" ", "'", "’", "\u00a0", "\u202f")
            if decimal_separator == ",":
                grouping = (*grouping, ".")
            parsed = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=decimal_separator,
                grouping_separators=grouping,
            )
            if parsed is not None:
                return parsed
        return None

    @classmethod
    def _parse_regional_currency_amount(
        cls, amount: str
    ) -> tuple[int, str | None] | None:
        """Parse explicit NAD/ZAR amounts without guessing three-digit decimals."""
        return cls._parse_chf_amount(amount)

    @classmethod
    def _is_supported_regional_currency_amount(cls, token: str) -> bool:
        match = cls._REGIONAL_CURRENCY_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_regional_currency_amount(amount) is not None

    def _replace_regional_currency_amounts(self, text: str) -> str:
        """Render explicitly marked Namibian dollars and South African rand."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_regional_currency_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = self._parse_regional_currency_amount(amount)
            code = (match.group("prefix") or match.group("suffix")).upper()
            if code == "N$":
                code = "NAD"
            major_unit = "Namibia-Dollar" if code == "NAD" else "Rand"
            if value:
                words = (
                    f"ein {major_unit}"
                    if value == 1
                    else f"{_cardinal(value)} {major_unit}"
                )
            else:
                words = f"null {major_unit}"
            if fraction is not None:
                cents = int(fraction.ljust(2, "0"))
                if cents:
                    cent_words = (
                        "ein Cent" if cents == 1 else f"{_cardinal(cents)} Cent"
                    )
                    words = f"{words} und {cent_words}"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                return f"minus {words}"
            if sign == "+":
                return f"plus {words}"
            return words

        return self._REGIONAL_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_chf_amount(cls, token: str) -> bool:
        """Validate a complete explicitly marked Swiss-franc amount."""
        match = cls._CHF_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_chf_amount(amount) is not None

    def _replace_chf_amounts(self, text: str) -> str:
        """Render explicitly identified Swiss francs using German forms."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_chf_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = self._parse_chf_amount(amount)
            if value == 1:
                words = "ein Schweizer Franken"
            elif value:
                words = f"{_cardinal(value)} Schweizer Franken"
            else:
                words = "null Schweizer Franken"

            if fraction is not None:
                rappen = int(fraction.ljust(2, "0"))
                if rappen:
                    minor = (
                        "ein Rappen" if rappen == 1 else f"{_cardinal(rappen)} Rappen"
                    )
                    words = f"{words} und {minor}" if value else minor
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                return f"minus {words}"
            if sign == "+":
                return f"plus {words}"
            return words

        return self._CHF_AMOUNT_PATTERN.sub(replace, text)

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Protect unsupported forms while allowing supported German literals."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=lambda token: (
                GermanDigitsToWordsNumberNormalizer._is_supported_scientific_percentage(
                    token
                )
                or (
                    GermanDigitsToWordsNumberNormalizer._SCIENTIFIC_CURRENCY_PERCENT_CANDIDATE.fullmatch(
                        token.strip()
                    )
                    is None
                    and (
                        GermanDigitsToWordsNumberNormalizer._scientific_components(
                            token
                        )
                        is not None
                        or GermanDigitsToWordsNumberNormalizer._is_supported_scientific_currency(
                            token
                        )
                        or GermanDigitsToWordsNumberNormalizer._is_supported_scaled_euro_amount(
                            token
                        )
                        or BaseNumberNormalizer._is_supported_euro_amount(
                            token,
                            max_value=999_999_999_999,
                            decimal_separator=",",
                            grouping_separators=(".", " ", "\u00a0", "\u202f"),
                            allow_positive_sign=True,
                        )
                        or GermanDigitsToWordsNumberNormalizer._is_supported_chf_amount(
                            token
                        )
                        or GermanDigitsToWordsNumberNormalizer._is_supported_regional_currency_amount(
                            token
                        )
                        or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                            token,
                            max_value=999_999_999_999,
                            decimal_separators=(",",),
                            grouping_separators=(".", " ", "\u00a0", "\u202f"),
                            ambiguous_three_digit_fraction=False,
                            allow_positive_sign=True,
                        )
                    )
                )
            ),
            additional_pattern=regex.compile(
                rf"(?:{GermanDigitsToWordsNumberNormalizer._ARITHMETIC_PATTERN.pattern}|"
                rf"{GermanDigitsToWordsNumberNormalizer._SCIENTIFIC_CURRENCY_PATTERN.pattern}|"
                rf"{GermanDigitsToWordsNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN.pattern}|"
                rf"{GermanDigitsToWordsNumberNormalizer._SCIENTIFIC_CURRENCY_PERCENT_CANDIDATE.pattern}|"
                rf"{GermanDigitsToWordsNumberNormalizer._REGIONAL_CURRENCY_CANDIDATE_PATTERN.pattern}|"
                rf"{GermanDigitsToWordsNumberNormalizer._SCALED_EURO_PATTERN.pattern})",
                flags=(
                    GermanDigitsToWordsNumberNormalizer._ARITHMETIC_PATTERN.flags
                    | GermanDigitsToWordsNumberNormalizer._SCIENTIFIC_CURRENCY_PATTERN.flags
                    | GermanDigitsToWordsNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN.flags
                    | GermanDigitsToWordsNumberNormalizer._SCIENTIFIC_CURRENCY_PERCENT_CANDIDATE.flags
                    | GermanDigitsToWordsNumberNormalizer._REGIONAL_CURRENCY_CANDIDATE_PATTERN.flags
                    | GermanDigitsToWordsNumberNormalizer._SCALED_EURO_PATTERN.flags
                ),
            ),
        )


class GermanWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert German cardinal word expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words class for API metadata.
    """

    digits_to_words_normalizer_class = GermanDigitsToWordsNumberNormalizer
    max_value = 999_999_999_999
    _unsupported_number_prefix_words = frozenset({"minus", "negativ", "negative"})
    _unsupported_number_context_words = frozenset(
        {
            # Spoken arithmetic operators; preserve both operands and the
            # result rather than treating them as independent cardinals.
            "plus",
            "minus",
            "mal",
            "geteilt",
            "durch",
            "gleich",
            "komma",
            "punkt",
            "prozent",
            "euro",
            "cent",
            "drittel",
            "hälfte",
            "viertel",
            "dollar",
            "dollars",
            "franken",
            "uhr",
            "stunde",
            "stunden",
            "minute",
            "minuten",
            "sekunde",
            "sekunden",
            "halb",
            "halbe",
            "halben",
            "halber",
            "halbes",
            "viertel",
            "tag",
            "tage",
            "tagen",
            "woche",
            "wochen",
            "monat",
            "monate",
            "monaten",
            "jahr",
            "jahre",
            "jahren",
            "januar",
            "februar",
            "märz",
            "april",
            "mai",
            "juni",
            "juli",
            "august",
            "september",
            "oktober",
            "november",
            "dezember",
        }
    )
    _SMALL = {word: value for value, word in enumerate(_ONES)}
    _SMALL.update({"ein": 1, "eine": 1})
    _UNIT_PREFIXES = {
        "ein": 1,
        **{word: value for value, word in enumerate(_ONES[2:], 2)},
    }
    _TEN_VALUES = {word: value for value, word in _TENS.items()}
    _SCALES = {
        "tausend": 1_000,
        "million": 1_000_000,
        "millionen": 1_000_000,
        "milliarde": 1_000_000_000,
        "milliarden": 1_000_000_000,
    }
    _SINGULAR_NOUN_SCALES = {"million", "milliarde"}
    _PLURAL_NOUN_SCALES = {"millionen", "milliarden"}

    @classmethod
    def _parse_under_hundred(cls, word: str) -> int | None:
        value = cls._SMALL.get(word)
        if value is not None:
            return value
        ten_value = cls._TEN_VALUES.get(word)
        if ten_value is not None:
            return ten_value
        if "und" not in word:
            return None
        unit_word, ten_word = word.split("und", 1)
        unit = cls._UNIT_PREFIXES.get(unit_word)
        ten = cls._TEN_VALUES.get(ten_word)
        if unit is None or ten is None:
            return None
        return ten + unit

    @classmethod
    def _parse_under_thousand(cls, word: str) -> int | None:
        value = cls._parse_under_hundred(word)
        if value is not None:
            return value
        if "hundert" not in word:
            return None
        coefficient_word, remainder_word = word.split("hundert", 1)
        coefficient = cls._UNIT_PREFIXES.get(coefficient_word or "ein")
        # German also forms the traditional 1100–1900 readings used especially
        # for years (e.g. ``neunzehnhundertfünfundsechzig``). These are
        # independently attested cardinal constructions, not a general license
        # to use arbitrary multiples of hundert.
        if coefficient is None or not (
            1 <= coefficient <= 9 or 11 <= coefficient <= 19
        ):
            return None
        if remainder_word == "undeins":
            # LEO §2.1.2.9.1.f permits optional ``und`` before a final
            # ``eins`` in hundred compounds (``zweihundertundeins``).
            remainder = 1
        else:
            remainder = (
                cls._parse_under_hundred(remainder_word) if remainder_word else 0
            )
        if remainder is None or not 0 <= remainder < 100:
            return None
        return coefficient * 100 + remainder

    @classmethod
    def _parse_compound(cls, word: str) -> int | None:
        if "tausend" not in word:
            return cls._parse_under_thousand(word)
        coefficient_word, remainder_word = word.split("tausend", 1)
        coefficient = (
            cls._parse_under_thousand(coefficient_word) if coefficient_word else 1
        )
        if remainder_word == "undeins":
            # LEO lists both ``tausendeins`` and ``tausendundeins`` forms.
            remainder = 1
        else:
            remainder = (
                cls._parse_under_thousand(remainder_word) if remainder_word else 0
            )
        if (
            coefficient is None
            or not 1 <= coefficient < 1000
            or remainder is None
            or not 0 <= remainder < 1000
        ):
            return None
        return coefficient * 1000 + remainder

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        index = start
        total = 0
        previous_scale = 10**13
        used_scale = False
        while index < len(words):
            word = words[index]
            if word in cls._SCALES:
                # Unlike ``tausend``, million and milliard are nouns and need
                # an explicit agreeing coefficient in a cardinal expression.
                if word != "tausend":
                    return None
                coefficient, scale, end = 1, cls._SCALES[word], index + 1
            else:
                coefficient = cls._parse_compound(word)
                if coefficient is None:
                    return None
                if index + 1 < len(words) and words[index + 1] in cls._SCALES:
                    scale_word = words[index + 1]
                    scale = cls._SCALES[scale_word]
                    if scale_word in cls._SINGULAR_NOUN_SCALES:
                        if coefficient != 1 or word != "eine":
                            return None
                    elif scale_word in cls._PLURAL_NOUN_SCALES and coefficient == 1:
                        return None
                    end = index + 2
                else:
                    if not used_scale and word in {"ein", "eine"}:
                        return None
                    return total + coefficient, index + 1

            if coefficient < 1 or coefficient > 999 or scale >= previous_scale:
                return None
            total += coefficient * scale
            previous_scale = scale
            used_scale = True
            index = end
        return (total, index) if used_scale else None

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Preserve spelled clock phrases such as ``fünf vor acht``."""
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        words = [cls._normalize_word(match.group()) for match in matches]
        if (
            end + 1 < len(words)
            and words[end : end + 2] == ["ist", "gleich"]
            and text[matches[end - 1].end() : matches[end].start()].isspace()
            and text[matches[end].end() : matches[end + 1].start()].isspace()
        ):
            return False
        if (
            end + 1 < len(words)
            and words[end] in {"vor", "nach"}
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
            and cls._can_start_number(words[end + 1])
        ):
            return False
        if (
            start >= 2
            and words[start - 1] in {"vor", "nach"}
            and cls._tokens_share_sentence(text, matches, start - 2, start)
            and (cls._is_number_word(words[start - 2]) or words[start - 2] == "viertel")
        ):
            return False
        return True

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in cls._SCALES
            or cls._parse_compound(word) is not None
            or word == "hundert"
        )
