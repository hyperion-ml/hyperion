"""Turkish number expressions using sourced cardinal and monetary conventions.

References:
https://tdk.gov.tr/icerik/yazim-kurallari/sayilarin-yazilisi/
https://yazim.tdk.gov.tr/content/09-noktalama-isaretleri.html
https://renessans-edu.uz/files/books/2023-10-23-10-14-41_7dca0f281018f9ce2191453c181ab1bf.pdf
https://acikders.tuba.gov.tr/file.php/38/VideoLectures/PDF/Ders%2001.pdf
https://www.tcmb.org.tr/wps/wcm/connect/8088e2ac-c5db-46c2-bdc1-3cb1654f34dd/Avroya_Donusum_ve_Yuvarlama_Kurallari.pdf
https://dictionary.cambridge.org/dictionary/english-turkish/cent
https://european-union.europa.eu/principles-countries-history/eu-countries/cyprus_en
https://unicode.org/cldr/charts/49/summary/tr.html
https://www.tcmb.gov.tr/wps/wcm/connect/TR/TCMB+TR/Main+Menu/Temel+Faaliyetler/Doviz+Efektif/Doviz+ve+Efektif+Piyasalari/Gosterge+Niteligindeki+Kurlar?v=1.0.24
https://kids.usmint.gov/about-the-mint/dollar
https://tureng.com/en/turkish-english/dolar

Supports cardinal integers, signs, comma decimals, percentages, explicit
TRY/TL/₺, EUR/€, and explicitly marked USD/US$ amounts, and scientific
notation. Explicitly identified TRY amounts with Turkish scale words from
``bin`` through ``kentilyon`` are also supported when their exact value is
within the integer bound. Bare ``$`` and unsupported numeric forms remain
unchanged.
Scientific percentages compose the documented ``yüzde`` construction with
the scientific readout without evaluating the exponent; currency-attached
scientific percentages remain unchanged.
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

_TURKISH_UNITS = (
    "sıfır",
    "bir",
    "iki",
    "üç",
    "dört",
    "beş",
    "altı",
    "yedi",
    "sekiz",
    "dokuz",
)
_TURKISH_TENS = (
    "",
    "on",
    "yirmi",
    "otuz",
    "kırk",
    "elli",
    "altmış",
    "yetmiş",
    "seksen",
    "doksan",
)
_TURKISH_SCALES = {
    "bin": 1_000,
    "milyon": 1_000_000,
    "milyar": 1_000_000_000,
    "trilyon": 1_000_000_000_000,
    "katrilyon": 1_000_000_000_000_000,
    "kentilyon": 1_000_000_000_000_000_000,
}
_TURKISH_NUMBER_WORDS = (
    set(_TURKISH_UNITS) | set(_TURKISH_TENS) | {"yüz"} | set(_TURKISH_SCALES)
)


class TurkishDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Turkish cardinal, ordinal, and numeric-expression tokens.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999_999_999_999
    _units = _TURKISH_UNITS
    _tens = _TURKISH_TENS
    _scales = ("", *_TURKISH_SCALES)
    _NUMERIC_ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<value>\p{Nd}+)(?P<apostrophe>['’])"
        r"(?P<suffix>ıncı|inci|uncu|üncü|ncı|nci|ncu|ncü)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    _TRY_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>₺|TRY|TL)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[. ]\d{3})+|\d+)"
        r"(?:[,.]\d{1,2})?)|(?P<suffix_amount>"
        r"(?:\d{1,3}(?:[. ]\d{3})+|\d+)(?:[,.]\d{1,2})?)\s*"
        r"(?P<suffix>₺|TRY|TL))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _SCALED_TRY_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>₺|TRY|TL)\s*)?"
        r"(?P<coefficient>(?:0|[1-9]\d*)(?:,\d{1,2})?)\s+"
        r"(?P<scale>bin|milyon|milyar|trilyon|katrilyon|kentilyon)\s*"
        r"(?P<suffix>₺|TRY|TL)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _SCALED_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*(?:₺|TRY|TL|EUR|€|USD|US\$)\s*"
        r"\p{Nd}+(?:,\p{Nd}+)?\s+"
        r"(?:bin|milyon|milyar|trilyon|katrilyon|kentilyon)|"
        r"[+\-−]?\p{Nd}+(?:,\p{Nd}+)?\s+"
        r"(?:bin|milyon|milyar|trilyon|katrilyon|kentilyon)\s*"
        r"(?:₺|TRY|TL|EUR|€|USD|US\$))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _EUR_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>€|EUR)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[. ]\d{3})+|\d+)(?:,\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[. ]\d{3})+|\d+)(?:,\d{1,2})?)\s*"
        r"(?P<suffix>€|EUR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _USD_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>USD|US\$)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[. ]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)|(?P<suffix_amount>"
        r"(?:\d{1,3}(?:[. ]\d{3})+|\d+)(?:,\d{1,2})?)\s*"
        r"(?P<suffix>USD))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])(?:"
        r"(?P<prefix_sign>[+\-−]?)(?P<prefix>TRY|TL|₺|EUR|€|USD|US\$)\s*"
        r"(?P<prefix_number_sign>[+\-−]?)\s*"
        r"(?P<prefix_number>\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))|"
        r"(?P<suffix_number>[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))\s*"
        r"(?P<suffix>TRY|TL|₺|EUR|€|USD))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _SCIENTIFIC_PERCENT_NUMBER = (
        r"[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_PERCENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])(?:"
        rf"(?P<prefix_percent>%)[ \u00a0\u202f]*(?P<prefix_number>{_SCIENTIFIC_PERCENT_NUMBER})|"
        rf"(?P<suffix_number>{_SCIENTIFIC_PERCENT_NUMBER})\s*(?P<suffix_percent>[%％]))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})"
    )
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:(?:TRY|TL|₺|EUR|€|USD|US\$)"
        rf"\s*[+\-−]?\s*{_SCIENTIFIC_PERCENT_NUMBER}\s*[%％]|"
        rf"{_SCIENTIFIC_PERCENT_NUMBER}\s*[%％]\s*(?:TRY|TL|₺|EUR|€|USD|US\$))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _SUPPORTED_DECIMAL_PERCENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<prefix_percent>%?)"
        r"(?P<sign>[+\-−]?)(?P<integer>\d+)"
        r"(?:,(?P<fraction>\d+))?(?P<percent>%?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}.,])"
    )

    def __call__(self, text: str) -> str:
        """Convert supported Turkish numeric and apostrophe-ordinal expressions.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported values spelled in Turkish.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"TRY|TL|₺|EUR|€|USD|US\$"
        )
        text = self._replace_numeric_ordinals(text)
        text = self.convert_scaled_try_amounts(text)
        text, ordinal_protected = BaseNumberNormalizer.protect_pattern_matches(
            text, self._NUMERIC_ORDINAL_PATTERN
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected,
            BaseNumberNormalizer.merge_protected_numbers(ordinal_protected, protected),
        )
        text = self._replace_scientific_percentages(text)
        text = self._replace_currency_scientific_amounts(text)
        text = self._replace_eur_amounts(text)
        text = self._replace_usd_amounts(text)
        text = self._replace_try_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )

        def replace_decimal(match: re.Match[str]) -> str:
            original = match.group()
            integer = int(match.group("integer"))
            if integer > self.max_value:
                return original
            fraction = match.group("fraction")
            percent = bool(match.group("percent") or match.group("prefix_percent"))
            sign = match.group("sign")
            if fraction is not None and len(fraction) == 3:
                return original
            if fraction is None and not percent and not sign:
                return self._spell(integer)
            if fraction is None:
                words = self._spell(integer)
            else:
                fraction_words = (
                    " ".join(self._units[int(digit)] for digit in fraction)
                    if "0" in fraction
                    else self._spell(int(fraction))
                )
                words = f"{self._spell(integer)} virgül {fraction_words}"
            if percent:
                words = f"yüzde {words}"
            if sign == "-" or sign == "−":
                words = f"eksi {words}"
            elif sign == "+":
                words = f"artı {words}"
            return words

        text = self._SUPPORTED_DECIMAL_PERCENT_PATTERN.sub(replace_decimal, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _ordinal_suffix(cls, final_word: str) -> str:
        """Return the Turkish ordinal suffix for a spoken cardinal's last word."""
        vowels = frozenset("aıoueiöü")
        high_vowels = {
            "a": "ı",
            "ı": "ı",
            "o": "u",
            "u": "u",
            "e": "i",
            "i": "i",
            "ö": "ü",
            "ü": "ü",
        }
        final_vowel = next(
            (char for char in reversed(final_word) if char in vowels), None
        )
        if final_vowel is None:
            return ""
        vowel = high_vowels[final_vowel]
        if final_word.endswith("dört"):
            # The t voices to d in the spoken ordinal: dört → dördüncü.
            return f"{vowel}nc{vowel}"
        if final_word[-1] in vowels:
            return f"nc{vowel}"
        return f"{vowel}nc{vowel}"

    @classmethod
    def _spoken_ordinal(cls, value: int) -> str | None:
        """Build a cardinal ordinal using Turkish vowel harmony and spelling."""
        if value < 0 or value > cls.max_value:
            return None
        cardinal = cls()._spell(value)
        parts = cardinal.split()
        suffix = cls._ordinal_suffix(parts[-1])
        if not suffix:
            return None
        if parts[-1] == "dört":
            parts[-1] = "dördüncü"
        else:
            parts[-1] += suffix
        return " ".join(parts)

    @classmethod
    def _replace_numeric_ordinals(cls, text: str) -> str:
        """Expand TDK-style numeric ordinal suffixes, preserving bad forms.

        TDK documents suffix forms such as ``2’nci`` and ``8’inci``. The
        period notation is deliberately not matched because periods also mark
        Turkish thousands groups and can be sentence punctuation.
        """

        def replace(match: regex.Match[str]) -> str:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("value")
            )
            if len(digits) > 1 and digits.startswith("0"):
                return match.group()
            value = int(digits)
            spoken = cls._spoken_ordinal(value)
            if spoken is None:
                return match.group()
            expected = cls._ordinal_suffix(cls()._spell(value).split()[-1])
            # Four is an orthographic exception: the spoken form is dördüncü,
            # while the number-suffix spelling is 4’üncü.
            if cls()._spell(value).split()[-1] == "dört":
                expected = "üncü"
            if match.group("suffix").casefold() != expected:
                return match.group()
            return spoken

        return cls._NUMERIC_ORDINAL_PATTERN.sub(replace, text)

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Protect unsupported expressions while allowing validated Turkish forms."""

        def supported(token: str) -> bool:
            scientific_percent = self._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
            if scientific_percent is not None:
                number = scientific_percent.group(
                    "prefix_number"
                ) or scientific_percent.group("suffix_number")
                components = self._scientific_components(number)
                return components is not None and not (
                    len(components[1]) > 1 and components[1].startswith("0")
                )
            if self._currency_scientific_components(token) is not None:
                return True
            if self._SCALED_TRY_AMOUNT_PATTERN.fullmatch(token) is not None:
                return self._scaled_try_amount_value(token) is not None
            components = self._scientific_components(token)
            if components is not None:
                _, integer_digits, _, _, _ = components
                if len(integer_digits) > 1 and integer_digits.startswith("0"):
                    return False
                return True
            for pattern in (
                self._TRY_AMOUNT_PATTERN,
                self._EUR_AMOUNT_PATTERN,
                self._USD_AMOUNT_PATTERN,
            ):
                amount_match = pattern.fullmatch(token)
                if amount_match:
                    amount = amount_match.group("prefix_amount") or amount_match.group(
                        "suffix_amount"
                    )
                    if amount is None:
                        return False
                    integer, separator, fraction = amount.partition(",")
                    if (
                        pattern is self._TRY_AMOUNT_PATTERN
                        and not separator
                        and "." in amount
                    ):
                        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", amount):
                            integer = amount
                        else:
                            integer, separator, fraction = amount.partition(".")
                    integer = integer.replace(".", "").replace(" ", "")
                    return bool(
                        integer.isdigit()
                        and (len(integer) == 1 or not integer.startswith("0"))
                        and int(integer) <= self.max_value
                        and (
                            not separator or (fraction.isdigit() and len(fraction) <= 2)
                        )
                    )
            decimal_match = self._SUPPORTED_DECIMAL_PERCENT_PATTERN.fullmatch(token)
            return bool(
                decimal_match
                and int(decimal_match.group("integer")) <= self.max_value
                and (
                    decimal_match.group("fraction") is None
                    or len(decimal_match.group("fraction")) != 3
                )
            )

        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=supported,
            additional_pattern=regex.compile(
                rf"(?:{self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
                rf"{self._SCALED_CURRENCY_CANDIDATE_PATTERN.pattern}|"
                rf"{self._SCIENTIFIC_PERCENT_PATTERN.pattern}|"
                rf"{self._CURRENCY_SCIENTIFIC_PATTERN.pattern})",
                flags=self._CURRENCY_SCIENTIFIC_PATTERN.flags
                | self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags,
            ),
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Turkish scientific notation using a comma decimal mark."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render a Turkish scientific expression without evaluating it."""
        rendered = self._render_scientific_expression(match.group())
        return rendered if rendered is not None else match.group()

    def _render_scientific_expression(self, token: str) -> str | None:
        """Render a supported Turkish scientific literal."""
        parts = self._scientific_components(token)
        if parts is None:
            return None
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " virgül " + " ".join(
                self._units[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "eksi " + mantissa
        elif sign == "+":
            mantissa = "artı " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "eksi " + exponent
        elif exponent_sign == "+":
            exponent = "artı " + exponent
        return f"{mantissa} çarpı on üzeri {exponent}"

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render supported scientific percentages with Turkish ``yüzde``."""

        def replace(match: regex.Match[str]) -> str:
            number = match.group("prefix_number") or match.group("suffix_number")
            components = self._scientific_components(number)
            if components is None or (
                len(components[1]) > 1 and components[1].startswith("0")
            ):
                return match.group()
            words = self._render_scientific_expression(number)
            if words is None:
                return match.group()
            sign_word = ""
            if number.startswith(("-", "−")):
                sign_word = "eksi "
                words = words.removeprefix(sign_word)
            elif number.startswith("+"):
                sign_word = "artı "
                words = words.removeprefix(sign_word)
            return f"{sign_word}yüzde {words}"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _currency_scientific_components(cls, token: str) -> tuple[str, str] | None:
        """Extract the scientific value and explicit currency identifier."""
        match = cls._CURRENCY_SCIENTIFIC_PATTERN.fullmatch(token)
        if match is None:
            return None
        if match.group("prefix"):
            signs = (
                match.group("prefix_sign") or "",
                match.group("prefix_number_sign") or "",
            )
            if sum(bool(sign) for sign in signs) > 1:
                return None
            number = signs[0] + signs[1] + match.group("prefix_number")
            marker = match.group("prefix")
        else:
            number = match.group("suffix_number")
            marker = match.group("suffix")
        parts = cls._scientific_components(number)
        if parts is None or (len(parts[1]) > 1 and parts[1].startswith("0")):
            return None
        return number, marker

    def _replace_currency_scientific_amounts(self, text: str) -> str:
        """Render explicit Turkish currency scientific literals with their unit."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._currency_scientific_components(match.group())
            if parsed is None:
                return match.group()
            number, marker = parsed
            key = marker.casefold()
            unit = (
                "avro"
                if key in {"eur", "€"}
                else "ABD doları" if key in {"usd", "us$"} else "türk lirası"
            )
            words = self._render_scientific_expression(number)
            return f"{words} {unit}" if words is not None else match.group()

        return self._CURRENCY_SCIENTIFIC_PATTERN.sub(replace, text)

    def _replace_try_amounts(self, text: str) -> str:
        """Convert explicitly marked Turkish-lira amounts, preserving ambiguity."""

        def replace(match: re.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            if amount is None:
                return match.group()
            integer_text, separator, fraction = amount.partition(",")
            if not separator and "." in amount:
                # A dot can be either a thousands mark or a decimal mark in
                # monetary notation. Only well-formed triplets are grouping.
                if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", amount):
                    integer_text = amount
                else:
                    integer_text, separator, fraction = amount.partition(".")
            integer_text = integer_text.replace(".", "").replace(" ", "")
            if not integer_text.isdigit() or (
                len(integer_text) > 1 and integer_text.startswith("0")
            ):
                return match.group()
            value = int(integer_text)
            if value > self.max_value:
                return match.group()
            if separator and (not fraction.isdigit() or len(fraction) > 2):
                return match.group()
            words = f"{self._spell(value)} türk lirası"
            cents = int(fraction.ljust(2, "0")) if fraction else 0
            if cents:
                cent_words = f"{self._spell(cents)} kuruş"
                words = f"{words} {cent_words}" if value else cent_words
            sign = match.group("sign")
            if sign in {"-", "−"}:
                words = f"eksi {words}"
            elif sign == "+":
                words = f"artı {words}"
            return words

        return self._TRY_AMOUNT_PATTERN.sub(replace, text)

    def convert_scaled_try_amounts(self, text: str) -> str:
        """Convert explicitly marked Turkish-lira amounts with scale words.

        Decimal coefficients are evaluated with integer arithmetic. The
        supported scales are the established Turkish thousand-based scales
        through ``kentilyon``; currency identity must be explicit.
        """

        def replace(match: regex.Match[str]) -> str:
            value = self._scaled_try_amount_value(match.group())
            if value is None:
                return match.group()
            words = f"{self._spell(value)} türk lirası"
            sign = match.group("sign")
            if sign in {"-", "−"}:
                words = f"eksi {words}"
            elif sign == "+":
                words = f"artı {words}"
            return words

        return self._SCALED_TRY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _scaled_try_amount_value(cls, token: str) -> int | None:
        """Return an exactly scaled TRY value when the full token is supported."""
        match = cls._SCALED_TRY_AMOUNT_PATTERN.fullmatch(token)
        if match is None or not (match.group("prefix") or match.group("suffix")):
            return None
        coefficient = match.group("coefficient")
        integer_text, separator, fraction = coefficient.partition(",")
        if len(fraction) > 2:
            return None
        scale = _TURKISH_SCALES.get(match.group("scale").casefold())
        if scale is None:
            return None
        denominator = 10 ** len(fraction)
        numerator = int(integer_text) * denominator + (
            int(fraction) if separator else 0
        )
        scaled_numerator = numerator * scale
        if scaled_numerator % denominator:
            return None
        value = scaled_numerator // denominator
        return value if value <= cls.max_value else None

    def _replace_eur_amounts(self, text: str) -> str:
        """Convert explicitly marked euro amounts using Turkish forms."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            if amount is None:
                return match.group()
            integer_text, separator, fraction = amount.partition(",")
            integer_text = integer_text.replace(".", "").replace(" ", "")
            if not integer_text.isdigit() or (
                len(integer_text) > 1 and integer_text.startswith("0")
            ):
                return match.group()
            value = int(integer_text)
            if value > self.max_value or (
                separator and (not fraction.isdigit() or len(fraction) not in {1, 2})
            ):
                return match.group()

            words = f"{self._spell(value)} avro"
            cents = int(fraction.ljust(2, "0")) if fraction else 0
            if cents:
                words = f"{words} {self._spell(cents)} sent"
            sign = match.group("sign")
            if sign in {"-", "−"}:
                words = f"eksi {words}"
            elif sign == "+":
                words = f"artı {words}"
            return words

        return self._EUR_AMOUNT_PATTERN.sub(replace, text)

    def _replace_usd_amounts(self, text: str) -> str:
        """Convert explicitly marked US-dollar amounts; leave bare ``$`` alone."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            if amount is None:
                return match.group()
            integer_text, separator, fraction = amount.partition(",")
            integer_text = integer_text.replace(".", "").replace(" ", "")
            if not integer_text.isdigit() or (
                len(integer_text) > 1 and integer_text.startswith("0")
            ):
                return match.group()
            value = int(integer_text)
            if value > self.max_value or (
                separator and (not fraction.isdigit() or len(fraction) not in {1, 2})
            ):
                return match.group()

            words = f"{self._spell(value)} ABD doları"
            cents = int(fraction.ljust(2, "0")) if fraction else 0
            if cents:
                words += f" {self._spell(cents)} sent"
            sign = match.group("sign")
            if sign in {"-", "−"}:
                words = f"eksi {words}"
            elif sign == "+":
                words = f"artı {words}"
            return words

        return self._USD_AMOUNT_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        tens, units = divmod(value, 10)
        if tens == 0:
            return "" if units == 0 else self._units[units]
        parts = [self._tens[tens]]
        if units:
            parts.append(self._units[units])
        return " ".join(parts)

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        parts = []
        if hundreds:
            if hundreds > 1:
                parts.append(self._units[hundreds])
            parts.append("yüz")
        under_hundred = self._under_hundred(remainder)
        if under_hundred:
            parts.append(under_hundred)
        return " ".join(parts)

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._units[0]
        parts: list[str] = []
        group_index = 0
        while value:
            value, group = divmod(value, 1000)
            if group:
                group_words = self._under_thousand(group)
                if group_index == 1 and group == 1:
                    group_words = ""
                scale = self._scales[group_index]
                parts.append(" ".join(part for part in (group_words, scale) if part))
            group_index += 1
        return " ".join(reversed(parts))


class TurkishWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert Turkish cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest cardinal integer accepted by this parser.
    """

    digits_to_words_normalizer_class = TurkishDigitsToWordsNumberNormalizer
    max_value = TurkishDigitsToWordsNumberNormalizer.max_value
    # This parser supports cardinal integers only. Keep neighboring words that
    # introduce other numeric constructions from being partially consumed.
    _unsupported_number_prefix_words = frozenset({"eksi", "negatif", "artı"})
    _unsupported_number_context_words = frozenset(
        {
            "virgül",  # decimal separator in spoken numeric expressions
            "tam",
            "onda",
            "yüzde",
            "binde",
            "lira",
            "lirası",
            "kuruş",
            "kuruşu",
            "saat",
            "dakika",
            "dakikası",
            "saniye",
            "saniyesi",
            "geçe",
            "kala",
            "bölü",
            # Common denominator-first fraction forms with the locative suffix.
            "ikide",
            "üçte",
            "dörtte",
            "beşte",
            "altıda",
            "yedide",
            "sekizde",
            "dokuzda",
            "yirmide",
            "otuzda",
            "kırkta",
            "ellide",
            "altmışta",
            "yetmişte",
            "seksende",
            "doksanda",
            "ocak",
            "şubat",
            "mart",
            "nisan",
            "mayıs",
            "haziran",
            "temmuz",
            "ağustos",
            "eylül",
            "ekim",
            "kasım",
            "aralık",
            # Common word-formed ordinal endings; the parser does not convert
            # ordinals, and must not convert the preceding cardinal prefix.
            "birinci",
            "ikinci",
            "üçüncü",
            "dördüncü",
            "beşinci",
            "altıncı",
            "yedinci",
            "sekizinci",
            "dokuzuncu",
            "onuncu",
            "yirminci",
            "otuzuncu",
            "kırkıncı",
            "ellinci",
            "altmışıncı",
            "yetmişinci",
            "sekseninci",
            "doksanıncı",
            "yüzüncü",
            "bininci",
            "milyonuncu",
            "milyarıncı",
            "trilyonuncu",
        }
    )
    _ordinal_words = frozenset(
        {
            "birinci",
            "ikinci",
            "üçüncü",
            "dördüncü",
            "beşinci",
            "altıncı",
            "yedinci",
            "sekizinci",
            "dokuzuncu",
            "onuncu",
            "yirminci",
            "otuzuncu",
            "kırkıncı",
            "ellinci",
            "altmışıncı",
            "yetmişinci",
            "sekseninci",
            "doksanıncı",
            "yüzüncü",
            "bininci",
            "milyonuncu",
            "milyarıncı",
            "trilyonuncu",
        }
    )
    # Common noun inflections after an ordinal. This intentionally remains a
    # finite guard rather than a general Turkish morphology analyzer.
    _ordinal_inflections = frozenset(
        {
            "a",
            "da",
            "dan",
            "de",
            "den",
            "e",
            "i",
            "in",
            "ı",
            "ın",
            "la",
            "lar",
            "larda",
            "lardan",
            "larla",
            "lerde",
            "lerden",
            "lerle",
            "ları",
            "larına",
            "larının",
            "le",
            "ler",
            "leri",
            "lerine",
            "lerinin",
            "nin",
            "nın",
            "nun",
            "nün",
            "sı",
            "sıdan",
            "sında",
            "sından",
            "sinde",
            "sinden",
            "sini",
            "sinin",
            "si",
            "su",
            "sü",
            "ta",
            "tan",
            "te",
            "ten",
            "u",
            "un",
            "ü",
            "ün",
            "ya",
            "ye",
            "yı",
            "yi",
            "yu",
            "yü",
        }
    )
    _TURKISH_SCALES = _TURKISH_SCALES
    _NUMBER_WORDS = _TURKISH_NUMBER_WORDS
    _UNIT_VALUES = {word: value for value, word in enumerate(_TURKISH_UNITS)}
    _TENS_VALUES = {
        word: value * 10 for value, word in enumerate(_TURKISH_TENS) if word
    }

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Lowercase with Turkish dotted and dotless I rules."""
        return super()._normalize_word(
            word.translate(str.maketrans({"I": "ı", "İ": "i"}))
        )

    @classmethod
    def _split_compound(cls, word: str) -> list[str] | None:
        """Accept one written Turkish number word, not a fused word sequence."""
        return [word] if word in cls._NUMBER_WORDS else None

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word == "sıfır":
            return 0, start + 1
        if word == "on" and start + 1 < len(words):
            unit = cls._UNIT_VALUES.get(words[start + 1])
            if unit is not None and unit > 0:
                return 10 + unit, start + 2
        tens = cls._TENS_VALUES.get(word)
        if tens is not None:
            end = start + 1
            if end < len(words):
                unit = cls._UNIT_VALUES.get(words[end])
                if unit is not None and unit > 0:
                    return tens + unit, end + 1
            return tens, end
        unit = cls._UNIT_VALUES.get(word)
        return None if unit is None else (unit, start + 1)

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] == "yüz":
            value, end = 100, start + 1
        elif (
            start + 1 < len(words)
            and words[start + 1] == "yüz"
            and cls._UNIT_VALUES.get(words[start]) in range(2, 10)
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
    def _parse_lexemes(cls, words: list[str]) -> tuple[int, int] | None:
        total = 0
        current = 0
        have_current = False
        last_scale = float("inf")
        position = 0
        while position < len(words):
            scale = cls._TURKISH_SCALES.get(words[position])
            if scale is not None:
                if (
                    current == 0
                    and not have_current
                    and scale == 1_000
                    and scale < last_scale
                ):
                    coefficient = 1
                elif have_current and current > 0:
                    coefficient = current
                else:
                    return None
                # Turkish omits ``bir`` before ``yüz`` and ``bin`` but
                # requires it before ``milyon`` and larger named magnitudes.
                if scale == 1_000 and have_current and coefficient == 1:
                    return None
                if scale >= last_scale:
                    return None
                total += coefficient * scale
                last_scale = scale
                current = 0
                have_current = False
                position += 1
                continue

            group = cls._parse_under_thousand(words, position)
            if group is None or have_current:
                return None
            current, position = group
            have_current = True

        if not have_current and total == 0:
            return None
        if have_current and total > 0 and current == 0:
            return None
        return total + current, position

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        lexemes: list[str] = []
        end_by_lexeme: dict[int, int] = {}
        for token_index in range(start, len(words)):
            pieces = cls._split_compound(words[token_index])
            if pieces is None:
                break
            lexemes.extend(pieces)
            end_by_lexeme[len(lexemes)] = token_index + 1
        if not lexemes:
            return None
        parsed = cls._parse_lexemes(lexemes)
        if parsed is None:
            return None
        value, lexeme_end = parsed
        word_end = end_by_lexeme.get(lexeme_end)
        if word_end is None:
            return None
        return value, word_end

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return cls._split_compound(word) is not None

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        """Require context for standalone ``bir`` and ``yüz`` homonyms."""
        parsed = cls._parse_number_words(words, start)
        if parsed is None:
            return False
        end = parsed[1]
        if words[start] == "bir":
            return end > start + 1
        if words[start] == "yüz" and end == start + 1:
            # Bare ``yüz`` also means ``face``. In a numeral modifying a noun,
            # it is followed by a nonnumeric word (e.g. ``yüz kitap``).
            return end < len(words) and words[end] not in cls._NUMBER_WORDS
        return True

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Avoid partially converting cardinals before inflected ordinals."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if end >= len(words):
            return True

        following = words[end]
        for ordinal in cls._ordinal_words:
            if following.startswith(ordinal):
                suffix = following[len(ordinal) :]
                if suffix in cls._ordinal_inflections:
                    return False
        return True
