"""Croatian nominative cardinal and numeric-expression normalization.

References:
https://elon.io/grammar/croatian/numbers/cardinals-11-100
https://elon.io/grammar/croatian/numbers/cardinals-0-10
https://www.unicode.org/cldr/charts/43/verify/numbers/hr.html
https://elon.io/grammar/croatian/numbers/fractions-and-approximation
https://elon.io/grammar/croatian/numbers/reading-numbers-aloud
https://www.euro.rozp.hr/index.php/zanimljivosti/kaze-li-se-pet-centi-ili-pet-centa-iz-instituta-za-jezik-i-jezikoslovlje-napokon-su-okon-cali-dilemu
https://hjp.znanje.hr/index.php?id=fFtiXhg%3D&show=search_by_id
https://zir.nsk.hr/theses/ffos%3A1771/download?file_number=0
https://www.ecb.europa.eu/euro/coins/html/hr.en.html
https://hemed.hr/Default.aspx?sid=22068
https://edutorij-admin-api.carnet.hr/storage/extracted/2259140/html/207_zapis_decimalnim_brojem_i_razlomkom.html
https://edutorij-admin-api.carnet.hr/api/files/423a0ba0-4a83-485d-9297-c09a886f174c/download/703098/MATEMATIKA%208.pdf
https://www.edutec.hr/znanstveni-zapis-broja-3/
https://www.cbbh.ba/Content/Read/19?lang=bs&title=Nov%C3%84%C2%8Danice-KM

Supports nonnegative cardinal integers through 999,999,999,999. Compound
numbers use the standard Croatian stacked form and accept the optional ``i``
in the sourced positions before the final component.
Digit-to-words additionally supports comma decimals, negative values,
percentages, explicitly marked EUR/euro amounts, and scientific notation.
Decimal fractions use Croatian agreement with ``cijelo``, ``cijela``, or
``cijelih`` and a cardinal reading unless they contain zeroes, which are read
digitwise to preserve written precision. Explicit EUR and BAM/KM amounts
support up to two minor-unit digits; unsupported forms remain unchanged.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class CroatianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Croatian numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer component.
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _ones = (
        "nula",
        "jedan",
        "dva",
        "tri",
        "četiri",
        "pet",
        "šest",
        "sedam",
        "osam",
        "devet",
    )
    _teens = (
        "deset",
        "jedanaest",
        "dvanaest",
        "trinaest",
        "četrnaest",
        "petnaest",
        "šesnaest",
        "sedamnaest",
        "osamnaest",
        "devetnaest",
    )
    _tens = (
        "",
        "",
        "dvadeset",
        "trideset",
        "četrdeset",
        "pedeset",
        "šezdeset",
        "sedamdeset",
        "osamdeset",
        "devedeset",
    )
    _hundreds = (
        "",
        "sto",
        "dvjesto",
        "tristo",
        "četiristo",
        "petsto",
        "šeststo",
        "sedamsto",
        "osamsto",
        "devetsto",
    )
    # Croatian is also an official language of Bosnia and Herzegovina, whose
    # convertible mark is written BAM or KM. Keep the currency explicit so a
    # Croatian transcript never causes a currency to be inferred from language.
    _BAM_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:BAM)|KM)\s*"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>"
        r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)\s*(?P<suffix>(?i:BAM)|KM))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _BAM_ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:(?:BAM|KM)\s*\p{Nd}+(?:[.,]\p{Nd}+)?"
        r"(?:\s*[+\-−]\s*\p{Nd}+(?:[.,]\p{Nd}+)?)+|"
        r"\p{Nd}+(?:[.,]\p{Nd}+)?"
        r"(?:\s*[+\-−]\s*\p{Nd}+(?:[.,]\p{Nd}+)?)+"
        r"\s*(?:BAM|KM))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE | regex.VERBOSE,
    )
    _EUR_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*(?:EUR|€)\s*[+\-−]?"
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))|"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        r"\s*(?:EUR|€))(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Convert supported Croatian numeric expressions to words.

        Args:
            text: Croatian text containing numeric expressions.

        Returns:
            Text with supported expressions verbalized and unsupported forms
            preserved.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_bam_amounts(text)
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
        )
        text = self._replace_croatian_decimals(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="zarez",
            negative_word="minus",
            percent_words=" posto",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="cardinal",
            ambiguous_three_digit_fraction=False,
            ambiguous_single_grouping_separator=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicitly marked euros with Croatian numeral government.

        Args:
            value: Whole-euro amount.
            fraction: One or two source fractional digits, if present.
            negative: Whether the source amount has a minus sign.

        Returns:
            Croatian words for the amount and any nonzero cent amount.
        """
        words = self._spell(value)
        last_two = value % 100
        if value % 10 == 1 and last_two != 11:
            major_unit = "euro"
        else:
            major_unit = "eura"
        parts = [f"{words} {major_unit}"]
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_words = self._spell(cents)
                last_two_cents = cents % 100
                if cents % 10 == 1 and last_two_cents != 11:
                    minor_unit = "cent"
                elif 2 <= cents % 10 <= 4 and not 12 <= last_two_cents <= 14:
                    minor_unit = "centa"
                else:
                    # Croatian Institute recommends centa for five and more;
                    # centi is also accepted. Use centa as the canonical form.
                    minor_unit = "centa"
                parts.append(f"{cents_words} {minor_unit}")
        result = " i ".join(parts)
        return f"minus {result}" if negative else result

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Shield unsupported values while allowing sourced Croatian forms.

        Args:
            text: Text containing numeric expressions.

        Returns:
            Text with unsupported numeric expressions shielded and their
            original forms for later restoration.
        """

        def supported(token: str) -> bool:
            if cls._is_supported_bam_amount(token):
                return True
            if BaseNumberNormalizer._is_supported_euro_amount(
                token,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ):
                return True
            parts = cls._scientific_components(token)
            if parts is not None:
                _, integer, _, _, _ = parts
                return not (len(integer) > 1 and integer.startswith("0"))
            if cls._is_supported_scientific_percent(token):
                return True
            return BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=cls.max_value,
                decimal_separators=(",",),
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=False,
            )

        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=supported,
            currency_markers=("*",),
            additional_pattern=regex.compile(
                rf"(?:{cls._EUR_SCIENTIFIC_PATTERN.pattern}|{cls._BAM_AMOUNT_PATTERN.pattern}|"
                rf"{cls._BAM_ARITHMETIC_PATTERN.pattern})",
                flags=(
                    cls._EUR_SCIENTIFIC_PATTERN.flags
                    | cls._BAM_AMOUNT_PATTERN.flags
                    | cls._BAM_ARITHMETIC_PATTERN.flags
                ),
            ),
        )

    @classmethod
    def _is_supported_bam_amount(cls, token: str) -> bool:
        """Validate a complete, explicitly marked BAM/KM amount."""
        match = cls._BAM_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        before = match.group("sign_before") or ""
        after = match.group("sign_after") or ""
        if before and after:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        parsed = BaseNumberNormalizer._parse_euro_amount(
            amount,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
        )
        if parsed is None:
            return False
        value, fraction = parsed
        sign = before or after
        return not (
            sign in {"-", "−"}
            and value == 0
            and (fraction is None or not int(fraction))
        )

    def _replace_bam_amounts(self, text: str) -> str:
        """Render explicitly identified convertible marks in Croatian."""

        def replace(match: regex.Match[str]) -> str:
            before = match.group("sign_before") or ""
            after = match.group("sign_after") or ""
            if before and after:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=self.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
            )
            if parsed is None:
                return match.group()
            value, fraction = parsed
            sign = before or after
            rendered = self._render_bam_amount(value, fraction, sign in {"-", "−"})
            return f"plus {rendered}" if sign == "+" else rendered

        return self._BAM_AMOUNT_PATTERN.sub(replace, text)

    def _render_bam_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render mark and fening units with Croatian gender and number forms."""
        last_two = value % 100
        last_digit = value % 10
        words = self._spell(value)
        if last_digit == 1 and last_two != 11:
            words = self._replace_final_cardinal(words, "jedan", "jedna")
            major_unit = "konvertibilna marka"
        elif 2 <= last_digit <= 4 and not 12 <= last_two <= 14:
            words = self._replace_final_cardinal(words, "dva", "dvije")
            major_unit = "konvertibilne marke"
        else:
            major_unit = "konvertibilnih maraka"
        parts = [f"{words} {major_unit}"]
        if fraction is not None:
            fening_value = int(fraction.ljust(2, "0"))
            if fening_value:
                fening_words = self._spell(fening_value)
                fening_unit = (
                    "fening"
                    if fening_value % 10 == 1 and fening_value % 100 != 11
                    else "feninga"
                )
                parts.append(f"{fening_words} {fening_unit}")
        result = " i ".join(parts)
        return f"minus {result}" if negative else result

    @staticmethod
    def _replace_final_cardinal(text: str, source: str, target: str) -> str:
        """Apply feminine agreement to the final Croatian numeral component."""
        words = text.split()
        if words and words[-1] == source:
            words[-1] = target
        return " ".join(words)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Croatian comma-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation without evaluating its exponent."""
        return self._render_scientific_token(match.group())

    def _render_scientific_token(self, token: str) -> str:
        """Render one Croatian scientific literal without its percent sign."""
        parts = self._scientific_components(token)
        if parts is None:
            return token
        sign, integer, fraction, exponent_sign, exponent = parts
        if len(integer) > 1 and integer.startswith("0"):
            return token
        value = int(integer)
        mantissa_words = self._render_decimal_value(value, fraction or None, sign)
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "minus " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "plus " + exponent_words
        return (
            f"{mantissa_words} puta deset na potenciju s eksponentom "
            f"{exponent_words}"
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Append Croatian ``posto`` to scientific readings without evaluation."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_scientific_percent,
            self._render_scientific_token,
            " posto",
        )

    @classmethod
    def _is_supported_scientific_percent(cls, token: str) -> bool:
        """Validate Croatian scientific percentages using comma decimals."""
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if match is None:
            return False
        parts = cls._scientific_components(match.group("number"))
        if parts is None:
            return False
        _, integer, _, _, _ = parts
        return not (len(integer) > 1 and integer.startswith("0"))

    def _replace_croatian_decimals(self, text: str) -> str:
        """Render comma decimals with Croatian ``cijeli`` agreement."""
        grouping = (".", " ", "\u00a0", "\u202f")
        pattern = BaseNumberNormalizer._decimal_percent_expression_pattern(
            (",",), grouping, allow_positive_sign=True
        )

        def replace(match: regex.Match[str]) -> str:
            fraction = match.group("fraction")
            if fraction is None:
                return match.group()
            original = match.group()
            if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
                original,
                max_value=self.max_value,
                decimal_separators=(",",),
                grouping_separators=grouping,
                ambiguous_three_digit_fraction=False,
                allow_positive_sign=True,
            ):
                return original
            integer = match.group("integer")
            for separator in grouping:
                integer = integer.replace(separator, "")
            try:
                value = int("".join(str(int(char)) for char in integer))
                fraction = "".join(str(int(char)) for char in fraction)
            except ValueError:
                return original
            words = self._render_decimal_value(value, fraction, match.group("sign"))
            if match.group("percent"):
                words += " posto"
            return words

        return pattern.sub(replace, text)

    def _render_decimal_value(
        self, value: int, fraction: str | None, sign: str = ""
    ) -> str:
        """Render one Croatian decimal with whole-part gender/number agreement."""
        if fraction is None:
            words = self._spell(value)
        else:
            fraction = "".join(str(int(digit)) for digit in fraction)
            last_two = value % 100
            if value == 1:
                whole = "jedno cijelo"
            elif value % 10 == 1 and last_two != 11:
                whole = f"{self._spell(value)} cijelo"
            elif 2 <= value % 10 <= 4 and not 12 <= last_two <= 14:
                whole = f"{self._spell(value)} cijela"
            else:
                whole = f"{self._spell(value)} cijelih"
            if "0" in fraction:
                fractional_words = " ".join(
                    self._spell(int(digit)) for digit in fraction
                )
            else:
                fractional_words = self._spell(int(fraction))
            words = f"{whole} {fractional_words}"
        if sign in {"-", "−"}:
            return f"minus {words}"
        if sign == "+":
            return f"plus {words}"
        return words

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int, feminine: bool = False) -> str:
        if value == 0:
            return ""
        words = []
        hundreds, value = divmod(value, 100)
        if hundreds:
            words.append(self._hundreds[hundreds])
        if value >= 20:
            tens, ones = divmod(value, 10)
            words.append(self._tens[tens])
            if ones:
                words.append(
                    ("", "jedna", "dvije")[ones]
                    if feminine and ones <= 2
                    else self._ones[ones]
                )
        elif value >= 10:
            words.append(self._teens[value - 10])
        elif value:
            words.append(
                ("", "jedna", "dvije")[value]
                if feminine and value <= 2
                else self._ones[value]
            )
        return " ".join(words)

    @staticmethod
    def _thousand_form(value: int) -> str:
        if value == 1:
            return "tisuću"
        if 2 <= value % 10 <= 4 and not 12 <= value % 100 <= 14:
            return "tisuće"
        return "tisuća"

    @staticmethod
    def _billion_form(value: int) -> str:
        if value % 10 == 1 and value % 100 != 11:
            return "milijarda"
        if 2 <= value % 10 <= 4 and not 12 <= value % 100 <= 14:
            return "milijarde"
        return "milijardi"

    @staticmethod
    def _million_form(value: int) -> str:
        last_two = value % 100
        return "milijun" if value % 10 == 1 and last_two != 11 else "milijuna"

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._ones[0]
        groups = []
        billions, value = divmod(value, 1_000_000_000)
        millions, value = divmod(value, 1_000_000)
        thousands, value = divmod(value, 1_000)
        if billions:
            groups.append(
                f"{self._under_thousand(billions, feminine=True)} "
                f"{self._billion_form(billions)}"
            )
        if millions:
            form = self._million_form(millions)
            groups.append(f"{self._under_thousand(millions)} {form}")
        if thousands:
            prefix = (
                ""
                if thousands == 1
                else self._under_thousand(thousands, feminine=True) + " "
            )
            groups.append(prefix + self._thousand_form(thousands))
        if value:
            groups.append(self._under_thousand(value))
        return " ".join(groups)


class CroatianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Croatian nominative cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired reverse converter for API metadata.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = CroatianDigitsToWordsNumberNormalizer
    max_value = CroatianDigitsToWordsNumberNormalizer.max_value
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+")

    _units = {
        "nula": 0,
        "jedan": 1,
        "jedna": 1,
        "jedno": 1,
        "dva": 2,
        "dvije": 2,
        "tri": 3,
        "četiri": 4,
        "pet": 5,
        "šest": 6,
        "sedam": 7,
        "osam": 8,
        "devet": 9,
    }
    _unit_by_gender = {
        "m": {"jedan": 1, "dva": 2},
        "f": {"jedna": 1, "dvije": 2},
        "n": {"jedno": 1, "dva": 2, "dvije": 2},
    }
    _teens = {
        "deset": 10,
        "jedanaest": 11,
        "dvanaest": 12,
        "trinaest": 13,
        "četrnaest": 14,
        "petnaest": 15,
        "šesnaest": 16,
        "sedamnaest": 17,
        "osamnaest": 18,
        "devetnaest": 19,
    }
    _tens = {
        "dvadeset": 20,
        "trideset": 30,
        "četrdeset": 40,
        "pedeset": 50,
        "šezdeset": 60,
        "sedamdeset": 70,
        "osamdeset": 80,
        "devedeset": 90,
    }
    _hundreds = {
        "sto": 100,
        "dvjesto": 200,
        "dvjesta": 200,
        "tristo": 300,
        "četiristo": 400,
        "petsto": 500,
        "šeststo": 600,
        "sedamsto": 700,
        "osamsto": 800,
        "devetsto": 900,
    }
    _scales = {
        "tisuću": (1_000, "f", "one-thousand"),
        "tisuća": (1_000, "f", "thousand-plural"),
        "tisuće": (1_000, "f", "thousands-paucal"),
        "milijun": (1_000_000, "m", "million-singular"),
        "milijuna": (1_000_000, "m", "million-plural"),
        "milijarda": (1_000_000_000, "f", "billion-singular"),
        "milijarde": (1_000_000_000, "f", "billions-paucal"),
        "milijardi": (1_000_000_000, "f", "billions-plural"),
    }
    _number_words = (
        set(_units) | set(_teens) | set(_tens) | set(_hundreds) | set(_scales) | {"i"}
    )
    _ambiguous_singletons = {"jedan", "jedna", "jedno", "sto"}
    _currency_words = {
        "euro",
        "eura",
        "cent",
        "centa",
        "centi",
        "eur",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _unit_value(cls, word: str, gender: str | None) -> int | None:
        if gender is None:
            return cls._units.get(word)
        if word in cls._unit_by_gender[gender]:
            return cls._unit_by_gender[gender][word]
        value = cls._units.get(word)
        return (
            value if value is not None and value >= 3 else (0 if value == 0 else None)
        )

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int, end: int, gender: str | None = None
    ) -> int | None:
        if start >= end:
            return None
        if end - start == 1:
            word = words[start]
            unit = cls._unit_value(word, gender)
            if unit is not None:
                return unit
            if word in cls._teens:
                return cls._teens[word]
            return cls._tens.get(word)
        tens = cls._tens.get(words[start])
        if tens is None:
            return None
        unit_start = start + 1
        if unit_start < end and words[unit_start] == "i":
            unit_start += 1
        if unit_start + 1 != end:
            return None
        unit = cls._unit_value(words[unit_start], gender)
        if unit is None or not 1 <= unit <= 9:
            return None
        return tens + unit

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int, gender: str | None = None
    ) -> int | None:
        if start >= end:
            return None
        hundreds = cls._hundreds.get(words[start])
        if hundreds is None:
            return cls._parse_under_hundred(words, start, end, gender)
        if start + 1 == end:
            return hundreds
        remainder_start = start + 1
        if words[remainder_start] == "i":
            remainder_start += 1
            # ``i`` joins the final two number components. It cannot precede
            # a remainder that itself contains a tens-plus-unit construction.
            if end - remainder_start > 1:
                return None
        remainder = cls._parse_under_hundred(words, remainder_start, end, gender)
        if remainder is None or remainder == 0:
            return None
        return hundreds + remainder

    @classmethod
    def _scale_form_is_valid(cls, coefficient: int, word: str) -> bool:
        _, _, form = cls._scales[word]
        last_two = coefficient % 100
        last_digit = coefficient % 10
        one = last_digit == 1 and last_two != 11
        if form == "one-thousand":
            return coefficient == 1
        if form == "thousands-paucal":
            return 2 <= last_digit <= 4 and not 12 <= last_two <= 14
        if form == "thousand-plural":
            return not (
                coefficient == 1 or (2 <= last_digit <= 4 and not 12 <= last_two <= 14)
            )
        if form == "million-singular":
            return one
        if form == "million-plural":
            return not one
        if form == "billion-singular":
            return last_digit == 1 and last_two != 11
        if form == "billions-paucal":
            return 2 <= last_digit <= 4 and not 12 <= last_two <= 14
        return not (
            (last_digit == 1 and last_two != 11)
            or (2 <= last_digit <= 4 and not 12 <= last_two <= 14)
        )

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None

        markers = [index for index in range(start, end) if words[index] in cls._scales]
        if not markers:
            value = cls._parse_under_thousand(words, start, end)
            if value is None or (
                end - start == 1 and words[start] in cls._ambiguous_singletons
            ):
                return None
            return value, end

        total = 0
        cursor = start
        previous_scale = cls.max_value + 1
        for marker in markers:
            scale, gender, _ = cls._scales[words[marker]]
            if scale >= previous_scale:
                return None
            if marker == cursor:
                coefficient = 1
            else:
                coefficient = cls._parse_under_thousand(words, cursor, marker, gender)
                if coefficient is None or coefficient == 0:
                    return None
            if not cls._scale_form_is_valid(coefficient, words[marker]):
                return None
            total += coefficient * scale
            cursor = marker + 1
            previous_scale = scale

        if cursor < end:
            remainder_start = cursor
            has_conjunction = words[remainder_start] == "i"
            if has_conjunction:
                remainder_start += 1
            remainder = cls._parse_under_thousand(words, remainder_start, end)
            if remainder is None or remainder == 0:
                return None
            if has_conjunction and remainder >= 20:
                return None
            total += remainder
        if total > cls.max_value:
            return None
        return total, end

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Preserve unsupported currency phrases as complete expressions."""
        cursor = end
        while cursor < len(matches):
            gap = text[matches[cursor - 1].end() : matches[cursor].start()]
            if not gap or any(
                not (character.isspace() or character == ",") for character in gap
            ):
                break
            word = cls._normalize_word(matches[cursor].group())
            if word in cls._currency_words:
                return False
            if not cls._is_number_word(word):
                break
            cursor += 1
        return True
