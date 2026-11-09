"""Haitian Creole numeric expression normalization.

References:
https://catalog.ldc.upenn.edu/docs/LDC2017S03/LSP_201_final.pdf
https://www.howtocreole.com/2017/06/numbers-over-hundred-haitian-creole.html
https://www.omniglot.com/language/numbers/haitiancreole.htm

The reverse renderer supports cardinal integers through 999,999,999,999,
comma- and point-decimal readings, negative values, percentages, and explicit
HTG/USD/CAD/EUR amounts. It also reads scientific notation compositionally
without evaluating the exponent. Unsupported or ambiguous formats are
preserved.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class HaitianCreoleDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Haitian Creole cardinal integers.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _ones = ("zewo", "en", "de", "twa", "kat", "senk", "sis", "sèt", "wit", "nèf")
    _teens = (
        "dis",
        "onz",
        "douz",
        "trèz",
        "katòz",
        "kenz",
        "sèz",
        "disèt",
        "dizwit",
        "diznèf",
    )
    _tens = {2: "ven", 3: "trant", 4: "karant", 5: "senkant", 6: "swasant"}
    # How-To Creole's 20–59 and 60–100 tables show irregular fused forms
    # (for example, ``vennsenk`` and ``trannde``), not concatenated cardinals.
    _compound_tens = {
        21: "venteyen",
        22: "vennde",
        23: "venntwa",
        24: "vennkat",
        25: "vennsenk",
        26: "vennsis",
        27: "vennsèt",
        28: "ventuit",
        29: "ventnèf",
        31: "tranteyen",
        32: "trannde",
        33: "tranntwa",
        34: "trannkat",
        35: "trannsenk",
        36: "trannsis",
        37: "trannsèt",
        38: "trantuit",
        39: "trantnèf",
        41: "karanteyen",
        42: "karannde",
        43: "karanntwa",
        44: "karannkat",
        45: "karannsenk",
        46: "karannsis",
        47: "karannsèt",
        48: "karantuit",
        49: "karantnèf",
        51: "senkanteyen",
        52: "senkannde",
        53: "senkanntwa",
        54: "senkannkat",
        55: "senkannsenk",
        56: "senkannsis",
        57: "senkannsèt",
        58: "senkantuit",
        59: "senkantnèf",
        61: "swasanteyen",
        62: "swasannde",
        63: "swasanntwa",
        64: "swasannkat",
        65: "swasannsenk",
        66: "swasannsis",
        67: "swasannsèt",
        68: "swasantuit",
        69: "swasantnèf",
    }
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[+\-−]?\p{Nd}+"
        r"(?:[.,]\p{Nd}+)?(?:\s*[%％])?"
        r"(?:\s*\+\s*[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?(?:\s*[%％])?|"
        r"\s+[\-−]\s+\p{Nd}+(?:[.,]\p{Nd}+)?(?:\s*[%％])?|"
        r"[\-−](?=\p{Nd})\p{Nd}+(?:[.,]\p{Nd}+)?(?:\s*[%％])?|"
        r"\s*[*/×÷]\s*[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?(?:\s*[%％])?)+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _CURRENCY_AMOUNT = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix>HTG|USD|CAD|EUR|€)\s*"
        r"(?P<prefix_amount>\p{Nd}+(?:\.\p{Nd}+)?)|"
        r"(?P<suffix_amount>\p{Nd}+(?:\.\p{Nd}+)?)\s*"
        r"(?P<suffix>HTG|USD|CAD|EUR))"
        r"(?![\p{L}\p{M}\p{N},:/+\-−]|[.]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}])"
        r"[+\-−]?(?:(?:HTG|USD|CAD|EUR|€)\s*[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?|"
        r"\p{Nd}+(?:[.,]\p{Nd}+)?\s*(?:HTG|USD|CAD|EUR))"
        r"(?![\p{L}\p{M}\p{N}])",
        flags=regex.IGNORECASE,
    )
    _GOURDE_SYMBOL_AMOUNT = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}])"
        r"(?P<sign_before>[+\-−]?)(?:(?:G\s*(?P<prefix_amount>\p{Nd}+(?:\.\p{Nd}+)?)|"
        r"(?P<suffix_amount>\p{Nd}+(?:\.\p{Nd}+)?)\s*G))"
        r"(?![\p{L}\p{M}\p{N}])",
        flags=regex.IGNORECASE,
    )
    _GOURDE_SYMBOL_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}])"
        r"[+\-−]?(?:G\s*[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?|"
        r"\p{Nd}+(?:[.,]\p{Nd}+)?\s*G)"
        r"(?![\p{L}\p{M}\p{N}])",
        flags=regex.IGNORECASE,
    )

    def __init__(self, currency_locale: str | None = None) -> None:
        """Initialize locale-aware currency-symbol handling.

        Args:
            currency_locale: Optional language-country locale. The ``G``
                symbol is interpreted as Haitian gourdes only for Haiti.
        """
        country = (
            currency_locale.replace("_", "-").split("-")[-1].upper()
            if currency_locale
            else ""
        )
        self._locale_gourde_symbol = country in {"HT", "HTI"}

    def qualify_locale_currency_symbols(self, text: str) -> str:
        """Resolve ``G`` as HTG only when the configured locale is Haiti."""
        if not self._locale_gourde_symbol:
            return text

        def qualify(match: regex.Match[str]) -> str:
            sign = match.group("sign_before") or ""
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            qualified = f"{sign}HTG {amount}"
            return (
                qualified
                if self._is_supported_gourde_amount(qualified)
                else match.group()
            )

        return self._GOURDE_SYMBOL_AMOUNT.sub(qualify, text)

    @classmethod
    def _is_supported_gourde_amount(cls, text: str) -> bool:
        """Return whether an explicitly identified HTG amount is renderable."""
        match = cls._CURRENCY_AMOUNT.fullmatch(text)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        integer, separator, fraction = amount.partition(".")
        integer = cls._ascii_digits(integer)
        fraction = cls._ascii_digits(fraction)
        return (
            not (len(integer) > 1 and integer.startswith("0"))
            and (not separator or len(fraction) == 2)
            and int(integer) <= cls.max_value
        )

    def __call__(self, text: str) -> str:
        """Convert supported numeric expressions in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported integers spelled in Haitian Creole.
        """
        text, originals = self.protect_unsupported_numbers(text)
        text = self._CURRENCY_AMOUNT.sub(self._replace_currency_amount, text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            alternate_decimal_separator=",",
            decimal_word="pwen desimal",
            negative_word="mwens",
            positive_word="plis",
            percent_words=" pousan",
            fractional_reading="digits",
            ambiguous_three_digit_fraction=True,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, originals)

    def protect_unsupported_numbers(
        self,
        text: str,
        supported_pattern=None,
        currency_markers=None,
        additional_pattern=None,
    ):
        """Allow validated explicit HTG, USD, CAD, and EUR amounts through protection."""

        def is_supported(token: str) -> bool:
            token = token.strip()
            if self._scientific_components(token) is not None:
                return True
            match = self._CURRENCY_AMOUNT.fullmatch(token)
            if match is None:
                if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
                    token,
                    max_value=self.max_value,
                    decimal_separators=(".", ","),
                    allow_positive_sign=True,
                    ambiguous_three_digit_fraction=True,
                ):
                    return False
                number_match = BaseNumberNormalizer._decimal_percent_expression_pattern(
                    (".", ","), allow_positive_sign=True
                ).fullmatch(token)
                if number_match is None:
                    return False
                fraction = number_match.group("fraction")
                return fraction is None or len(fraction) <= 18
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer, separator, fraction = amount.partition(".")
            integer = self._ascii_digits(integer)
            fraction = self._ascii_digits(fraction)
            if len(integer) > 1 and integer.startswith("0"):
                return False
            if separator and len(fraction) != 2:
                return False
            return int(integer) <= self.max_value

        text = self.qualify_locale_currency_symbols(text)
        extra_patterns = [
            self._CURRENCY_CANDIDATE,
            self._GOURDE_SYMBOL_CANDIDATE,
            self._ARITHMETIC_PATTERN,
        ]
        if additional_pattern is not None:
            extra_patterns.append(additional_pattern)
        extra_flags = regex.IGNORECASE
        for pattern in extra_patterns:
            extra_flags |= pattern.flags
        extra = regex.compile(
            "(?:" + "|".join(pattern.pattern for pattern in extra_patterns) + ")",
            flags=extra_flags,
        )
        return super().protect_unsupported_numbers(
            text,
            supported_pattern=is_supported,
            currency_markers=currency_markers,
            additional_pattern=extra,
        )

    @classmethod
    def _scientific_components(
        cls, token: str
    ) -> tuple[str, str, str, str, str] | None:
        """Parse scientific notation with either accepted decimal mark."""
        for separator in (".", ","):
            components = BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=separator, max_value=cls.max_value
            )
            if components is None:
                continue
            _, integer_digits, _, _, _ = components
            if len(integer_digits) == 1 and integer_digits != "0":
                return components
        return None

    @classmethod
    def _replace_scientific(cls, match: regex.Match[str]) -> str:
        """Read a scientific expression using Haitian Creole math terms."""
        components = cls._scientific_components(match.group())
        if components is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent_digits = components
        normalizer = cls()
        mantissa = normalizer._spell(int(integer))
        if fraction:
            mantissa += " pwen desimal " + " ".join(
                normalizer._spell(int(digit)) for digit in fraction
            )
        exponent = normalizer._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "mwens " + exponent
        elif exponent_sign == "+":
            exponent = "plis " + exponent
        if sign in {"-", "−"}:
            mantissa = "mwens " + mantissa
        elif sign == "+":
            mantissa = "plis " + mantissa
        return f"{mantissa} miltipliye pa dis ak ekspozan {exponent}"

    @staticmethod
    def _ascii_digits(digits: str) -> str:
        return "".join(str(int(char)) if char.isdecimal() else char for char in digits)

    def _replace_currency_amount(self, match: regex.Match[str]) -> str:
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        code = (match.group("prefix") or match.group("suffix")).upper()
        if code == "€":
            code = "EUR"
        integer, separator, fraction = amount.partition(".")
        integer = self._ascii_digits(integer)
        fraction = self._ascii_digits(fraction)
        if (len(integer) > 1 and integer.startswith("0")) or int(
            integer
        ) > self.max_value:
            return match.group()
        if separator and len(fraction) != 2:
            return match.group()

        major = int(integer)
        major_words = "yon" if major == 1 else self._spell(major)
        if code == "HTG":
            major_name, minor_name = "goud", "santim"
        elif code == "USD":
            major_name, minor_name = "dola ameriken", "santim ameriken"
        elif code == "EUR":
            major_name, minor_name = "ero", "santim"
        else:
            major_name, minor_name = "dola kanadyen", "santim"
        words = f"{major_words} {major_name}"
        if separator and int(fraction):
            minor = int(fraction)
            words += f" ak {self._spell(minor)} {minor_name}"
        if match.group("sign") in {"-", "−"}:
            words = f"mwens {words}"
        elif match.group("sign") == "+":
            words = f"plis {words}"
        return words

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._ones[value]
        if value < 20:
            return self._teens[value - 10]
        if value < 70:
            tens, ones = divmod(value, 10)
            if not ones:
                return self._tens[tens]
            return self._compound_tens[value]
        if value < 80:
            if value == 70:
                return "swasanndis"
            return "swasann" + self._teens[value - 70]
        if value < 90:
            return "katreven" + (self._ones[value - 80] if value > 80 else "")
        return "katreven" + self._teens[value - 90]

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        hundreds, remainder = divmod(value, 100)
        prefix = "san" if hundreds == 1 else self._ones[hundreds] + " san"
        if not remainder:
            return prefix
        return prefix + " " + self._under_hundred(remainder)

    def _under_million(self, value: int) -> str:
        thousands, remainder = divmod(value, 1000)
        if not thousands:
            return self._under_thousand(remainder)
        prefix = "mil" if thousands == 1 else self._under_thousand(thousands) + " mil"
        if not remainder:
            return prefix
        return prefix + " " + self._under_thousand(remainder)

    def _spell(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        if value < 1_000:
            return self._under_thousand(value)
        if value < 1_000_000:
            return self._under_million(value)
        if value >= 1_000_000_000:
            billions, remainder = divmod(value, 1_000_000_000)
            prefix = (
                "en milya"
                if billions == 1
                else self._under_thousand(billions) + " milya"
            )
            return prefix if not remainder else prefix + " " + self._spell(remainder)
        millions, remainder = divmod(value, 1_000_000)
        prefix = (
            "yon milyon"
            if millions == 1
            else self._under_thousand(millions) + " milyon"
        )
        return (
            prefix if not remainder else prefix + " " + self._under_million(remainder)
        )


class HaitianCreoleWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Standard Haitian Creole cardinal expressions.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = HaitianCreoleDigitsToWordsNumberNormalizer
    # How-To Creole documents ``en milya kat san milyon de san mil`` as
    # 1,400,200,000 and states that billion groups compose like lower scales.
    max_value = 999_999_999_999
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:[-‐‑][\p{L}\p{M}]+)*")
    _ones = {
        "zewo": 0,
        "en": 1,
        "yon": 1,
        "de": 2,
        "twa": 3,
        "kat": 4,
        "senk": 5,
        "sis": 6,
        "sèt": 7,
        "wit": 8,
        "uit": 8,
        "nèf": 9,
    }
    _teens = {
        "dis": 10,
        "onz": 11,
        "douz": 12,
        "trèz": 13,
        "katòz": 14,
        "katoz": 14,
        "kenz": 15,
        "sèz": 16,
        "disèt": 17,
        "dizwit": 18,
        "dizuit": 18,
        "diznèf": 19,
    }
    _tens = {
        "ven": 20,
        "trant": 30,
        "karant": 40,
        "senkant": 50,
        "swasant": 60,
    }
    _under_hundred = {**_ones, **_teens, **_tens}
    # The general composition is supported by the LDC number table. These
    # maps include the renderer's established forms; sourced aliases below
    # cover attested IPN spellings with nasal assimilation and spacing.
    for _tens_word, _tens_value in _tens.items():
        for _unit_word, _unit_value in _ones.items():
            if not _unit_value or _unit_word == "yon":
                continue
            _under_hundred[_tens_word + _unit_word] = _tens_value + _unit_value
    _under_hundred["venteyen"] = 21
    _under_hundred["swasanndis"] = 70
    _under_hundred["katreven"] = 80
    _under_hundred["katrevendis"] = 90
    for _teen_word, _teen_value in _teens.items():
        if 11 <= _teen_value <= 19:
            _under_hundred["swasann" + _teen_word] = 70 + _teen_value - 10
            _under_hundred["katreven" + _teen_word] = 90 + _teen_value - 10
            # How-To Creole lists the 70s and 90s with a hyphen between the
            # base and the additive teen (for example, ``swasann-onz`` and
            # ``katreven-dis``). The tokenizer keeps each form as one token.
            _under_hundred["swasann-" + _teen_word] = 70 + _teen_value - 10
            _under_hundred["katreven-" + _teen_word] = 80 + _teen_value
    for _unit_word, _unit_value in _ones.items():
        if 1 <= _unit_value <= 9 and _unit_word != "yon":
            _under_hundred["katreven" + _unit_word] = 80 + _unit_value
            _under_hundred["katreven-" + _unit_word] = 80 + _unit_value
    _under_hundred["swasann-dis"] = 70
    _under_hundred["katreven-dis"] = 90
    _under_hundred_aliases = {
        # LDC's standard-IPN table, including its accepted split spellings.
        "vennde": 22,
        "venntwa": 23,
        "vennkat": 24,
        "vennsenk": 25,
        "vennsis": 26,
        "vennsèt": 27,
        "ventuit": 28,
        "ventnèf": 29,
        "tranteyen": 31,
        "trannde": 32,
        "tranntwa": 33,
        "trannkat": 34,
        "trannsenk": 35,
        "trannsis": 36,
        "trannsèt": 37,
        "trantuit": 38,
        "trantnèf": 39,
        "karanteyen": 41,
        "karannde": 42,
        "karann-de": 42,  # How-To Creole's explicitly hyphenated 742 example.
        "karanntwa": 43,
        "karannkat": 44,
        "karannsenk": 45,
        "karannsis": 46,
        "karannsèt": 47,
        "karantuit": 48,
        "karantnèf": 49,
        "senkanteyen": 51,
        "senkannde": 52,
        "senkanntwa": 53,
        "senkannkat": 54,
        "senkannsenk": 55,
        "senkannsis": 56,
        "senkannsèt": 57,
        "senkantuit": 58,
        "senkantnèf": 59,
        "swasanteyen": 61,
        "swasannde": 62,
        "swasanntwa": 63,
        "swasannkat": 64,
        "swasannsenk": 65,
        "swasannsis": 66,
        "swasannsèt": 67,
        "swasantuit": 68,
        "swasantnèf": 69,
        "swasannonz": 71,
        "swasanndouz": 72,
        "swasanntrèz": 73,
        "swasannkatòz": 74,
        "swasannkenz": 75,
        "swasannsèz": 76,
        "swasanndisèt": 77,
        "swasanndizuit": 78,
        "swasanndizwit": 78,
        "swasanndiznèf": 79,
        "katrevenen": 81,
        "katrevende": 82,
        "katreventwa": 83,
        "katrevenkat": 84,
        "katrevensenk": 85,
        "katrevensis": 86,
        "katrevensèt": 87,
        "katrevenuit": 88,
        "katrevennèf": 89,
        "katrevenonz": 91,
        "katrevendouz": 92,
        "katreventrèz": 93,
        "katrevenkatòz": 94,
        "katrevenkenz": 95,
        "katrevensèz": 96,
        "katrevendisèt": 97,
        "katrevendizuit": 98,
        "katrevendizwit": 98,
        "katrevendiznèf": 99,
    }
    _under_hundred.update(_under_hundred_aliases)
    _spaced_under_hundred = {
        ("karant", "uit"): 48,
        ("karant", "nèf"): 49,
        ("swasant", "nèf"): 69,
    }
    _scale_values = {"mil": 1_000, "milyon": 1_000_000, "milya": 1_000_000_000}
    _number_words = (
        set(_under_hundred)
        | {"karant", "uit", "nèf", "swasant"}
        | set(_scale_values)
        | {"san"}
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int, end: int
    ) -> tuple[int, int] | None:
        if end - start == 1:
            value = cls._under_hundred.get(words[start])
            return None if value is None else (value, end)
        if end - start == 2:
            value = cls._spaced_under_hundred.get((words[start], words[start + 1]))
            return None if value is None else (value, end)
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int
    ) -> tuple[int, int] | None:
        if start >= end:
            return None
        hundred_markers = [
            index for index in range(start, end) if words[index] == "san"
        ]
        if not hundred_markers:
            return cls._parse_under_hundred(words, start, end)
        if len(hundred_markers) != 1:
            return None
        marker = hundred_markers[0]
        if marker == start:
            hundreds = 100
        else:
            coefficient = cls._parse_under_hundred(words, start, marker)
            if coefficient is None or coefficient[1] != marker:
                return None
            if not 2 <= coefficient[0] <= 9:
                return None
            hundreds = coefficient[0] * 100
        if marker + 1 == end:
            return hundreds, end
        remainder = cls._parse_under_hundred(words, marker + 1, end)
        if remainder is None or remainder[1] != end or remainder[0] == 0:
            return None
        return hundreds + remainder[0], end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None

        total = 0
        cursor = start
        previous_scale = cls.max_value + 1
        found_scale = False
        for marker in range(start, end):
            scale = cls._scale_values.get(words[marker])
            if scale is None:
                continue
            if scale >= previous_scale:
                return None
            if marker == cursor:
                if found_scale or scale != 1_000:
                    return None
                coefficient = 1
            else:
                group = cls._parse_under_thousand(words, cursor, marker)
                if group is None or group[1] != marker or group[0] == 0:
                    return None
                coefficient = group[0]
                if scale == 1_000 and coefficient == 1:
                    return None
            total += coefficient * scale
            cursor = marker + 1
            previous_scale = scale
            found_scale = True

        if cursor < end:
            remainder = cls._parse_under_thousand(words, cursor, end)
            if remainder is None or remainder[1] != end:
                return None
            if found_scale and remainder[0] == 0:
                return None
            total += remainder[0]
        elif not found_scale:
            parsed = cls._parse_under_thousand(words, start, end)
            if parsed is None or parsed[1] != end:
                return None
            total = parsed[0]

        if end - start == 1 and words[start] in {"en", "yon"}:
            return None
        if total > cls.max_value:
            return None
        return total, end
