"""Sindhi cardinal normalization using sourced Arabic-script forms."""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_SINDHI_FORMS = {
    0: "ٻڙي",
    1: "هِڪُ",
    2: "ٻه",
    3: "ٽي",
    4: "چار",
    5: "پنج",
    6: "ڇهه",
    7: "ست",
    8: "اٺ",
    9: "نو",
    10: "ڏهه",
    11: "يارنهن",
    12: "ٻارنهن",
    13: "تيرنهن",
    14: "چوڏنهن",
    15: "پندرنهن",
    16: "سورنهن",
    17: "سترنهن",
    18: "ارڙنهن",
    19: "اوڻيهه",
    20: "ويهه",
    21: "ايڪيهه",
    22: "ٻاويهه",
    23: "ٽيويهه",
    24: "چوويهه",
    25: "پنجويهه",
    26: "ڇويهه",
    27: "ستاويهه",
    28: "اٺاويهه",
    29: "اُڻٽيهه",
    30: "ٽيهه",
    31: "ايڪٽيهه",
    32: "ٻٽيهه",
    33: "ٽيٽيهه",
    34: "چوٽيهه",
    35: "پنجٽيهه",
    36: "ڇٽيهه",
    37: "ستٽيهه",
    38: "اٺٽيهه",
    39: "اُڻيتاليهه",
    40: "چاليهه",
    41: "ايڪيتاليهه",
    42: "ٻائيتاليهه",
    43: "ٽيتاليهه",
    44: "چوئيتاليهه",
    45: "پنجيتاليهه",
    46: "ڇائيتاليهه",
    47: "ستيتاليهه",
    48: "اٺيتاليهه",
    49: "اُڻونجاهه",
    50: "پنجاهه",
    51: "ايڪونجاهه",
    52: "ٻاونجاهه",
    53: "ٽيونجاهه",
    54: "چوونجاهه",
    55: "پنجونجاهه",
    56: "ڇاونجاهه",
    57: "ستونجاهه",
    58: "اٺونجاهه",
    59: "اُڻهٺِ",
    60: "سٺ",
    61: "ايڪهٺِ",
    62: "ٻاهٺِ",
    63: "ٽيهٺِ",
    64: "چوهٺِ",
    65: "پنجهٺِ",
    66: "ڇاهٺِ",
    67: "ستهٺِ",
    68: "اٺهٺِ",
    69: "اُڻهترِ",
    70: "ستر",
    71: "ايڪهتر",
    72: "ٻاهتر",
    73: "ٽيهتر",
    74: "چوهتر",
    75: "پنجهتر",
    76: "ڇاهتر",
    77: "ستهتر",
    78: "اٺهتر",
    79: "اُڻاسي",
    80: "اسي",
    81: "ايڪاسي",
    82: "ٻياسي",
    83: "ٽياسي",
    84: "چوراسي",
    85: "پنجاسي",
    86: "ڇهاسي",
    87: "ستاسي",
    88: "اٺاسي",
    89: "اُڻانوي",
    90: "نوي",
    91: "ايڪانوي",
    92: "ٻيانوي",
    93: "ٽيانوي",
    94: "چورانوي",
    95: "پنجانوي",
    96: "ڇهانوي",
    97: "ستانوي",
    98: "اٺانوي",
    99: "نوانوي",
    100: "سؤ",
    101: "هِڪُ سؤ هِڪُ",
    102: "ٻِڙو سؤ",
    103: "ٽِڙو سؤ",
    104: "چوڙو سؤ",
    105: "پنجو سؤ",
    106: "ڇهو سؤ",
    107: "ستيو سؤ",
    108: "اٺيو سؤ",
    109: "نڙو سؤ",
    110: "سؤ ڏهه",
    120: "ويهو سؤ",
    130: "ٽيهو سؤ",
    140: "چاليهو سؤ",
    150: "پنجيتاليهو سؤ",
    160: "سٺيو سؤ",
    170: "اسِيئو سؤ",
    180: "نويو سؤ",
    1_000: "هزار",
    10_000: "ڏھه ھزار",
    100_000: "لک",
    1_000_000: "ڏهه لک",
    10_000_000: "ڪروڙ",
    100_000_000: "ڏهه ڪروڙ",
    1_000_000_000: "ارب",
    100_000_000_000: "کرب",
}

# Sindhi Language Authority spellings that differ from the canonical forms
# used by the renderer. Keep these as numeric aliases instead of applying a
# broad ``ھ``/``ه`` substitution, since those letters are not interchangeable
# throughout Sindhi.
_SINDHI_ALIASES = {
    "هِڪِڙو": 1,
    "ھڪ": 1,
    "ا\u200cٺ": 8,
    "ڇھه": 6,
    "ڏھه": 10,
    "يارھن": 11,
    "ٻارھن": 12,
    "تيرھن": 13,
    "چوڏھن": 14,
    "پنڌرھن": 15,
    "سورھن": 16,
    "سترھن": 17,
    "ارڙھن": 18,
    "اُڻويھه": 19,
    "ويھه": 20,
    "ٽيھه": 30,
    "چاليھه": 40,
    "پنجاھه": 50,
    "نوَي": 90,
    "سَو": 100,
    "ھزار": 1_000,
}


class SindhiDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell sourced Sindhi cardinals, decimals, and numeric percentages.

    Attributes:
        max_value: Largest supported cardinal value; selected higher-scale
            forms are composed from sourced Sindhi numerals and scale words.
    """

    max_value = 999_999_999_999
    _forms = _SINDHI_FORMS
    # Explicit codes disambiguate the Pakistani and Indian rupees. ``₹`` is
    # specific to INR; the shared ``Rs`` abbreviation remains ambiguous.
    # Major and paisa counts are limited to sourced Sindhi cardinal forms.
    _CODED_RUPEE_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix_currency>PKR|INR|₹)\s*"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>\p{Nd}+(?:\.\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>\p{Nd}+(?:\.\p{Nd}{1,2})?)\s*"
        r"(?P<suffix_currency>PKR|INR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _DECIMAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<integer>\p{Nd}+)(?P<separator>[.٫])"
        r"(?P<fraction>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    )
    _AMBIGUOUS_RUPEE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:Rs\.?\s*[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?|"
        r"[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?\s*Rs\.?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _RUPEE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:(?:(?:PKR|INR|₹)\s*[+\-−]?\s*\p{Nd}+(?:[.,:/]\p{Nd}+)*)|"
        r"(?:\p{Nd}+(?:[.,:/]\p{Nd}+)*\s*(?:PKR|INR)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _PERCENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)(?P<amount>\p{Nd}+(?:[.٫]\p{Nd}+)?)(?P<percent>[%٪％])"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%٪％])"
    )
    _PERCENT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])" r"[+\-−]?\s*\p{Nd}+\s*[%٪％]+"
    )
    _NEGATIVE_INTEGER_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[\-−])(?P<amount>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%٪％]|[.,:/+\-−]\p{Nd})"
    )
    _NEGATIVE_INTEGER_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[-−]\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _POSITIVE_INTEGER_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>\+)\s*(?P<amount>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%٪％]|[.,:/+\-−]\p{Nd})"
    )
    _POSITIVE_INTEGER_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\+\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}])"
        r"[+\-−]?\p{Nd}+(?:[.٫]\p{Nd}+)?"
        r"(?:\s*[+\-−*/×÷]\s*[+\-−]?\p{Nd}+(?:[.٫]\p{Nd}+)?)+"
        r"(?![\p{L}\p{M}\p{N}])"
    )
    _SCIENTIFIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}*)?|\.\p{Nd}*)"
        r"(?:[eE][+\-−]?\p{Nd}*|\s*[×xX*]\s*10(?:\^\s*[+\-−]?\p{Nd}*)?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )

    @classmethod
    def _is_supported_rupee_amount(cls, token: str) -> bool:
        match = cls._CODED_RUPEE_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        signs = (match.group("sign_before") or "", match.group("sign_after") or "")
        if signs[0] and signs[1]:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        whole, decimal_mark, fraction = amount.partition(".")
        try:
            if len(whole) > 1 and unicodedata.decimal(whole[0]) == 0:
                return False
            value = int("".join(str(unicodedata.decimal(char)) for char in whole))
            paisa = (
                int(
                    "".join(str(unicodedata.decimal(char)) for char in fraction).ljust(
                        2, "0"
                    )
                )
                if decimal_mark
                else 0
            )
        except (TypeError, ValueError):
            return False
        return value in cls._forms and paisa in cls._forms

    @classmethod
    def _is_supported_percent(cls, token: str) -> bool:
        match = cls._PERCENT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("amount")
        decimal = cls._DECIMAL_PATTERN.fullmatch(amount)
        if decimal is not None:
            return cls._is_supported_decimal(decimal)
        digits = amount
        try:
            if len(digits) > 1 and unicodedata.decimal(digits[0]) == 0:
                return False
            value = int("".join(str(unicodedata.decimal(char)) for char in digits))
        except (TypeError, ValueError):
            return False
        return cls._supports_cardinal_value(value)

    @classmethod
    def _is_supported_decimal(cls, match: regex.Match[str]) -> bool:
        """Validate a decimal whose integer part has a sourced Sindhi form."""
        integer = match.group("integer")
        try:
            if len(integer) > 1 and unicodedata.decimal(integer[0]) == 0:
                return False
            value = int("".join(str(unicodedata.decimal(char)) for char in integer))
            fraction = [unicodedata.decimal(char) for char in match.group("fraction")]
        except (TypeError, ValueError):
            return False
        return value in cls._forms and all(digit in cls._forms for digit in fraction)

    @classmethod
    def _is_supported_negative_integer(cls, token: str) -> bool:
        match = cls._NEGATIVE_INTEGER_PATTERN.fullmatch(token)
        if match is None:
            return False
        digits = match.group("amount")
        try:
            if len(digits) > 1 and unicodedata.decimal(digits[0]) == 0:
                return False
            value = int("".join(str(unicodedata.decimal(char)) for char in digits))
        except (TypeError, ValueError):
            return False
        return cls._supports_cardinal_value(value)

    @classmethod
    def _large_cardinal_words(cls, value: int) -> str | None:
        """Compose kharab/arab groups when the residual cardinal is listed."""
        if not 100_000_000_000 < value <= cls.max_value:
            return None
        kharab, remainder = divmod(value, 100_000_000_000)
        arab, lower = divmod(remainder, 1_000_000_000)
        if (
            kharab not in cls._forms
            or arab not in cls._forms
            or lower not in cls._forms
        ):
            return None

        parts = []
        if kharab == 1:
            parts.append("هِڪُ کرب")
        else:
            parts.append(f"{cls._forms[kharab]} کرب")
        if arab:
            parts.append(f"{cls._forms[arab]} ارب")
        if lower:
            parts.append(cls._forms[lower])
        return " ".join(parts)

    @classmethod
    def _supports_cardinal_value(cls, value: int) -> bool:
        return value in cls._forms or cls._large_cardinal_words(value) is not None

    @classmethod
    def _render_cardinal(cls, value: int) -> str:
        """Render a supported Sindhi cardinal, including validated high groups."""
        return cls._forms.get(value) or cls._large_cardinal_words(value) or str(value)

    @classmethod
    def _is_supported_positive_integer(cls, token: str) -> bool:
        match = cls._POSITIVE_INTEGER_PATTERN.fullmatch(token)
        if match is None:
            return False
        digits = match.group("amount")
        try:
            if len(digits) > 1 and unicodedata.decimal(digits[0]) == 0:
                return False
            value = int("".join(str(unicodedata.decimal(char)) for char in digits))
        except (TypeError, ValueError):
            return False
        return cls._supports_cardinal_value(value)

    @classmethod
    def _is_supported_numeric_suffix(cls, token: str) -> bool:
        return (
            cls._is_supported_standalone_cardinal(token)
            or cls._is_supported_rupee_amount(token)
            or cls._is_supported_percent(token)
            or cls._is_supported_negative_integer(token)
            or cls._is_supported_positive_integer(token)
            or cls._is_supported_scientific(token)
            or (
                (decimal := cls._DECIMAL_PATTERN.fullmatch(token)) is not None
                and cls._is_supported_decimal(decimal)
            )
        )

    @classmethod
    def _is_supported_standalone_cardinal(cls, token: str) -> bool:
        try:
            digits = "".join(str(unicodedata.decimal(char)) for char in token)
            value = int(digits)
        except (TypeError, ValueError):
            return False
        return (
            bool(digits)
            and (len(digits) == 1 or not digits.startswith("0"))
            and cls._supports_cardinal_value(value)
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Sindhi scientific notation without evaluating its exponent."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_scientific(cls, token: str) -> bool:
        parts = cls._scientific_components(token)
        if parts is None:
            return False
        _, integer, _, _, exponent = parts
        try:
            return (
                len(integer) == 1
                and 1 <= int(integer) <= 9
                and int(exponent) in cls._forms
            )
        except ValueError:
            return False

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Read a scientific literal with sourced Sindhi math vocabulary."""
        token = match.group()
        if not self._is_supported_scientific(token):
            return token
        sign, integer, fraction, exponent_sign, exponent = self._scientific_components(
            token
        )
        mantissa = self._forms[int(integer)]
        if fraction:
            mantissa += " ڏهائيءَ جي نشاني " + " ".join(
                self._forms[int(digit)] for digit in fraction
            )
        if sign in {"-", "−"}:
            mantissa = "منفي " + mantissa
        elif sign == "+":
            mantissa = "مثبت " + mantissa
        exponent_words = self._forms[int(exponent)]
        if exponent_sign in {"-", "−"}:
            exponent_words = "منفي " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "مثبت " + exponent_words
        return f"{mantissa} ضرب ڏهه جي قوت {exponent_words}"

    @classmethod
    def protect_unsupported_numbers(
        cls,
        text: str,
        supported_pattern=None,
        currency_markers=None,
        additional_pattern=None,
    ):
        """Preserve unsupported forms and leave sourced rupee amounts."""
        patterns = [
            cls._AMBIGUOUS_RUPEE_PATTERN,
            cls._RUPEE_CANDIDATE_PATTERN,
            cls._PERCENT_CANDIDATE_PATTERN,
            cls._NEGATIVE_INTEGER_CANDIDATE_PATTERN,
            cls._POSITIVE_INTEGER_CANDIDATE_PATTERN,
            cls._ARITHMETIC_CANDIDATE_PATTERN,
            cls._SCIENTIFIC_CANDIDATE_PATTERN,
        ]
        if additional_pattern is not None:
            patterns.append(additional_pattern)
        combined_pattern = regex.compile(
            "(?:" + "|".join(pattern.pattern for pattern in patterns) + ")",
            flags=regex.IGNORECASE,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_suffix,
            currency_markers=currency_markers,
            additional_pattern=combined_pattern,
        )

    def __call__(self, text: str) -> str:
        """Expand sourced cardinal integer tokens.

        Args:
            text: Sindhi text containing integer tokens.

        Returns:
            Text with sourced values spelled in Sindhi.
        """
        protected, originals = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer._replace_scientific_expressions(
            protected, self._replace_scientific
        )

        def replace_percent(match: regex.Match[str]) -> str:
            amount = match.group("amount")
            decimal = self._DECIMAL_PATTERN.fullmatch(amount)
            if decimal is not None:
                words = replace_decimal(decimal)
                if words.startswith("منفي "):
                    words = words[len("منفي ") :]
            else:
                digits = amount
                value = int("".join(str(unicodedata.decimal(char)) for char in digits))
                words = self._render_cardinal(value)
            words += " في سيڪڙو"
            sign = match.group("sign")
            if sign in {"-", "−"}:
                return f"منفي {words}"
            return f"مثبت {words}" if sign == "+" else words

        def replace_decimal(match: regex.Match[str]) -> str:
            integer = int(
                "".join(
                    str(unicodedata.decimal(char)) for char in match.group("integer")
                )
            )
            fraction = " ".join(
                self._forms[unicodedata.decimal(char)]
                for char in match.group("fraction")
            )
            words = f"{self._forms[integer]} ڏهائيءَ جي نشاني {fraction}"
            if match.group("sign") in {"-", "−"}:
                words = "منفي " + words
            elif match.group("sign") == "+":
                words = "مثبت " + words
            return words

        def replace_rupee(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            whole, decimal_mark, fraction = amount.partition(".")
            value = int("".join(str(unicodedata.decimal(char)) for char in whole))
            paisa = (
                int(
                    "".join(str(unicodedata.decimal(char)) for char in fraction).ljust(
                        2, "0"
                    )
                )
                if decimal_mark
                else 0
            )
            number = self._forms[value]
            currency = match.group("prefix_currency") or match.group("suffix_currency")
            region = "پاڪستاني" if currency.upper() == "PKR" else "هندستاني"
            unit = "روپيو" if value == 1 else "روپيا"
            words = f"{number} {region} {unit}"
            if paisa:
                paisa_unit = "پيسو" if paisa == 1 else "پئسا"
                words += f" {self._forms[paisa]} {paisa_unit}"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                return f"منفي {words}"
            return f"مثبت {words}" if sign == "+" else words

        protected = self._CODED_RUPEE_AMOUNT_PATTERN.sub(replace_rupee, protected)
        # Consume explicitly marked currency amounts before the general
        # decimal pass. Otherwise that pass would rewrite the numeric portion
        # and prevent the currency pattern from recognizing the full amount.
        protected = self._PERCENT_PATTERN.sub(replace_percent, protected)
        protected = self._DECIMAL_PATTERN.sub(replace_decimal, protected)
        protected = self._NEGATIVE_INTEGER_PATTERN.sub(
            lambda match: "منفي "
            + self._render_cardinal(
                int(
                    "".join(
                        str(unicodedata.decimal(char)) for char in match.group("amount")
                    )
                )
            ),
            protected,
        )
        protected = self._POSITIVE_INTEGER_PATTERN.sub(
            lambda match: "مثبت "
            + self._render_cardinal(
                int(
                    "".join(
                        str(unicodedata.decimal(char)) for char in match.group("amount")
                    )
                )
            ),
            protected,
        )
        protected = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace,
            protected,
        )
        return self.restore_protected_numbers(protected, originals)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return (
            self._render_cardinal(value)
            if self._supports_cardinal_value(value)
            else match.group()
        )


class SindhiWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert canonical Sindhi cardinal words to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
    """

    digits_to_words_normalizer_class = SindhiDigitsToWordsNumberNormalizer
    max_value = SindhiDigitsToWordsNumberNormalizer.max_value
    # The Sindhi Language Authority writes 8 with a zero-width non-joiner.
    # Keep it inside the token so the sourced orthographic form is matched as
    # one lexical item rather than split into unrelated fragments.
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:\u200c[\p{L}\p{M}]+)*")
    _one_forms = frozenset({"هِڪُ", "هِڪِڙو", "ھڪ"})
    # Stack §§71 and 74–75 list these ordinal and fractional forms. They are
    # outside the cardinal parser's scope, so guard both sides of a recognized
    # number span to avoid rewriting only part of such an expression.
    _unsupported_number_context_words = frozenset(
        {
            # A Grammar of the Sindhi Language §67 classifies ``سوَ`` as the
            # collective “hundreds”; do not partially convert its coefficient.
            "سوَ",
            "پيهريون",
            "پيهرِين",
            "پهريون",
            "پهرِين",
            "ٻِئو",
            "ٻِي",
            "ٽِئو",
            "چوٿون",
            "چوٿِين",
            "پنجون",
            "پنجِين",
            "ڇهون",
            "ڇهِين",
            "ستون",
            "ستِين",
            "اٺون",
            "اٺين",
            "نائون",
            "نائين",
            "ڏهون",
            "ڏهين",
            "چوٿائي",
            "چوٿو",
            "پاءُ",
            "ٽِهائِي",
            "اڌُ",
            "سوائِي",
            "ڏيڍِ",
            "ڏيڍُ",
            "اڍائِي",
            "ساڍُ",
            "ساڍا",
            # The grammar's numeral examples show these currency forms.
            "روپيا",
            "رُپين",
            # Gregorian month names follow the CLDR Sindhi date chart. The
            # manual's time/calendar lesson supplies these date/time markers.
            "جنوري",
            "فيبروري",
            "مارچ",
            "اپريل",
            "مئي",
            "جون",
            "جولاءِ",
            "آگسٽ",
            "سيپٽمبر",
            "آڪٽوبر",
            "نومبر",
            "ڊسمبر",
            "تاريخ",
            "وقت",
            "ڪلاڪ",
            "وڳي",
        }
    )
    _phrase_values = {
        ("هِڪُ", "سؤ", "هِڪُ"): 101,
        ("سؤ", "ڏهه"): 110,
        ("ايڪو", "سؤ"): 101,
        ("ايڪوتر", "سؤ"): 101,
        ("ٻِڙو", "سؤ"): 102,
        ("ٻِروتر", "سؤ"): 102,
        ("ٽِڙو", "سؤ"): 103,
        ("ٽِروتر", "سؤ"): 103,
        ("چوڙو", "سؤ"): 104,
        ("چوروتر", "سؤ"): 104,
        ("پنجو", "سؤ"): 105,
        ("پنجوتر", "سؤ"): 105,
        ("ڇهو", "سؤ"): 106,
        ("ڇهوتر", "سؤ"): 106,
        ("ستيو", "سؤ"): 107,
        ("ستوتر", "سؤ"): 107,
        ("اٺيو", "سؤ"): 108,
        ("اٺوتر", "سؤ"): 108,
        ("نڙو", "سؤ"): 109,
        ("نڙوتر", "سؤ"): 109,
        ("ڏهو", "سؤ"): 110,
        ("ڏهوتر", "سؤ"): 110,
        ("ويهو", "سؤ"): 120,
        ("ويهوتر", "سؤ"): 120,
        ("ٽيهو", "سؤ"): 130,
        ("ٽيهوتر", "سؤ"): 130,
        ("چاليهو", "سؤ"): 140,
        ("چاليهوتر", "سؤ"): 140,
        ("پنجيتاليهو", "سؤ"): 150,
        ("پنجاهوتر", "سؤ"): 150,
        ("سٺيو", "سؤ"): 160,
        ("سٺيوتر", "سؤ"): 160,
        ("اسِيئو", "سؤ"): 170,
        ("اسيوتر", "سؤ"): 170,
        ("نويو", "سؤ"): 180,
        ("نويوتر", "سؤ"): 180,
        ("ڏهه", "لک"): 1_000_000,
        ("ڏھه", "لک"): 1_000_000,
        ("ڏهه", "ڪروڙ"): 100_000_000,
        ("ڏھه", "ڪروڙ"): 100_000_000,
        ("ڏھه", "ھزار"): 10_000,
        ("کرب",): 100_000_000_000,
    }
    _word_values = {
        word: value for value, word in _SINDHI_FORMS.items() if " " not in word
    }
    _word_values.update(_SINDHI_ALIASES)
    _number_words = set(_word_values) | {
        word for phrase in _phrase_values for word in phrase
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        # The standalone one form also serves as a determiner. The 101 phrase
        # is handled separately by _accept_number_span_in_text.
        return words[start] not in cls._one_forms

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Permit the ambiguous one only inside its sourced 101 phrase."""
        if words[start] in cls._one_forms:
            if (
                end == start + 3
                and words[start + 1] == "سؤ"
                and words[start + 2] in cls._one_forms
            ):
                return True
            if end != start + 1:
                return False

            comma_marks = {",", "،"}
            next_is_number = False
            if start + 1 < len(matches):
                gap = text[matches[start].end() : matches[start + 1].start()]
                next_is_number = (
                    not cls._contains_sentence_boundary(gap)
                    and any(mark in gap for mark in comma_marks)
                    and re.fullmatch(r"[\s,،]*", gap) is not None
                    and cls._is_number_word(
                        cls._normalize_word(matches[start + 1].group())
                    )
                )
            previous_is_number = False
            if start > 0:
                gap = text[matches[start - 1].end() : matches[start].start()]
                trailing_text = text[matches[start].end() :]
                ends_list = (
                    start + 1 == len(matches)
                    and re.fullmatch(r"[\s.!?؟۔]*", trailing_text) is not None
                )
                previous_is_number = (
                    ends_list
                    and not cls._contains_sentence_boundary(gap)
                    and any(mark in gap for mark in comma_marks)
                    and re.fullmatch(r"[\s,،]*", gap) is not None
                    and cls._is_number_word(
                        cls._normalize_word(matches[start - 1].group())
                    )
                )
            return next_is_number or previous_is_number
        return super()._accept_number_span_in_text(text, matches, words, start, end)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        for phrase, value in sorted(
            cls._phrase_values.items(), key=lambda item: len(item[0]), reverse=True
        ):
            end = start + len(phrase)
            if tuple(words[start:end]) == phrase:
                return value, end
        if (
            start + 3 <= len(words)
            and words[start] in cls._one_forms
            and words[start + 1] == "سؤ"
            and words[start + 2] in cls._one_forms
        ):
            return 101, start + 3
        value = cls._word_values.get(words[start])
        return (value, start + 1) if value is not None else None
