"""Tamil cardinal, decimal, and explicitly marked currency normalization.

References:
https://unicode.org/cldr/charts/49/summary/ta.html
https://www150.statcan.gc.ca/n1/daily-quotidien/221026/dq221026b-eng.htm
https://lois-laws.justice.gc.ca/eng/acts/C-52/section-3.html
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


class TamilDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Canonicalize sourced Tamil cardinals into modern lakh/crore spelling.

    Attributes:
        max_value: Largest supported value (99,999 crore).
        forward_normalizer: Source-backed parser used to canonicalize validated
            traditional and modern written cardinal forms before rendering.
    """

    max_value = 999_999_999_999
    _small = (
        "பூஜ்ஜியம்",
        "ஒன்று",
        "இரண்டு",
        "மூன்று",
        "நான்கு",
        "ஐந்து",
        "ஆறு",
        "ஏழு",
        "எட்டு",
        "ஒன்பது",
        "பத்து",
        "பதினொன்று",
        "பன்னிரண்டு",
        "பதிமூன்று",
        "பதினான்கு",
        "பதினைந்து",
        "பதினாறு",
        "பதினேழு",
        "பதினெட்டு",
        "பத்தொன்பது",
        "இருபது",
        "இருபத்து ஒன்று",
        "இருபத்து இரண்டு",
        "இருபத்து மூன்று",
        "இருபத்து நான்கு",
        "இருபத்து ஐந்து",
        "இருபத்து ஆறு",
        "இருபத்து ஏழு",
        "இருபத்து எட்டு",
        "இருபத்து ஒன்பது",
        "முப்பது",
        "முப்பத்து ஒன்று",
        "முப்பத்து இரண்டு",
        "முப்பத்து மூன்று",
        "முப்பத்து நான்கு",
        "முப்பத்து ஐந்து",
        "முப்பத்து ஆறு",
        "முப்பத்து ஏழு",
        "முப்பத்து எட்டு",
        "முப்பத்து ஒன்பது",
        "நாற்பது",
        "நாற்பத்து ஒன்று",
        "நாற்பத்து இரண்டு",
        "நாற்பத்து மூன்று",
        "நாற்பத்து நான்கு",
        "நாற்பத்து ஐந்து",
        "நாற்பத்து ஆறு",
        "நாற்பத்து ஏழு",
        "நாற்பத்து எட்டு",
        "நாற்பத்து ஒன்பது",
        "ஐம்பது",
        "ஐம்பத்து ஒன்று",
        "ஐம்பத்து இரண்டு",
        "ஐம்பத்து மூன்று",
        "ஐம்பத்து நான்கு",
        "ஐம்பத்து ஐந்து",
        "ஐம்பத்து ஆறு",
        "ஐம்பத்து ஏழு",
        "ஐம்பத்து எட்டு",
        "ஐம்பத்து ஒன்பது",
        "அறுபது",
        "அறுபத்து ஒன்று",
        "அறுபத்து இரண்டு",
        "அறுபத்து மூன்று",
        "அறுபத்து நான்கு",
        "அறுபத்து ஐந்து",
        "அறுபத்து ஆறு",
        "அறுபத்து ஏழு",
        "அறுபத்து எட்டு",
        "அறுபத்து ஒன்பது",
        "எழுபது",
        "எழுபத்து ஒன்று",
        "எழுபத்து இரண்டு",
        "எழுபத்து மூன்று",
        "எழுபத்து நான்கு",
        "எழுபத்து ஐந்து",
        "எழுபத்து ஆறு",
        "எழுபத்து ஏழு",
        "எழுபத்து எட்டு",
        "எழுபத்து ஒன்பது",
        "எண்பது",
        "எண்பத்து ஒன்று",
        "எண்பத்து இரண்டு",
        "எண்பத்து மூன்று",
        "எண்பத்து நான்கு",
        "எண்பத்து ஐந்து",
        "எண்பத்து ஆறு",
        "எண்பத்து ஏழு",
        "எண்பத்து எட்டு",
        "எண்பத்து ஒன்பது",
        "தொண்ணூறு",
        "தொண்ணூற்று ஒன்று",
        "தொண்ணூற்று இரண்டு",
        "தொண்ணூற்று மூன்று",
        "தொண்ணூற்று நான்கு",
        "தொண்ணூற்று ஐந்து",
        "தொண்ணூற்று ஆறு",
        "தொண்ணூற்று ஏழு",
        "தொண்ணூற்று எட்டு",
        "தொண்ணூற்று ஒன்பது",
    )
    _hundreds = (
        "",
        "நூற்று",
        "இருநூற்று",
        "முந்நூற்று",
        "நானூற்று",
        "ஐநூற்று",
        "அறுநூற்று",
        "எழுநூற்று",
        "எண்ணூற்று",
        "தொள்ளாயிரத்து",
    )
    _hundred_exact = (
        "",
        "நூறு",
        "இருநூறு",
        "முந்நூறு",
        "நானூறு",
        "ஐநூறு",
        "அறுநூறு",
        "எழுநூறு",
        "எண்ணூறு",
        "தொள்ளாயிரம்",
    )
    _digits = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")
    _number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d))"
    )
    _GULF_CURRENCIES = {
        "AED": (
            2,
            "ஐக்கிய அரபு எமிரேட்ஸ் திர்ஹாம்",
            "ஐக்கிய அரபு எமிரேட்ஸ் திர்ஹாம்கள்",
            "ஃபில்ஸ்",
        ),
        "SAR": (2, "சவுதி ரியால்", "சவுதி ரியால்கள்", "ஹலாலா"),
        "QAR": (2, "கத்தாரி ரியால்", "கத்தாரி ரியால்கள்", "திர்ஹம்"),
        "OMR": (3, "ஓமானி ரியால்", "ஓமானி ரியால்கள்", "பைசா"),
        "KWD": (3, "குவைத்தி தினார்", "குவைத்தி தினார்கள்", "ஃபில்ஸ்"),
        "BHD": (3, "பஹ்ரைனி தினார்", "பஹ்ரைனி தினார்கள்", "ஃபில்ஸ்"),
    }
    _GULF_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix>AED|SAR|QAR|OMR|KWD|BHD)\s*"
        r"(?P<prefix_amount>\p{Nd}+(?:,\p{Nd}{2,3})*(?:\.\p{Nd}+)?)|"
        r"(?P<suffix_amount>\p{Nd}+(?:,\p{Nd}{2,3})*(?:\.\p{Nd}+)?)\s*"
        r"(?P<suffix>AED|SAR|QAR|OMR|KWD|BHD))(?P<percent>[%％]?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        regex.IGNORECASE,
    )
    _GULF_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[+\-−]?"
        r"(?:(?:AED|SAR|QAR|OMR|KWD|BHD)\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+|,\p{Nd}{3})*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+|,\p{Nd}{3})*\s*"
        r"(?:AED|SAR|QAR|OMR|KWD|BHD))[%％]?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        regex.IGNORECASE,
    )
    _inr_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)\s*(?P<prefix>₹|INR|LKR|SGD|S\$|MYR|RM|MUR|ZAR|CAD|CA\$)\s*"
        r"(?P<prefix_amount>\p{Nd}+(?:,\p{Nd}{2,3})*(?:\.\p{Nd}+)?)"
        r"|(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<suffix_amount>\p{Nd}+(?:,\p{Nd}{2,3})*(?:\.\p{Nd}+)?)\s*"
        r"(?P<suffix>INR|LKR|SGD|S\$|MYR|RM|MUR|ZAR|CAD|CA\$|₹)(?![\p{L}\p{M}\p{N}\p{Pc}])",
        regex.IGNORECASE,
    )
    _inr_candidate_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:[+\-−]?\s*(?:₹|INR|LKR|SGD|S\$|MYR|RM|MUR|ZAR|CAD|CA\$|R|Rs\.?)\s*)?"
        r"\p{Nd}+(?:[.,:/\-−]\p{Nd}+|,\p{Nd}{3})*\s*(?:₹|INR|LKR|SGD|S\$|MYR|RM|MUR|ZAR|CAD|CA\$|R|Rs\.?)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        regex.IGNORECASE,
    )
    _arithmetic_candidate_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"\p{Nd}+(?:[.,]\p{Nd}+)?\s+[+\-−]\s*\p{Nd}+"
        r"(?:[.,]\p{Nd}+)?(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _positive_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"\+(?P<value>\p{Nd}+(?:,\p{Nd}{3})*(?:\.\p{Nd}+)?%?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )

    def __init__(self) -> None:
        """Initialize the matching source-backed word parser."""
        super().__init__()
        self.forward_normalizer = TamilWordToDigitsNumberNormalizer()

    def __call__(self, text: str) -> str:
        """Canonicalize validated word forms and expand supported integer tokens.

        Args:
            text: Text containing ASCII/Tamil digits or supported Tamil cardinals.

        Returns:
            Text with supported cardinals written in modern Tamil notation.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{BaseNumberNormalizer._SCIENTIFIC_LITERAL_PATTERN.pattern}|"
                rf"{self._arithmetic_candidate_pattern.pattern}|"
                rf"{self._inr_candidate_pattern.pattern}|"
                rf"{self._GULF_CANDIDATE_PATTERN.pattern})",
                BaseNumberNormalizer._SCIENTIFIC_LITERAL_PATTERN.flags
                | self._inr_candidate_pattern.flags
                | self._arithmetic_candidate_pattern.flags,
            ),
        )
        text = self._replace_gulf_amounts(text)
        text = self._replace_inr_amounts(text)
        text = self._replace_positive_expressions(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="புள்ளி",
            negative_word="எதிர்ம",
            percent_words=" விழுக்காடு",
            grouping_separators=(",",),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        # Canonicalize only complete, validated Tamil number phrases. A simple
        # lexical replacement of a traditional scale word can corrupt a
        # coefficient phrase or an unsupported construction around it.
        text = self.forward_normalizer(text)
        text = self._number_pattern.sub(self._replace, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        gulf_match = cls._GULF_AMOUNT_PATTERN.fullmatch(token)
        if gulf_match is not None:
            if gulf_match.group("percent"):
                return False
            amount = gulf_match.group("prefix_amount") or gulf_match.group(
                "suffix_amount"
            )
            code = (gulf_match.group("prefix") or gulf_match.group("suffix")).upper()
            return (
                cls._parse_gulf_amount(amount, cls._GULF_CURRENCIES[code][0])
                is not None
            )
        match = cls._inr_pattern.fullmatch(token)
        if match is not None:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            return cls._parse_inr_amount(amount) is not None
        if (
            BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=".", max_value=cls.max_value
            )
            is not None
        ):
            return True
        if token.startswith("+"):
            token = token[1:]
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _parse_gulf_amount(cls, amount: str, precision: int) -> tuple[int, int] | None:
        """Parse an explicitly coded Gulf currency amount without rounding."""
        integer, decimal, fraction = amount.partition(".")
        if decimal and (not fraction or len(fraction) > precision):
            return None
        groups = integer.split(",")
        if (
            len(groups) > 1
            and not (
                1 <= len(groups[0]) <= 2
                and all(len(group) == 2 for group in groups[1:-1])
                and len(groups[-1]) == 3
            )
            and not (
                1 <= len(groups[0]) <= 3
                and all(len(group) == 3 for group in groups[1:])
            )
        ):
            return None
        try:
            whole = "".join(
                str(unicodedata.decimal(char)) for char in integer if char != ","
            )
            fractional = "".join(str(unicodedata.decimal(char)) for char in fraction)
        except (ValueError, TypeError):
            return None
        if not whole or (len(whole) > 1 and whole.startswith("0")):
            return None
        value = int(whole)
        if value > cls.max_value:
            return None
        minor = int(fractional.ljust(precision, "0")) if fractional else 0
        return value, minor

    def _replace_gulf_amounts(self, text: str) -> str:
        """Render explicit Gulf currency codes using sourced Tamil unit names."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            code = (match.group("prefix") or match.group("suffix")).upper()
            precision, major_singular, major_plural, minor_unit = self._GULF_CURRENCIES[
                code
            ]
            parsed = self._parse_gulf_amount(amount, precision)
            if parsed is None:
                return match.group()
            major, minor = parsed
            major_unit = major_singular if major == 1 else major_plural
            pieces = [f"{self._spell(major)} {major_unit}"]
            if minor:
                pieces.append(f"{self._spell(minor)} {minor_unit}")
            result = " மற்றும் ".join(pieces)
            if match.group("sign") in {"-", "−"}:
                result = "எதிர்ம " + result
            elif match.group("sign") == "+":
                result = "நேர்ம " + result
            return result

        return self._GULF_AMOUNT_PATTERN.sub(replace, text)

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Read scientific notation as a coefficient and a power of ten."""
        parts = BaseNumberNormalizer._parse_scientific_components(
            match.group(), decimal_separator=".", max_value=self.max_value
        )
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent_digits = parts
        coefficient = self._spell(int(integer))
        if fraction:
            coefficient += " புள்ளி " + " ".join(
                self._small[int(digit)] for digit in fraction
            )
        if sign in {"-", "−"}:
            coefficient = "எதிர்ம " + coefficient
        elif sign == "+":
            coefficient = "நேர்ம " + coefficient

        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "எதிர்ம " + exponent
        elif exponent_sign == "+":
            exponent = "நேர்ம " + exponent
        return f"{coefficient} பெருக்கல் பத்தின் அடுக்கு {exponent}"

    def _replace_positive_expressions(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            value = BaseNumberNormalizer._replace_decimal_percent_expressions(
                match.group("value"),
                self._spell,
                max_value=self.max_value,
                decimal_separator=".",
                decimal_word="புள்ளி",
                negative_word="எதிர்ம",
                percent_words=" விழுக்காடு",
                grouping_separators=(",",),
                fractional_reading="digits",
                ambiguous_three_digit_fraction=False,
            )
            if value == match.group("value"):
                return match.group(0)
            return "நேர்ம " + value

        return self._positive_pattern.sub(replace, text)

    @classmethod
    def _parse_inr_amount(cls, amount: str) -> tuple[int, int] | None:
        integer, decimal, fraction = amount.partition(".")
        if decimal and (not fraction or len(fraction) > 2):
            return None
        groups = integer.split(",")
        if (
            len(groups) > 1
            and not (
                1 <= len(groups[0]) <= 2
                and all(len(group) == 2 for group in groups[1:-1])
                and len(groups[-1]) == 3
            )
            and not (
                1 <= len(groups[0]) <= 3
                and all(len(group) == 3 for group in groups[1:])
            )
        ):
            return None
        try:
            whole = "".join(
                str(unicodedata.decimal(char)) for char in integer if char != ","
            )
            minor = "".join(str(unicodedata.decimal(char)) for char in fraction)
            value = int(whole)
        except (ValueError, TypeError):
            return None
        if len(whole) > 1 and whole.startswith("0") or value > cls.max_value:
            return None
        return value, int(minor.ljust(2, "0")) if minor else 0

    def _replace_inr_amounts(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = self._parse_inr_amount(amount)
            if parsed is None:
                return match.group(0)
            currency = match.group("prefix") or match.group("suffix")
            if currency is None:
                return match.group(0)
            currency = currency.upper()
            currency = {"S$": "SGD", "RM": "MYR", "CA$": "CAD"}.get(currency, currency)
            if currency == "LKR":
                major_unit, minor_unit = "ரூபா", "சதம்"
            elif currency == "SGD":
                major_unit = (
                    "சிங்கப்பூர் டாலர்" if parsed[0] == 1 else "சிங்கப்பூர் டாலர்கள்"
                )
                minor_unit = "காசு"
            elif currency == "MYR":
                major_unit, minor_unit = "மலேசிய ரிங்கிட்", "சென்"
            elif currency == "MUR":
                major_unit = (
                    "மொரீஷியன் ருபீக்கள்" if parsed[0] != 1 else "மொரீஷியன் ருபீ"
                )
                minor_unit = "சென்ட்"
            elif currency == "ZAR":
                # CLDR supplies one invariant Tamil display name for the rand.
                major_unit, minor_unit = "தென் ஆப்ரிக்க ராண்ட்", "சென்ட்"
            elif currency == "CAD":
                major_unit = "கனடியன் டாலர்" if parsed[0] == 1 else "கனடியன் டாலர்கள்"
                minor_unit = "சென்ட்"
            else:
                major_unit, minor_unit = "ரூபாய்", "பைசா"
            rupees, paise = parsed
            pieces = []
            if rupees:
                pieces.append(f"{self._spell(rupees)} {major_unit}")
            if paise:
                pieces.append(f"{self._spell(paise)} {minor_unit}")
            if (
                not rupees
                and paise
                and currency
                in {
                    "SGD",
                    "MYR",
                    "MUR",
                    "ZAR",
                    "CAD",
                }
            ):
                pieces.insert(0, f"{self._spell(0)} {major_unit}")
            if not pieces:
                pieces.append(f"பூஜ்ஜியம் {major_unit}")
            result = " மற்றும் ".join(pieces)
            sign = match.group("sign") or ""
            if sign in {"-", "−"}:
                result = "எதிர்ம " + result
            elif sign == "+":
                result = "நேர்ம " + result
            return result

        return self._inr_pattern.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group().translate(self._digits))
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        return self._small[value]

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not remainder:
            return self._hundred_exact[hundreds] if hundreds else self._small[0]
        parts = []
        if hundreds:
            parts.append(self._hundreds[hundreds])
        parts.append(self._under_hundred(remainder))
        return " ".join(parts)

    def _spell(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        if value < 1_000:
            return self._under_thousand(value)
        parts = []
        for scale, word, joined in (
            (10_000_000, "கோடி", "கோடியே"),
            (100_000, "இலட்சம்", "லட்சத்து"),
            (1_000, "ஆயிரம்", "ஆயிரத்து"),
        ):
            count, value = divmod(value, scale)
            if count:
                if scale == 1_000 and count == 1:
                    parts.append("ஆயிரம்" if not value else "ஆயிரத்து")
                else:
                    parts.append("ஒரு" if count == 1 else self._spell(count))
                    parts.append(word if not value else joined)
        if value:
            parts.append(self._under_thousand(value))
        return " ".join(parts)


_TAMIL_ONES = {
    "பூஜ்ஜியம்": 0,
    "சுழியம்": 0,
    "ஒன்று": 1,
    "ஒண்ணு": 1,
    "இரண்டு": 2,
    "ரெண்டு": 2,
    "மூன்று": 3,
    "மூணு": 3,
    "நான்கு": 4,
    "நாலு": 4,
    "ஐந்து": 5,
    "அஞ்சு": 5,
    "ஆறு": 6,
    "ஏழு": 7,
    "எட்டு": 8,
    "ஒன்பது": 9,
    "ஒம்போது": 9,
}
_TAMIL_TEENS = {
    "பத்து": 10,
    "பதினொன்று": 11,
    "பதினொண்ணு": 11,
    "பன்னிரண்டு": 12,
    "பதின்மூன்று": 13,
    "பதிமூன்று": 13,
    "பதிமூணு": 13,
    "பதினான்கு": 14,
    "பதினாலு": 14,
    "பதினைந்து": 15,
    "பதினஞ்சு": 15,
    "பதினாறு": 16,
    "பதினேழு": 17,
    "பதினெட்டு": 18,
    "பத்தொன்பது": 19,
    "பத்தொன்பது": 19,
    "பத்தொம்போது": 19,
}
_TAMIL_TENS = {
    "இருபது": 20,
    "இருவது": 20,
    "முப்பது": 30,
    "நாற்பது": 40,
    "ஐம்பது": 50,
    "அம்பது": 50,
    "அறுபது": 60,
    "அறுவது": 60,
    "எழுபது": 70,
    "எழுவது": 70,
    "எண்பது": 80,
    "தொண்ணூறு": 90,
}
_TAMIL_TENS_PREFIXES = {
    "இருபத்து": 20,
    "இருபத்தி": 20,
    "இருவத்தி": 20,
    "முப்பத்து": 30,
    "முப்பத்தி": 30,
    "நாற்பத்து": 40,
    "நாப்பத்தி": 40,
    "ஐம்பத்து": 50,
    "அம்பத்தி": 50,
    "அறுபத்து": 60,
    "அருவத்தி": 60,
    "எழுபத்து": 70,
    "எழுவத்தி": 70,
    "எண்பத்து": 80,
    "எண்பத்தி": 80,
    "தொண்ணூற்று": 90,
    "தொண்ணூத்தி": 90,
}
_TAMIL_HUNDRED_PREFIXES = {
    "நூற்று": 100,
    "நூத்தி": 100,
    "இருநூற்று": 200,
    "இருநூத்தி": 200,
    "எரணூத்தி": 200,
    "முந்நூற்று": 300,
    "முனனூத்தி": 300,
    "நானூற்று": 400,
    "நானூத்தி": 400,
    "ஐநூற்று": 500,
    "ஐநூத்தி": 500,
    "அறுநூற்று": 600,
    "அறணூத்தி": 600,
    "எழுநூற்று": 700,
    "எழுநூத்தி": 700,
    "எண்ணூற்று": 800,
    "எண்ணூத்தி": 800,
    "தொள்ளாயிரத்து": 900,
    "தொள்ளாயிரத்தி": 900,
}
_TAMIL_EXACT_HUNDREDS = {
    "நூறு": 100,
    "இருநூறு": 200,
    "எரணூறு": 200,
    "முந்நூறு": 300,
    "நானூறு": 400,
    "ஐநூறு": 500,
    "அறுநூறு": 600,
    "எழுநூறு": 700,
    "எண்ணூறு": 800,
    "தொள்ளாயிரம்": 900,
    "தொள்ளாயிரம்‌": 900,
}
_TAMIL_COMPACT_VALUES = {
    "இருபத்தொன்று": 21,
    "இருபத்திரெண்டு": 22,
    "இருபத்தொன்பது": 29,
    "முப்பத்தொன்று": 31,
    "முப்பத்திரண்டு": 32,
    "முப்பத்தைந்து": 35,
    "முப்பத்தாறு": 36,
    "முப்பத்தேழு": 37,
    "முப்பத்தெட்டு": 38,
    "முப்பத்தொன்பது": 39,
    "நாற்பத்தொன்று": 41,
    "நாற்பத்திரெண்டு": 42,
    "நாற்பத்தைந்து": 45,
    "ஐம்பத்தொன்று": 51,
    "அறுபத்தொன்று": 61,
    "எழுபத்தொன்று": 71,
    "எண்பத்தொன்று": 81,
    "தொண்ணூற்றொன்று": 91,
}
_TAMIL_SCALE_VALUES = {
    "ஆயிரம்": 1_000,
    "ஆயிரத்து": 1_000,
    "ஆயிரத்துத்": 1_000,
    "இலட்சம்": 100_000,
    "லட்சம்": 100_000,
    "இலட்சத்து": 100_000,
    "லட்சத்து": 100_000,
    "கோடி": 10_000_000,
    "கோடியே": 10_000_000,
}
_TAMIL_SCALE_LINKERS = frozenset(
    {"ஆயிரத்து", "ஆயிரத்துத்", "இலட்சத்து", "லட்சத்து", "கோடியே"}
)
_TAMIL_FUSED_THOUSAND_CARDINALS = {
    # The grammar treats these as noun forms for exact thousand multiples.
    "இரண்டாயிரம்": 2_000,
    "மூன்றாயிரம்": 3_000,
    "மூவாயிரம்": 3_000,
}
_TAMIL_FUSED_THOUSAND_LINKERS = {
    # The grammar gives இரண்டாயிரத்து நான்கு (2004); -த்து requires a group.
    "இரண்டாயிரத்து": 2_000,
}
_TAMIL_TRADITIONAL_SCALE_VALUES = {
    "பத்தாயிரம்": 10_000,
    "நூறாயிரம்": 100_000,
    "மெய்யிரம்": 1_000_000,
}
_TAMIL_TRADITIONAL_COMPOUNDS = {
    ("ஒரு", "நூறாயிரம்"): 100_000,
    ("இரு", "நூறாயிரம்"): 200_000,
    ("இரண்டு", "நூறாயிரம்"): 200_000,
    ("முந்நூறாயிரம்",): 300_000,
    ("மூன்று", "நூறாயிரம்"): 300_000,
    ("நானூறாயிரம்",): 400_000,
    ("நான்கு", "நூறாயிரம்"): 400_000,
    ("ஐந்நூறாயிரம்",): 500_000,
    ("ஐந்து", "நூறாயிரம்"): 500_000,
    ("அறுநூறாயிரம்",): 600_000,
    ("ஆறு", "நூறாயிரம்"): 600_000,
    ("எழுநூறாயிரம்",): 700_000,
    ("எண்ணூறாயிரம்",): 800_000,
    ("எட்டு", "நூறாயிரம்"): 800_000,
    ("ஒன்பது", "நூறாயிரம்"): 900_000,
    ("ஒன்பதினூறாயிரம்",): 900_000,
    ("பத்து", "நூறாயிரம்"): 1_000_000,
}
_TAMIL_CONTEXT_WORDS = {
    # The spaced seven + நூறாயிரம் compounds are not independently attested;
    # keep their following scale from being partially converted. The fused
    # ``எழுநூறாயிரம்`` form is listed in a separate Tolkāppiyam example source.
    "ஏழ்",
    "ஏழு",
    "ரூபாய்",
    "ரூபாய்கள்",
    "பைசா",
    "சதவீதம்",
    "புள்ளி",
    "கழித்தல்",
    "மைனஸ்",
    "ஆம்",
    "வது",
    "ஆவது",
    "அரை",
    "கால்",
    "முக்கால்",
    "மடங்கு",
    "ஜனவரி",
    "பிப்ரவரி",
    "மார்ச்",
    "ஏப்ரல்",
    "மே",
    "ஜூன்",
    "ஜூலை",
    "ஆகஸ்ட்",
    "செப்டம்பர்",
    "அக்டோபர்",
    "நவம்பர்",
    "டிசம்பர்",
    "மணி",
    "நிமிடம்",
}


class TamilWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse source-attested Tamil cardinal phrases into digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = TamilDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["சுழியம்", "பூஜ்ஜியம்"])
    max_value = TamilDigitsToWordsNumberNormalizer.max_value
    _unsupported_number_context_words = frozenset(
        {
            "முதல்",
            "முதலாவது",
            "இரண்டாம்",
            "இரண்டாவது",
            "மூன்றாம்",
            "மூன்றாவது",
            "நான்காம்",
            "நான்காவது",
            "ஐந்தாம்",
            "ஐந்தாவது",
            "ஆறாம்",
            "ஆறாவது",
            "ஏழாம்",
            "ஏழாவது",
            "எட்டாம்",
            "எட்டாவது",
            "ஒன்பதாம்",
            "ஒன்பதாவது",
            "பத்தாம்",
            "பத்தாவது",
        }
    )
    # Tamil text can spell the sourced 900 form with a trailing ZWNJ. Keep
    # that format character in the token so the alias is consumed completely.
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}\u200c]+")
    _number_words = (
        set(_TAMIL_ONES)
        | set(_TAMIL_TEENS)
        | set(_TAMIL_TENS)
        | set(_TAMIL_TENS_PREFIXES)
        | set(_TAMIL_HUNDRED_PREFIXES)
        | set(_TAMIL_EXACT_HUNDREDS)
        | set(_TAMIL_COMPACT_VALUES)
        | set(_TAMIL_SCALE_VALUES)
        | set(_TAMIL_FUSED_THOUSAND_CARDINALS)
        | set(_TAMIL_FUSED_THOUSAND_LINKERS)
        | set(_TAMIL_TRADITIONAL_SCALE_VALUES)
        | {word for phrase in _TAMIL_TRADITIONAL_COMPOUNDS for word in phrase}
        | {"ஒரு"}
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int, end: int, *, allow_one: bool = False
    ) -> int | None:
        if end - start == 1:
            word = words[start]
            if word in _TAMIL_ONES:
                return _TAMIL_ONES[word]
            if word in _TAMIL_TEENS:
                return _TAMIL_TEENS[word]
            if word in _TAMIL_TENS:
                return _TAMIL_TENS[word]
            if allow_one and word == "ஒரு":
                return 1
            return None
        if end - start == 2:
            tens = _TAMIL_TENS_PREFIXES.get(words[start])
            unit = _TAMIL_ONES.get(words[start + 1])
            if tens is not None and unit is not None and unit > 0:
                return tens + unit
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int, *, allow_one: bool = False
    ) -> int | None:
        if end <= start:
            return None
        if end - start == 1:
            word = words[start]
            if word in _TAMIL_COMPACT_VALUES:
                return _TAMIL_COMPACT_VALUES[word]
            if word in _TAMIL_EXACT_HUNDREDS:
                return _TAMIL_EXACT_HUNDREDS[word]
            if word in _TAMIL_HUNDRED_PREFIXES:
                return None
            return cls._parse_under_hundred(words, start, end, allow_one=allow_one)

        hundred = _TAMIL_HUNDRED_PREFIXES.get(words[start])
        if hundred is None:
            return cls._parse_under_hundred(words, start, end, allow_one=allow_one)
        if end - start == 1:
            return hundred
        remainder = cls._parse_under_hundred(words, start + 1, end)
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

        traditional = _TAMIL_TRADITIONAL_COMPOUNDS.get(tuple(words[start:end]))
        if traditional is not None:
            return traditional, end

        if end - start == 1 and words[start] in _TAMIL_TRADITIONAL_SCALE_VALUES:
            return _TAMIL_TRADITIONAL_SCALE_VALUES[words[start]], end
        if end - start == 1 and words[start] in _TAMIL_COMPACT_VALUES:
            return _TAMIL_COMPACT_VALUES[words[start]], end
        if end - start == 1 and words[start] in _TAMIL_FUSED_THOUSAND_CARDINALS:
            return _TAMIL_FUSED_THOUSAND_CARDINALS[words[start]], end
        if words[start] in _TAMIL_FUSED_THOUSAND_LINKERS:
            value = _TAMIL_FUSED_THOUSAND_LINKERS[words[start]]
            if end - start == 1:
                return None
            remainder = cls._parse_under_thousand(words, start + 1, end)
            if remainder is None or remainder == 0:
                return None
            value += remainder
            if value <= cls.max_value:
                return value, end
            return None

        total = 0
        group_start = start
        previous_scale = cls.max_value + 1
        saw_scale = False
        for index in range(start, end):
            scale = _TAMIL_SCALE_VALUES.get(words[index])
            if scale is None:
                continue
            if words[index] in _TAMIL_SCALE_LINKERS and index + 1 >= end:
                return None
            if scale >= previous_scale:
                return None
            if index == group_start:
                coefficient = 1
            else:
                coefficient = cls._parse_under_thousand(
                    words, group_start, index, allow_one=True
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
        if words[start] not in {"ஒன்று", "ஒண்ணு", "ஒரு"}:
            return True
        return start + 1 < len(words) and words[start + 1] in (
            set(_TAMIL_SCALE_VALUES) | set(_TAMIL_TRADITIONAL_SCALE_VALUES)
        )

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        previous = cls._previous_word_in_sentence(text, matches, start) or ""
        following = cls._following_word_in_sentence(text, matches, end) or ""
        if previous in _TAMIL_CONTEXT_WORDS or following in _TAMIL_CONTEXT_WORDS:
            return False
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        return True
