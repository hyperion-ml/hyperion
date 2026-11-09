"""Luxembourgish cardinal number normalization."""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class LuxembourgishDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Luxembourgish cardinals and validated euro amounts.

    Attributes:
        max_value: Largest value handled by the million-scale cardinal path;
            the plain-cardinal renderer separately supports billions.
    """

    max_value = 999_999_999
    _EURO_AMOUNT = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}.,])"
        r"(?P<sign>[+\-−]?)\s*(?:(?P<prefix>EUR)\s*"
        r"(?P<prefix_amount>(?:\p{Nd}{1,3}(?:[.\u00a0\u202f ]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{2})?)|(?P<suffix_amount>"
        r"(?:\p{Nd}{1,3}(?:[.\u00a0\u202f ]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{2})?)\s*(?P<suffix>EUR|€))"
        r"(?![\p{L}\p{M}\p{N}])",
        flags=regex.IGNORECASE,
    )
    _SCALED_EURO_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}.,])(?P<sign>[+\-−]?)\s*"
        r"(?P<amount>\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*)\s+"
        r"(?P<scale>millioun(?:en)?|milliard(?:en)?)\s+"
        r"(?P<currency>euro|eur|€)"
        r"(?![\p{L}\p{M}\p{N}])",
        flags=regex.IGNORECASE,
    )
    _SCALED_EURO_AMOUNT = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}.,])(?P<sign>[+\-−]?)\s*"
        r"(?P<amount>\p{Nd}+(?:,\p{Nd}{1,3})?)\s+"
        r"(?P<scale>millioun(?:en)?|milliard(?:en)?)\s+"
        r"(?P<currency>euro|eur|€)(?![\p{L}\p{M}\p{N}])",
        flags=regex.IGNORECASE,
    )
    _INTEGER_PERCENT = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}.,])"
        r"(?P<value>\p{Nd}+)(?:\s*%|\s+Prozent)"
        r"(?![\p{L}\p{M}\p{N}])",
        flags=regex.IGNORECASE,
    )
    _DECIMAL = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}.,:/+−-])"
        r"(?P<sign>[+\-−]?)"
        r"(?P<integer>(?:\p{Nd}{1,3}(?:[.\u00a0\u202f ]\p{Nd}{3})+|\p{Nd}+))"
        r",(?P<fraction>\p{Nd}{1,18})"
        r"(?![\p{L}\p{M}\p{N}%]|[:/+−-]|[.,]\p{Nd})"
    )
    _DECIMAL_PERCENT = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}.,:/+−-])"
        r"(?P<sign>[+\-−]?)"
        r"(?P<integer>(?:\p{Nd}{1,3}(?:[.\u00a0\u202f ]\p{Nd}{3})+|\p{Nd}+))"
        r",(?P<fraction>\p{Nd}{1,18})"
        r"(?:\s*%|\s+Prozent)"
        r"(?![\p{L}\p{M}\p{N}]|[:/+−-]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _SIGNED_INTEGER = regex.compile(
        r"(?<![\w.,:/+−])(?P<sign>[-−])(?P<value>\p{Nd}+)"
        r"(?![\w:/+-]|[.,](?=\p{Nd}))"
    )
    _units = {
        0: "null",
        1: "eent",
        2: "zwee",
        3: "dräi",
        4: "véier",
        5: "fënnef",
        6: "sechs",
        7: "siwen",
        8: "aacht",
        9: "néng",
    }
    _teens = {
        10: "zéng",
        11: "eelef",
        12: "zwielef",
        13: "dräizéng",
        14: "véierzéng",
        15: "fofzéng",
        16: "siechzéng",
        17: "siwwenzéng",
        18: "uechtzéng",
        19: "nonzéng",
    }
    _tens = {
        20: "zwanzeg",
        30: "drësseg",
        40: "véierzeg",
        50: "fofzeg",
        60: "sechzeg",
        70: "siwwenzeg",
        80: "achtzeg",
        90: "nonzeg",
    }

    def __call__(self, text: str) -> str:
        """Expand supported integer tokens and explicit euro amounts.

        Args:
            text: Luxembourgish text containing integer tokens.

        Returns:
            Text with supported cardinal integers spelled out.
        """
        text, scientific_protected = (
            BaseNumberNormalizer.protect_invalid_scientific_expressions(
                text, max_value=999_999_999_999
            )
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            scientific_protected, protected
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._SCALED_EURO_CANDIDATE.sub(self._replace_scaled_euro_amount, text)
        text = self._EURO_AMOUNT.sub(self._replace_euro_amount, text)
        text = self._DECIMAL_PERCENT.sub(self._replace_decimal_percent, text)
        text = self._INTEGER_PERCENT.sub(self._replace_integer_percent, text)
        text = self._DECIMAL.sub(self._replace_decimal, text)
        text = self._SIGNED_INTEGER.sub(self._replace_signed_integer, text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    def protect_unsupported_numbers(
        self,
        text: str,
        supported_pattern=None,
        currency_markers=None,
        additional_pattern=None,
    ):
        """Keep supported Luxembourgish numeric expressions available."""
        if additional_pattern is None:
            additional_pattern = regex.compile(
                rf"(?:{self._EURO_AMOUNT.pattern}|{self._SCALED_EURO_CANDIDATE.pattern}|"
                rf"{self._DECIMAL_PERCENT.pattern}|"
                rf"{self._DECIMAL.pattern}|"
                rf"{BaseNumberNormalizer._SCIENTIFIC_LITERAL_PATTERN.pattern})",
                flags=self._EURO_AMOUNT.flags
                | self._DECIMAL_PERCENT.flags
                | self._DECIMAL.flags,
            )
        else:
            additional_pattern = regex.compile(
                rf"(?:{self._EURO_AMOUNT.pattern}|{self._SCALED_EURO_CANDIDATE.pattern}|"
                rf"{self._DECIMAL_PERCENT.pattern}|"
                rf"{self._DECIMAL.pattern}|"
                rf"{BaseNumberNormalizer._SCIENTIFIC_LITERAL_PATTERN.pattern}|"
                rf"{additional_pattern.pattern})",
                flags=self._EURO_AMOUNT.flags | additional_pattern.flags,
            )
        return super().protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_rich_expression,
            currency_markers=currency_markers,
            additional_pattern=additional_pattern,
        )

    def _is_supported_rich_expression(self, token: str) -> bool:
        """Return whether a protected token is a supported rich expression."""
        scaled_euro = self._SCALED_EURO_AMOUNT.fullmatch(token)
        if scaled_euro is not None:
            raw_amount = scaled_euro.group("amount")
            integer, comma, fraction = raw_amount.partition(",")
            integer = "".join(str(unicodedata.decimal(char)) for char in integer)
            fraction = "".join(str(unicodedata.decimal(char)) for char in fraction)
            value = int(integer)
            scale = scaled_euro.group("scale").lower()
            if (
                not integer
                or len(integer) > 1
                and integer.startswith("0")
                or not 1 <= value <= 999
            ):
                return False
            if comma:
                if not 1 <= len(fraction) <= 3:
                    return False
                return scale in {"milliounen", "milliarden"}
            if scale in {"millioun", "milliounen"}:
                return scale == ("millioun" if value == 1 else "milliounen")
            return scale == ("milliard" if value == 1 else "milliarden")
        scientific = self._scientific_components(token)
        if scientific is not None:
            sign, integer, _, _, _ = scientific
            return sign not in {"+", "-", "−"} or integer != "0"
        decimal_percent = self._DECIMAL_PERCENT.fullmatch(token)
        decimal = decimal_percent or self._DECIMAL.fullmatch(token)
        if decimal is not None:
            integer = re.sub(r"[.\u00a0\u202f ]", "", decimal.group("integer"))
            integer = "".join(str(int(char)) for char in integer)
            return bool(integer) and self._supports_plain_cardinal(int(integer))
        euro_match = self._EURO_AMOUNT.fullmatch(token)
        if euro_match is not None:
            raw = euro_match.group("prefix_amount") or euro_match.group("suffix_amount")
            integer, comma, fraction = raw.partition(",")
            integer = re.sub(r"[.\u00a0\u202f ]", "", integer)
            integer = "".join(str(int(char)) for char in integer)
            fraction = "".join(str(int(char)) for char in fraction)
            value = int(integer) if integer else self.max_value + 1
            if not integer or not self._supports_plain_cardinal(value):
                return False
            if comma and value > 1_000_000:
                return False
            return not comma or (len(fraction) == 2 and int(fraction) > 0)
        signed_match = self._SIGNED_INTEGER.fullmatch(token)
        if signed_match is not None:
            value = int("".join(str(int(char)) for char in signed_match.group("value")))
            return self._supports_plain_cardinal(value)
        match = self._INTEGER_PERCENT.fullmatch(token)
        if match is None:
            if token.isdecimal():
                try:
                    value = int("".join(str(int(char)) for char in token))
                except (TypeError, ValueError):
                    return False
                return self._supports_plain_cardinal(value)
            return False
        value = int("".join(str(int(char)) for char in match.group("value")))
        return self._supports_plain_cardinal(value)

    @classmethod
    def _supports_cardinal(cls, value: int) -> bool:
        """Check the sourced sub-million and exact million-scale forms."""
        return 0 <= value <= 1_000_000 or (
            1_000_000 < value <= cls.max_value and value % 1_000_000 == 0
        )

    @classmethod
    def _supports_plain_cardinal(cls, value: int) -> bool:
        """Check cardinals supported without a currency or decimal context."""
        return 0 <= value <= 999_999_999_999

    def _replace_integer_percent(self, match: regex.Match[str]) -> str:
        value = int("".join(str(int(char)) for char in match.group("value")))
        if not self._supports_plain_cardinal(value):
            return match.group()
        return f"{self._spell(value)} prozent"

    def _replace_decimal_percent(self, match: regex.Match[str]) -> str:
        return f"{self._spell_decimal(match)} prozent"

    def _replace_decimal(self, match: regex.Match[str]) -> str:
        return self._spell_decimal(match)

    def _spell_decimal(self, match: regex.Match[str]) -> str:
        integer = re.sub(r"[.\u00a0\u202f ]", "", match.group("integer"))
        integer = "".join(str(int(char)) for char in integer)
        fraction = "".join(str(int(char)) for char in match.group("fraction"))
        if not integer or not self._supports_plain_cardinal(int(integer)):
            return match.group()
        words = f"{self._spell(int(integer))} komma "
        words += " ".join(self._units[int(digit)] for digit in fraction)
        sign = match.group("sign")
        if sign in {"-", "−"}:
            return f"minus {words}"
        if sign == "+":
            return f"plus {words}"
        return words

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse a scientific literal with either common decimal mark."""
        for separator in (",", "."):
            components = BaseNumberNormalizer._parse_scientific_components(
                token,
                decimal_separator=separator,
                max_value=999_999_999_999,
            )
            if components is not None:
                sign, integer, fraction, exponent_sign, exponent = components
                # Luxembourgish school material defines scientific notation
                # with a normalized mantissa from 1 up to (but not including)
                # 10. Reject other coefficients rather than silently
                # normalizing the written expression.
                if not 1 <= int(integer) <= 9:
                    return None
                return sign, integer, fraction, exponent_sign, exponent
        return None

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Read a normalized scientific literal in Luxembourgish words."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = self._spell(int(integer))
        if fraction:
            mantissa += " komma " + " ".join(
                self._units[int(digit)] for digit in fraction
            )
        if sign in {"-", "−"}:
            mantissa = "minus " + mantissa
        elif sign == "+":
            mantissa = "plus " + mantissa
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "minus " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "plus " + exponent_words
        return f"{mantissa} mol zéng erhéicht op d'Muecht {exponent_words}"

    def _replace_signed_integer(self, match: regex.Match[str]) -> str:
        value = int("".join(str(int(char)) for char in match.group("value")))
        if not self._supports_plain_cardinal(value):
            return match.group()
        return f"minus {self._replace_cardinal_value(value)}"

    def _replace_euro_amount(self, match: regex.Match[str]) -> str:
        raw = (match.group("prefix_amount") or match.group("suffix_amount")).strip()
        # A period or space is a grouping separator here only when followed by
        # complete three-digit groups; comma is the sourced decimal separator.
        integer, comma, fraction = (
            raw.replace("\u00a0", " ").replace("\u202f", " ").partition(",")
        )
        integer = re.sub(r"[. ]", "", integer)
        integer = "".join(
            str(int(char)) if char.isdecimal() else char for char in integer
        )
        fraction = "".join(
            str(int(char)) if char.isdecimal() else char for char in fraction
        )
        if not integer or len(fraction) > 2:
            return match.group()
        value = int(integer)
        if not self._supports_plain_cardinal(value) or (comma and value > 1_000_000):
            return match.group()
        words = self._spell(value)
        if comma:
            # Speak.lu documents 1.250,50 € as “... Euro fofzeg”, omitting
            # a spoken minor-unit label for this conventional two-digit form.
            if len(fraction) != 2 or int(fraction) == 0:
                return match.group()
            minor_units = self._spell(int(fraction))
            if value == 0:
                words = f"{minor_units} cent"
            else:
                words += f" Euro {minor_units}"
        else:
            words += " Euro"
        if match.group("sign") in {"-", "−"}:
            words = f"minus {words}"
        elif match.group("sign") == "+":
            words = f"plus {words}"
        return words

    def _replace_scaled_euro_amount(self, match: regex.Match[str]) -> str:
        """Render sourced integer and decimal million/billion euro phrases."""
        if not self._is_supported_rich_expression(match.group()):
            return match.group()
        raw_amount = match.group("amount")
        integer, comma, fraction = raw_amount.partition(",")
        integer = "".join(str(unicodedata.decimal(char)) for char in integer)
        fraction = "".join(str(unicodedata.decimal(char)) for char in fraction)
        amount = int(integer)
        scale = match.group("scale").lower()
        if comma:
            coefficient = f"{self._spell(amount)} komma "
            coefficient += " ".join(self._units[int(digit)] for digit in fraction)
            scale_word = "milliarden" if scale.startswith("milliard") else "milliounen"
            words = f"{coefficient} {scale_word} Euro"
            sign = match.group("sign")
            return (
                f"minus {words}"
                if sign in {"-", "−"}
                else (f"plus {words}" if sign == "+" else words)
            )
        multiplier = 1_000_000_000 if scale.startswith("milliard") else 1_000_000
        words = f"{self._replace_cardinal_value(amount * multiplier)} Euro"
        sign = match.group("sign")
        if sign in {"-", "−"}:
            return f"minus {words}"
        if sign == "+":
            return f"plus {words}"
        return words

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        if not self._supports_plain_cardinal(value):
            return match.group()
        return self._replace_cardinal_value(value)

    def _replace_cardinal_value(self, value: int) -> str:
        """Render one supported integer cardinal through 999 billion."""
        if value >= 1_000_000_000:
            billions, remainder = divmod(value, 1_000_000_000)
            if billions == 1:
                prefix = "eng milliard"
            else:
                coefficient = "zwou" if billions == 2 else self._under_1000(billions)
                prefix = f"{coefficient} Milliarden"
            return prefix if remainder == 0 else f"{prefix} {self._spell(remainder)}"
        return self._spell(value)

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return self._teens[value]
        tens, units = divmod(value, 10)
        prefix = self._tens[tens * 10]
        unit = "een" if units == 1 else self._units[units]
        return prefix if units == 0 else f"{unit}an{prefix}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        prefix = "honnert" if hundreds == 1 else f"{self._units[hundreds]}honnert"
        if remainder == 0:
            return prefix
        if remainder < 10:
            remainder_text = "eent" if remainder == 1 else self._units[remainder]
        else:
            remainder_text = self._under_100(remainder)
        return f"{prefix}{remainder_text}"

    def _under_1m(self, value: int) -> str:
        if value < 1000:
            return self._under_1000(value)
        thousands, remainder = divmod(value, 1000)
        prefix = (
            "dausend" if thousands == 1 else f"{self._under_1000(thousands)}dausend"
        )
        return prefix if remainder == 0 else f"{prefix}{self._under_1000(remainder)}"

    def _spell(self, value: int) -> str:
        if value == 1_000_000:
            return "eng millioun"
        if not 0 <= value <= self.max_value:
            return str(value)
        if value < 1_000_000:
            return self._under_1m(value)

        millions, remainder = divmod(value, 1_000_000)
        if millions == 1:
            million_words = "eng millioun"
        else:
            coefficient = "zwou" if millions == 2 else self._under_1000(millions)
            million_words = f"{coefficient} milliounen"
        return (
            million_words
            if remainder == 0
            else f"{million_words} {self._under_1m(remainder)}"
        )


class LuxembourgishWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Luxembourgish cardinal compounds into digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word converter.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = LuxembourgishDigitsToWordsNumberNormalizer
    # The forward grammar is independently validated only through the exact
    # one-million phrase, even though the paired reverse renderer has a wider
    # numeric range.
    max_value = 1_000_000

    _units = {
        "null": 0,
        "eent": 1,
        "ee": 1,
        "een": 1,
        "eng": 1,
        "zwee": 2,
        "zwou": 2,
        "dräi": 3,
        "véier": 4,
        "fënnef": 5,
        "sechs": 6,
        "siwen": 7,
        "aacht": 8,
        "néng": 9,
    }
    _compound_units = {
        "een": 1,
        "zwee": 2,
        "dräi": 3,
        "véier": 4,
        "fënnef": 5,
        "sechs": 6,
        "siwen": 7,
        "aacht": 8,
        "néng": 9,
    }
    _teens = {
        "zéng": 10,
        "eelef": 11,
        "zwielef": 12,
        "dräizéng": 13,
        "véierzéng": 14,
        "fofzéng": 15,
        "siechzéng": 16,
        "siwwenzéng": 17,
        "uechtzéng": 18,
        "nonzéng": 19,
    }
    _tens = {
        "zwanzeg": 20,
        "drësseg": 30,
        "véierzeg": 40,
        "fofzeg": 50,
        "sechzeg": 60,
        "siwwenzeg": 70,
        "achtzeg": 80,
        "nonzeg": 90,
    }
    _contexts = {
        "euro",
        "cent",
        "komma",
        "punkt",
        "minus",
        "plus",
        "mol",
        "gedeelt",
        "hallschent",
        "hallef",
        "véierel",
        "drëttel",
        "op",
        "vir",
        "hallwer",
        "auer",
        "no",
        "méindeg",
        "dënschdeg",
        "mëttwoch",
        "donneschdeg",
        "freideg",
        "samschdeg",
        "sonndeg",
        "januar",
        "februar",
        "mäerz",
        "abrëll",
        "mee",
        "juni",
        "juli",
        "august",
        "september",
        "oktober",
        "november",
        "dezember",
        "milliounen",
        "milliard",
        "milliarden",
    }
    _number_words = (
        set(_units) | set(_teens) | set(_tens) | {"dausend", "millioun"} | _contexts
    )
    _prefix_contexts = {"joer"}

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        if word in cls._number_words:
            return True
        return cls._parse_under_hundred_word(word) is not None or (
            cls._parse_under_thousand_word(word) is not None
        )

    @classmethod
    def _parse_under_hundred_word(cls, word: str) -> int | None:
        if word in cls._units:
            return cls._units[word]
        if word in cls._teens:
            return cls._teens[word]
        if word in cls._tens:
            return cls._tens[word]
        for tens_word, tens_value in cls._tens.items():
            suffix = "an" + tens_word
            if not word.endswith(suffix):
                continue
            unit_word = word[: -len(suffix)]
            unit = cls._compound_units.get(unit_word)
            if unit is not None:
                return tens_value + unit
        return None

    @classmethod
    def _parse_under_thousand_word(cls, word: str) -> int | None:
        if word == "honnert":
            return 100
        marker = word.find("honnert")
        if marker >= 0:
            prefix = word[:marker]
            coefficient = 1 if not prefix else cls._compound_units.get(prefix)
            if coefficient is None:
                return None
            hundreds = coefficient * 100
            remainder_word = word[marker + len("honnert") :]
            if not remainder_word:
                return hundreds
            remainder = cls._parse_under_hundred_word(remainder_word)
            if remainder is None:
                return None
            return hundreds + remainder
        return cls._parse_under_hundred_word(word)

    @classmethod
    def _parse_thousand_word(cls, word: str) -> int | None:
        marker = word.find("dausend")
        if marker < 0:
            return None
        prefix, suffix = word[:marker], word[marker + len("dausend") :]
        coefficient = 1 if not prefix else cls._parse_under_thousand_word(prefix)
        if coefficient is None or coefficient <= 0:
            return None
        remainder = 0 if not suffix else cls._parse_under_thousand_word(suffix)
        if remainder is None:
            return None
        value = coefficient * 1_000 + remainder
        return value if value <= cls.max_value else None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words) or words[start] in cls._contexts:
            return None
        if words[start] == "eng" and start + 1 < len(words):
            if words[start + 1] == "millioun":
                return 1_000_000, start + 2
            return None
        if words[start] == "dausend":
            return 1_000, start + 1
        if start + 1 < len(words) and words[start + 1] == "millioun":
            return None
        if start + 1 < len(words) and words[start + 1] == "dausend":
            # Luxembourgish cardinals through one million are written as one
            # word; do not accept a separated scale construction.
            return None

        word = words[start]
        value = cls._parse_thousand_word(word)
        if value is None:
            value = cls._parse_under_thousand_word(word)
        return None if value is None or value > cls.max_value else (value, start + 1)

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        # ee/een/eng can be indefinite articles; only accept eng when it forms
        # the explicitly sourced one-million phrase.
        if words[start] in {"ee", "een", "eng"}:
            return start + 1 < len(words) and words[start + 1] == "millioun"
        return True

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        previous = cls._previous_word_in_sentence(text, matches, start) or ""
        following = cls._following_word_in_sentence(text, matches, end) or ""
        if (
            previous in cls._contexts | cls._prefix_contexts
            or following in cls._contexts
        ):
            return False
        return not cls._has_adjacent_unsupported_number_symbol(
            text, matches, start, end
        )
