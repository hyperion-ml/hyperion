"""Sundanese cardinal and numeric-expression normalization.

The Sundanese percentage unit ``persén`` is listed in the Indonesian–Sunda–
Cerbon dictionary published by Indonesia's language agency:
https://repositori.kemendikdasmen.go.id/34665/1/Buku-Kamus19-Lengkap_compressed.pdf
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


class SundaneseDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell contemporary decimal Sundanese cardinals and explicit IDR amounts.

    Attributes:
        max_value: Largest supported nonnegative cardinal value.
    """

    max_value = 10_000_000
    _large_cardinal_anchors = {
        1_000_000_000: "samiliar",
        1_000_000_000_000: "satiriliun",
    }
    _units = {
        0: "enol",
        1: "hiji",
        2: "dua",
        3: "tilu",
        4: "opat",
        5: "lima",
        6: "genep",
        7: "tujuh",
        8: "dalapan",
        9: "salapan",
    }
    _IDR_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix>Rp|IDR)\s*"
        r"(?P<prefix_amount>(?:\p{Nd}{1,3}(?:\.\p{Nd}{3})+|\p{Nd}+)(?:,\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:\.\p{Nd}{3})+|\p{Nd}+)(?:,\p{Nd}{1,2})?)\s*"
        r"(?P<suffix>IDR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_IDR_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)(?:(?:Rp|IDR)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*IDR)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _NEGATIVE_CARDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[-−])(?P<digits>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,]\p{Nd})"
    )
    _SIGNED_CARDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+])(?P<digits>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,]\p{Nd})"
    )
    _DECIMAL_PERCENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<integer>\p{Nd}+)"
        r"(?:,(?P<fraction>\p{Nd}+))?\s*(?:%|％|٪)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _DECIMAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<integer>\p{Nd}+),(?P<fraction>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    )
    _SCIENTIFIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?:[eE][+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|)|"
        r"\s*[xX×*·⋅]\s*(?:10|\p{Nd}{2})(?:\^|\*\*)[+\-−]?\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:\s*[+*/×]\s*[+\-−]?\p{Nd}+(?:,\p{Nd}+)?)+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )

    @classmethod
    def _parse_idr_amount(cls, token: str) -> tuple[int, int] | None:
        """Parse a rupiah amount as whole rupiah and sen, without rounding."""
        integer_text, decimal_mark, fraction_text = token.partition(",")
        if decimal_mark and len(fraction_text) not in {1, 2}:
            return None
        groups = integer_text.split(".")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        digits = integer_text.replace(".", "")
        try:
            value = int("".join(str(unicodedata.decimal(char)) for char in digits))
            sen = (
                int(
                    "".join(
                        str(unicodedata.decimal(char)) for char in fraction_text
                    ).ljust(2, "0")
                )
                if decimal_mark
                else 0
            )
        except (TypeError, ValueError):
            return None
        if len(digits) > 1 and digits[0] == "0":
            return None
        return (value, sen) if value <= cls.max_value else None

    @classmethod
    def _replace_idr_amounts(cls, text: str) -> str:
        """Render explicit Rp/IDR amounts in Sundanese rupiah and sen."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = cls._parse_idr_amount(amount)
            if parsed is None:
                return match.group()
            value, sen = parsed
            words = f"{cls()._spell(value)} rupiah"
            if sen:
                words += f" {cls()._spell(sen)} sen"
            if match.group("sign") in {"-", "−"}:
                return f"minus {words}"
            if match.group("sign") == "+":
                return f"positif {words}"
            return words

        return cls._IDR_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate cardinals and the supported numeric expression forms."""
        if cls._scientific_components(token) is not None:
            return True
        percent = cls._DECIMAL_PERCENT_PATTERN.fullmatch(token)
        if percent is not None:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in percent.group("integer")
            )
            fraction = percent.group("fraction")
            return (
                not (len(digits) > 1 and digits.startswith("0"))
                and int(digits) <= cls.max_value
                and (fraction is None or bool(fraction))
            )
        currency = cls._IDR_AMOUNT_PATTERN.fullmatch(token)
        if currency is not None:
            amount = currency.group("prefix_amount") or currency.group("suffix_amount")
            return cls._parse_idr_amount(amount) is not None
        negative = cls._NEGATIVE_CARDINAL_PATTERN.fullmatch(token)
        if negative is not None:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in negative.group("digits")
            )
            value = int(digits)
            return (len(digits) == 1 or not digits.startswith("0")) and (
                value <= cls.max_value or value in cls._large_cardinal_anchors
            )
        positive = cls._SIGNED_CARDINAL_PATTERN.fullmatch(token)
        if positive is not None:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in positive.group("digits")
            )
            value = int(digits)
            return (len(digits) == 1 or not digits.startswith("0")) and (
                value <= cls.max_value or value in cls._large_cardinal_anchors
            )
        decimal = cls._DECIMAL_PATTERN.fullmatch(token)
        if decimal is not None:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in decimal.group("integer")
            )
            return (
                not (len(digits) > 1 and digits.startswith("0"))
                and int(digits) <= cls.max_value
            )
        try:
            digits = "".join(str(unicodedata.decimal(char)) for char in token)
            value = int(digits)
        except (TypeError, ValueError):
            return False
        return value <= cls.max_value and not (
            len(digits) > 1 and digits.startswith("0")
        )

    def __call__(self, text: str) -> str:
        """Expand supported numbers, percentages, and IDR amounts.

        Args:
            text: Sundanese text containing numeric tokens.

        Returns:
            Text with supported numeric expressions spelled out.
        """
        text = self._replace_idr_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{self._UNSUPPORTED_IDR_PATTERN.pattern}|"
                rf"{self._SCIENTIFIC_CANDIDATE_PATTERN.pattern}|"
                rf"{self._ARITHMETIC_CANDIDATE_PATTERN.pattern})",
                flags=self._UNSUPPORTED_IDR_PATTERN.flags
                | self._SCIENTIFIC_CANDIDATE_PATTERN.flags
                | self._ARITHMETIC_CANDIDATE_PATTERN.flags,
            ),
        )
        text = self._replace_decimals_and_percentages(text)
        text = self._replace_negative_cardinals(text)
        text = self._replace_positive_cardinals(text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _replace_decimals_and_percentages(cls, text: str) -> str:
        """Expand comma decimals and percentages using ``koma`` and ``persén``."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_numeric_expression(match.group()):
                return match.group()
            integer = "".join(
                str(unicodedata.decimal(char)) for char in match.group("integer")
            )
            words = cls()._spell(int(integer))
            fraction = match.group("fraction")
            if fraction:
                fraction_digits = " ".join(
                    cls._units[unicodedata.decimal(char)] for char in fraction
                )
                words += f" koma {fraction_digits}"
            sign = (
                "minus "
                if match.group("sign") in {"-", "−"}
                else "positif " if match.group("sign") == "+" else ""
            )
            return (
                f"{sign}{words} persén"
                if match.group(0).rstrip().endswith(("%", "％", "٪"))
                else f"{sign}{words}"
            )

        text = cls._DECIMAL_PERCENT_PATTERN.sub(replace, text)
        return cls._DECIMAL_PATTERN.sub(replace, text)

    def _replace_negative_cardinals(self, text: str) -> str:
        """Render supported negative integers with the sourced math term."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_numeric_expression(match.group()):
                return match.group()
            digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("digits")
            )
            return f"minus {self._spell(int(digits))}"

        return self._NEGATIVE_CARDINAL_PATTERN.sub(replace, text)

    def _replace_positive_cardinals(self, text: str) -> str:
        """Render explicit positive integers with the documented loan form."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_numeric_expression(match.group()):
                return match.group()
            digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("digits")
            )
            return f"positif {self._spell(int(digits))}"

        return self._SIGNED_CARDINAL_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse comma-decimal scientific notation without evaluating it.

        Sundanese mathematical ``kali`` and ``pangkat`` supply the operator
        wording. Only normalized coefficients from 1 through (but not
        including) 10 are accepted. Explicit positive signs use the documented
        code-mixed ``positif`` convention.
        """
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )
        if parts is None:
            return None
        sign, integer_digits, _, exponent_sign, _ = parts
        if integer_digits not in {str(value) for value in range(1, 10)}:
            return None
        return parts

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation as a deterministic Sundanese convention."""
        if regex.search(r"(?i)(?:Rp|IDR)\s*$", match.string[: match.start()]):
            return match.group()
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " koma " + " ".join(
                self._units[unicodedata.decimal(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = f"minus {mantissa}"
        elif sign == "+":
            mantissa = f"positif {mantissa}"
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = f"minus {exponent}"
        elif exponent_sign == "+":
            exponent = f"positif {exponent}"
        return f"{mantissa} kali sapuluh pangkat {exponent}"

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        if value in self._large_cardinal_anchors:
            return self._large_cardinal_anchors[value]
        if value > self.max_value:
            return match.group()
        return self._spell(value)

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value == 10:
            return "sapuluh"
        if value < 20:
            if value == 11:
                return "sabelas"
            return f"{self._units[value - 10]} belas"
        tens, units = divmod(value, 10)
        words = f"{self._units[tens]} puluh"
        return words if not units else f"{words} {self._units[units]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        prefix = "saratus" if hundreds == 1 else f"{self._units[hundreds]} ratus"
        return prefix if not remainder else f"{prefix} {self._under_100(remainder)}"

    def _spell(self, value: int) -> str:
        if value in self._large_cardinal_anchors:
            return self._large_cardinal_anchors[value]
        if value == 10_000_000:
            return "sabaran"
        if value < 1000:
            return self._under_1000(value)
        if value >= 1_000_000:
            millions, remainder = divmod(value, 1_000_000)
            prefix = "sajuta" if millions == 1 else f"{self._under_1000(millions)} juta"
            if not remainder:
                return prefix
            return f"{prefix} {self._spell(remainder)}"
        thousands, remainder = divmod(value, 1000)
        prefix = "sarébu" if thousands == 1 else f"{self._under_1000(thousands)} rébu"
        return prefix if not remainder else f"{prefix} {self._under_1000(remainder)}"


class SundaneseWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert source-attested Sundanese cardinal phrases to digits.

    The parser recognizes the native decimal forms, selected Lilikuran and
    special numeral alternatives, and descending hundreds/thousands groups.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words renderer.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = SundaneseDigitsToWordsNumberNormalizer
    max_value = 1_000_000_000_000
    _compositional_max_value = 10_000_000
    _units = {
        "enol": 0,
        "nol": 0,
        "hiji": 1,
        "dua": 2,
        "tilu": 3,
        "opat": 4,
        "lima": 5,
        "genep": 6,
        "tujuh": 7,
        "dalapan": 8,
        "salapan": 9,
    }
    _small_phrases = {
        ("sapuluh",): 10,
        ("sabelas",): 11,
        ("dua", "belas"): 12,
        ("tilu", "belas"): 13,
        ("opat", "belas"): 14,
        ("lima", "belas"): 15,
        ("genep", "belas"): 16,
        ("tujuh", "belas"): 17,
        ("dalapan", "belas"): 18,
        ("salapan", "belas"): 19,
        ("dua", "puluh"): 20,
        ("salikur",): 21,
        ("dua", "likur"): 22,
        ("tilu", "likur"): 23,
        ("opat", "likur"): 24,
        ("lima", "likur"): 25,
        ("salawe",): 25,
        ("salawé",): 25,
        ("genep", "likur"): 26,
        ("tujuh", "likur"): 27,
        ("dalapan", "likur"): 28,
        ("salapan", "likur"): 29,
        ("tilu", "puluh"): 30,
        ("opat", "puluh"): 40,
        ("saraju",): 40,
        ("lima", "puluh"): 50,
        ("sékat",): 50,
        ("sekat",): 50,
        ("genep", "puluh"): 60,
        ("sawidak",): 60,
        ("tujuh", "puluh"): 70,
        ("dalapan", "puluh"): 80,
        ("salapan", "puluh"): 90,
    }
    _hundred_words = {"ratus": 100}
    _thousand_words = {
        "rébu": 1_000,
        "rebu": 1_000,
        "sarébu": 1_000,
        "sarebu": 1_000,
    }
    _million_words = {"juta", "yuta", "sajuta"}
    _ten_million_words = {"sabaran", "samaliyun"}
    _large_cardinal_words = {
        "samiliar": 1_000_000_000,
        "satiriliun": 1_000_000_000_000,
    }

    @classmethod
    def _supports_cardinal_value(cls, value: int) -> bool:
        return (
            value <= cls._compositional_max_value
            or value in cls._large_cardinal_words.values()
        )

    @classmethod
    def _number_words(cls) -> set[str]:
        words = set(cls._units) | {"belas", "puluh", "likur", "ratus"}
        words.update(word for phrase in cls._small_phrases for word in phrase)
        words.update(cls._thousand_words)
        words.update(cls._million_words)
        words.update(cls._ten_million_words)
        words.update(cls._large_cardinal_words)
        words.update({"saratus", "samas", "domas", "salaksa", "saketi"})
        return words

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words()

    @classmethod
    def _parse_under_100(cls, words: list[str], start: int) -> tuple[int, int] | None:
        for phrase, value in sorted(
            cls._small_phrases.items(), key=lambda item: len(item[0]), reverse=True
        ):
            end = start + len(phrase)
            if tuple(words[start:end]) == phrase:
                if (
                    value >= 20
                    and value % 10 == 0
                    and end < len(words)
                    and words[end] in cls._units
                    and cls._units[words[end]] > 0
                ):
                    return value + cls._units[words[end]], end + 1
                return value, end
        unit = cls._units.get(words[start]) if start < len(words) else None
        return (unit, start + 1) if unit is not None else None

    @classmethod
    def _parse_under_1000(cls, words: list[str], start: int) -> tuple[int, int] | None:
        if start >= len(words):
            return 0, start
        if words[start] == "saratus":
            prefix = 100
            cursor = start + 1
            remainder = cls._parse_under_100(words, cursor)
            if remainder is not None and remainder[0] == 0:
                return None
            return (
                (prefix, cursor)
                if remainder is None
                else (prefix + remainder[0], remainder[1])
            )
        if words[start] == "samas":
            return 400, start + 1
        if words[start] == "domas":
            return 800, start + 1
        scale_index = next(
            (i for i in range(start, len(words)) if words[i] == "ratus"), None
        )
        if scale_index is not None:
            if scale_index == start:
                coefficient = 1
            else:
                parsed = cls._parse_under_100(words, start)
                if parsed is None or parsed[1] != scale_index:
                    return None
                coefficient = parsed[0]
            if not 1 <= coefficient <= 9:
                return None
            remainder = cls._parse_under_100(words, scale_index + 1)
            if remainder is not None and remainder[0] == 0:
                return None
            return (
                (
                    coefficient * 100,
                    scale_index + 1,
                )
                if remainder is None
                else (coefficient * 100 + remainder[0], remainder[1])
            )
        return cls._parse_under_100(words, start)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] in cls._large_cardinal_words:
            return cls._large_cardinal_words[words[start]], start + 1
        if words[start] in cls._ten_million_words:
            return 10_000_000, start + 1
        if words[start] in {"salaksa", "saketi"}:
            value = 10_000 if words[start] == "salaksa" else 100_000
            return value, start + 1
        stop = start
        number_words = cls._number_words()
        while stop < len(words) and words[stop] in number_words:
            stop += 1
        phrase = words[start:stop]
        if not phrase:
            return None
        scale_positions = [
            i for i, word in enumerate(phrase) if word in cls._thousand_words
        ]
        million_positions = [
            i for i, word in enumerate(phrase) if word in cls._million_words
        ]
        if len(million_positions) > 1:
            return None
        if million_positions:
            index = million_positions[0]
            million_word = phrase[index]
            if million_word == "sajuta":
                if index != 0:
                    return None
                coefficient = 1
            elif index == 0:
                coefficient = 1
            else:
                parsed_coefficient = cls._parse_under_1000(phrase[:index], 0)
                coefficient = (
                    parsed_coefficient[0]
                    if parsed_coefficient is not None and parsed_coefficient[1] == index
                    else 0
                )
            if not 1 <= coefficient <= 9:
                return None
            remainder_words = phrase[index + 1 :]
            remainder = (
                cls._parse_number_words(remainder_words, 0) if remainder_words else None
            )
            if remainder is None:
                if remainder_words:
                    return None
                value, end = coefficient * 1_000_000, index + 1
            else:
                remainder_value, remainder_end = remainder
                if remainder_end != len(remainder_words):
                    return None
                if remainder_value >= 1_000_000:
                    return None
                value = coefficient * 1_000_000 + remainder_value
                end = len(phrase)
            if end != len(phrase) or not cls._supports_cardinal_value(value):
                return None
            return value, stop
        if len(scale_positions) > 1:
            return None
        if scale_positions:
            index = scale_positions[0]
            if index == 0:
                coefficient = 1
            else:
                parsed_coefficient = cls._parse_under_1000(phrase[:index], 0)
                if parsed_coefficient is None or parsed_coefficient[1] != index:
                    return None
                coefficient = parsed_coefficient[0]
            remainder = cls._parse_under_1000(phrase[index + 1 :], 0)
            if remainder is None:
                return None
            if phrase[index + 1 :] and remainder[0] == 0:
                return None
            value = coefficient * 1_000 + remainder[0]
            end = index + 1 + remainder[1]
        else:
            parsed = cls._parse_under_1000(phrase, 0)
            if parsed is None:
                return None
            value, end = parsed
        if end != len(phrase) or not cls._supports_cardinal_value(value):
            return None
        return value, stop
