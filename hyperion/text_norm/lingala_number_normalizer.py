"""Lingala cardinal number normalization."""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_LINGALA_UNITS = {
    0: "libungutulu",
    1: "mókó",
    2: "míbalé",
    3: "mísáto",
    4: "mínei",
    5: "mítáno",
    6: "motóbá",
    7: "nsambo",
    8: "mwámbe",
    9: "libwá",
}
_LINGALA_CURRENCY_AMOUNT_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
    r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>FCFA|USD|CDF|XAF|FC)\s*"
    r"(?P<prefix_sign>[+\-−]?)\s*(?P<prefix_amount>\p{Nd}+)"
    r"(?:\s+(?P<prefix_scale>million|millions|milio|billion|billions|milliard|"
    r"milliards|epúná|bipúná))?|"
    r"(?P<suffix_sign>[+\-−]?)\s*(?P<suffix_amount>\p{Nd}+)"
    r"(?:\s+(?P<suffix_scale>million|millions|milio|billion|billions|milliard|"
    r"milliards|epúná|bipúná))?\s*"
    r"(?P<suffix>FCFA|USD|CDF|XAF|FC))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
    flags=regex.IGNORECASE,
)
_LINGALA_CURRENCY_NAMES = {
    "CDF": ("falánga ya kongó", "bafalánga ya kongó"),
    "USD": ("dolarɛ ya ameriki", "badolarɛ ya ameriki"),
    "XAF": ("falánga cfa beac", "bafalánga cfa beac"),
}


class LingalaDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Lingala cardinals and sourced comma decimals.

    Explicit CDF, USD, and XAF whole-unit amounts are supported through the
    cardinal range. USD also accepts exact integer coefficients in million
    expressions; unsupported amount forms remain unchanged.

    Attributes:
        max_value: Largest supported nonnegative cardinal value.
    """

    max_value = 999_999_999_999
    _units = _LINGALA_UNITS

    def __call__(self, text: str) -> str:
        """Expand supported cardinal and comma-decimal tokens.

        Args:
            text: Lingala text containing supported numbers or amounts.

        Returns:
            Text with supported cardinals, decimals, and currency amounts spelled
            out.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_currency_amounts(text)
        text = self._replace_comma_decimals(text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Keep unsupported numeric formats intact while allowing sourced decimals."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=lambda token: cls._is_supported_decimal(token)
            or cls._is_supported_currency_amount(token),
            additional_pattern=_LINGALA_CURRENCY_AMOUNT_PATTERN,
        )

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        match = _LINGALA_CURRENCY_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        if (match.group("prefix") or match.group("suffix")).upper() == "FCFA":
            # FCFA can identify either XAF or XOF; no locale is available here.
            return False
        if any(
            match.group(name) for name in ("sign_before", "prefix_sign", "suffix_sign")
        ):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        scale = match.group("prefix_scale") or match.group("suffix_scale")
        try:
            digits = "".join(str(unicodedata.decimal(char)) for char in amount)
            value = int(digits)
        except (ValueError, TypeError):
            return False
        if len(digits) > 1 and digits.startswith("0"):
            return False
        if scale:
            # Lingala sources attest ``dolare milio 229`` and ``badolare
            # ... milio zomi``. The number-word source independently supports
            # ``milio`` compositions; keep the multiplier within the renderer's
            # validated cardinal range.
            if scale.casefold() not in {"million", "millions", "milio"}:
                return False
            value *= 1_000_000
        return value <= cls.max_value

    def _replace_currency_amounts(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            original = match.group()
            if not self._is_supported_currency_amount(original):
                return original
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            scale = match.group("prefix_scale") or match.group("suffix_scale")
            code = (match.group("prefix") or match.group("suffix")).upper()
            code = {"FC": "CDF"}.get(code, code)
            coefficient = int(
                "".join(str(unicodedata.decimal(char)) for char in amount)
            )
            value = coefficient
            if scale:
                name = _LINGALA_CURRENCY_NAMES[code][0 if coefficient == 1 else 1]
                return f"{name} milio {self._spell(coefficient)}"
            name = _LINGALA_CURRENCY_NAMES[code][0 if value == 1 else 1]
            return f"{name} {self._spell(value)}"

        return _LINGALA_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_decimal(cls, token: str) -> bool:
        pattern = BaseNumberNormalizer._decimal_percent_expression_pattern((",",))
        match = pattern.fullmatch(token)
        if (
            match is None
            or match.group("sign")
            or match.group("percent")
            or match.group("fraction") is None
        ):
            return False
        fraction = match.group("fraction")
        if len(fraction) == 3:
            return False
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("integer")
            )
            return (
                not (len(integer_digits) > 1 and integer_digits.startswith("0"))
                and int(integer_digits) <= cls.max_value
            )
        except (ValueError, TypeError):
            return False

    def _replace_comma_decimals(self, text: str) -> str:
        pattern = BaseNumberNormalizer._decimal_percent_expression_pattern((",",))

        def replace(match: re.Match[str]) -> str:
            original = match.group()
            if not self._is_supported_decimal(original):
                return original
            integer = int(
                "".join(
                    str(unicodedata.decimal(char)) for char in match.group("integer")
                )
            )
            fraction_words = " ".join(
                self._units[unicodedata.decimal(char)]
                for char in match.group("fraction")
            )
            return f"{self._spell(integer)} kóma {fraction_words}"

        return pattern.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        if value > self.max_value:
            return match.group()
        return self._spell(value)

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value == 10:
            return "zómi"
        if value < 20:
            return f"zómi na {self._units[value - 10]}"
        tens, units = divmod(value, 10)
        result = f"ntúkú {self._units[tens]}"
        return result if not units else f"{result} na {self._units[units]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        result = "nkámá" if hundreds == 1 else f"nkámá {self._units[hundreds]}"
        return result if not remainder else f"{result} na {self._under_100(remainder)}"

    def _under_10000(self, value: int) -> str:
        if value < 1000:
            return self._under_1000(value)
        thousands, remainder = divmod(value, 1000)
        result = "nkóto" if thousands == 1 else f"nkóto {self._units[thousands]}"
        return result if not remainder else f"{result} na {self._under_1000(remainder)}"

    def _under_100000(self, value: int) -> str:
        if value < 10000:
            return self._under_10000(value)
        ten_thousands, remainder = divmod(value, 10000)
        result = (
            "monkoko" if ten_thousands == 1 else f"minkoko {self._units[ten_thousands]}"
        )
        return (
            result if not remainder else (f"{result} na {self._under_10000(remainder)}")
        )

    def _spell(self, value: int) -> str:
        if value >= 1_000_000_000:
            billions, remainder = divmod(value, 1_000_000_000)
            result = (
                "epúná" if billions == 1 else f"bipúná {self._under_1000(billions)}"
            )
            return result if not remainder else f"{result} na {self._spell(remainder)}"
        if value == 1_000_000:
            return "efúku"
        if value >= 1_000_000:
            millions, remainder = divmod(value, 1_000_000)
            result = f"milio {self._under_1000(millions)}"
            return result if not remainder else f"{result} na {self._spell(remainder)}"
        if value < 100000:
            return self._under_100000(value)
        hundred_thousands, remainder = divmod(value, 100000)
        result = (
            "elúndu"
            if hundred_thousands == 1
            else f"bilúndu {self._units[hundred_thousands]}"
        )
        return (
            result
            if not remainder
            else (f"{result} na {self._under_100000(remainder)}")
        )


class LingalaWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert supported Lingala cardinal phrases to digits.

    The parser uses explicit unit aliases, scale vocabulary, and the sourced
    ``na`` composition found in the Lingala.be counting article. It supports
    0–999,999 and exactly one million; it does not sum separate unit cardinals.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words renderer.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = LingalaDigitsToWordsNumberNormalizer
    # The forward parser has its own independently validated, smaller range.
    max_value = 1_000_000
    _unit_values = {word: value for value, word in _LINGALA_UNITS.items()}
    _unit_values.update(
        {
            "mísató": 3,
            "motóba": 6,
            "sámbó": 7,
            "nsámbó": 7,
        }
    )
    _scale_values = {
        "nkámá": 100,
        "monkámá": 100,
        "nkóto": 1_000,
        "monkoko": 10_000,
        "minkoko": 10_000,
        "elúndu": 100_000,
        "elundu": 100_000,
        "bilúndu": 100_000,
        "bilundu": 100_000,
    }
    _million_words = {"efúku", "efuku", "makiasi", "epuna"}
    _context_words = {
        "mbongo",
        "bambongo",
        "mosolo",
        "falánga",
        "bafalanga",
        "lofalánga",
        "mfalanga",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in cls._unit_values
            or word in cls._scale_values
            or word in cls._million_words
            or word in cls._context_words
            or word in {"zómi", "ntúkú", "na"}
        )

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        # ``na`` is a number-internal linker, but it is also a common
        # preposition. Never start a numeric span at it; the parser still
        # recognizes it when it follows a valid number group.
        return word != "na" and cls._is_number_word(word)

    @classmethod
    def _parse_group(cls, words: list[str], start: int) -> tuple[int, int, str] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word == "libungutulu":
            return 0, start + 1, "zero"
        unit = cls._unit_values.get(word)
        if unit is not None and unit > 0:
            return unit, start + 1, "unit"
        if word == "zómi":
            return 10, start + 1, "ten"
        if word == "ntúkú":
            if start + 1 >= len(words):
                return None
            coefficient = cls._unit_values.get(words[start + 1])
            if coefficient is None or not 2 <= coefficient <= 9:
                return None
            return coefficient * 10, start + 2, "tens"
        if word in cls._million_words:
            return 1_000_000, start + 1, "scale"
        scale = cls._scale_values.get(word)
        if scale is None:
            return None
        end = start + 1
        coefficient = 1
        if word in {"monkoko", "elúndu", "elundu"}:
            if end < len(words) and words[end] in cls._unit_values:
                return None
        elif word in {"minkoko", "bilúndu", "bilundu"}:
            if end >= len(words):
                return None
            coefficient = cls._unit_values.get(words[end], 0)
            if not 2 <= coefficient <= 9:
                return None
            end += 1
        elif end < len(words) and words[end] in cls._unit_values:
            coefficient = cls._unit_values[words[end]]
            if not 1 <= coefficient <= 9:
                return None
            end += 1
        return scale * coefficient, end, "scale"

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words) or words[start] in cls._context_words:
            return None
        first = cls._parse_group(words, start)
        if first is None:
            return None
        value, cursor, previous_kind = first
        if previous_kind == "zero":
            return (
                (0, cursor)
                if cursor == len(words) or not cls._is_number_word(words[cursor])
                else None
            )

        total = value
        previous_value = value
        while cursor < len(words) and words[cursor] == "na":
            if previous_kind not in {"ten", "tens", "scale"}:
                return None
            following = cls._parse_group(words, cursor + 1)
            if following is None:
                return None
            value, cursor, kind = following
            if value <= 0 or value >= previous_value:
                return None
            if previous_kind in {"ten", "tens"} and not 1 <= value <= 9:
                return None
            total += value
            if total > cls.max_value:
                return None
            previous_value = value
            previous_kind = kind

        if cursor < len(words) and cls._is_number_word(words[cursor]):
            return None
        if total > cls.max_value:
            return None
        if cls._unsupported_following_context(words, cursor):
            return None
        return total, cursor

    @classmethod
    def _unsupported_following_context(cls, words: list[str], end: int) -> bool:
        if end < len(words) and words[end] in cls._context_words:
            return True
        return (
            end + 1 < len(words)
            and words[end] == "ya"
            and words[end + 1] in cls._context_words
        )
