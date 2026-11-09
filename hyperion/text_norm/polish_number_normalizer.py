"""Polish nominative cardinals and selected numeric expressions.

References:
https://polski.info/grammar/numerals?hl=en
https://rjp.pan.pl/interpunkcja-w-zapisie-liczb-dziesietnych/
https://poradniajezykowa.pl/baza_archiwum.php?AKCJA=&NZP=&POZYCJA=40&TEMAT=Poprawno%C5%9B%C4%87+komunikacyjna&WYRAZ=
https://dzu.nbp.pl/DU_NBP/2024/7/oryginal/akt.pdf
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_pl.py
https://wsjp.pl/haslo/podglad/71273/plus/5184520/plus-piec-stopni

Supports cardinal integers through 999,999,999,999, signed comma decimals,
percentages, and explicitly marked PLN/``zł`` amounts with at most two
fractional digits. Scientific notation is read as a signed mantissa multiplied
by ten to a signed exponent. Ambiguous or unsupported expressions are preserved.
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


class PolishDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Polish cardinal and numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _GROUPING_SEPARATORS = (" ", "\u00a0", "\u202f")
    _DECIMAL_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        decimal_separators=(",",),
        grouping_separators=_GROUPING_SEPARATORS,
        allow_positive_sign=True,
    )
    _AMOUNT = r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)(?:,\p{Nd}{1,2})?"
    _PLN_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>PLN)\s*(?P<prefix_amount>{_AMOUNT})|"
        rf"(?P<suffix_amount>{_AMOUNT})\s*(?P<suffix>PLN|zł))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|,\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[-−]?\p{Nd}+\.(?!\p{Nd})"
    )
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Nd}+(?:,\p{Nd}+)?"
        r"\s*\+\s*\p{Nd}+(?:,\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _ones = (
        "",
        "jeden",
        "dwa",
        "trzy",
        "cztery",
        "pięć",
        "sześć",
        "siedem",
        "osiem",
        "dziewięć",
    )
    _teens = (
        "dziesięć",
        "jedenaście",
        "dwanaście",
        "trzynaście",
        "czternaście",
        "piętnaście",
        "szesnaście",
        "siedemnaście",
        "osiemnaście",
        "dziewiętnaście",
    )
    _tens = (
        "",
        "",
        "dwadzieścia",
        "trzydzieści",
        "czterdzieści",
        "pięćdziesiąt",
        "sześćdziesiąt",
        "siedemdziesiąt",
        "osiemdziesiąt",
        "dziewięćdziesiąt",
    )
    _hundreds = (
        "",
        "sto",
        "dwieście",
        "trzysta",
        "czterysta",
        "pięćset",
        "sześćset",
        "siedemset",
        "osiemset",
        "dziewięćset",
    )

    def __call__(self, text: str) -> str:
        """Convert supported integer tokens in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported numeric expressions spelled in Polish.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"PLN|zł|złoty|złote|złotych|EUR|€"
        )
        text = self._replace_currency_amounts(text)
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._UNSUPPORTED_NUMERIC_CONTEXT_PATTERN,
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="przecinek",
            negative_word="minus",
            positive_word="plus",
            percent_words=" procent",
            grouping_separators=self._GROUPING_SEPARATORS,
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _scientific_components(
        cls, token: str
    ) -> tuple[str, str, str, str, str] | None:
        """Parse Polish scientific notation using the decimal comma."""
        components = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )
        if components is None:
            return None
        _, integer_digits, _, _, _ = components
        if len(integer_digits) != 1 or integer_digits == "0":
            return None
        return components

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate a complete supported Polish number expression."""
        return cls._scientific_components(
            token
        ) is not None or cls._is_supported_decimal_percent(token)

    @classmethod
    def _replace_scientific(cls, match: regex.Match[str]) -> str:
        """Read scientific notation as a mantissa and signed exponent."""
        components = cls._scientific_components(match.group())
        if components is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent_digits = components
        normalizer = cls()
        mantissa = normalizer._spell(int(integer))
        if fraction:
            mantissa += " przecinek " + " ".join(
                normalizer._spell(int(digit)) for digit in fraction
            )
        exponent = normalizer._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "minus " + exponent
        elif exponent_sign == "+":
            exponent = "plus " + exponent
        if sign in {"-", "−"}:
            mantissa = "minus " + mantissa
        elif sign == "+":
            mantissa = "plus " + mantissa
        return f"{mantissa} razy dziesięć do potęgi o wykładniku {exponent}"

    _UNSUPPORTED_PLN_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?:PLN\s*\p{{Nd}}+(?:[ .,\u00a0\u202f/\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[ .,\u00a0\u202f/\-−]\p{{Nd}}+)*\s*(?:PLN|zł))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_NUMERIC_CONTEXT_PATTERN = regex.compile(
        rf"(?:{_UNSUPPORTED_PLN_PATTERN.pattern}|"
        rf"{_UNSUPPORTED_ORDINAL_PATTERN.pattern}|"
        rf"{_ARITHMETIC_PATTERN.pattern})",
        flags=(
            _UNSUPPORTED_PLN_PATTERN.flags
            | _UNSUPPORTED_ORDINAL_PATTERN.flags
            | _ARITHMETIC_PATTERN.flags
        ),
    )

    @classmethod
    def _is_supported_decimal_percent(cls, token: str) -> bool:
        """Check a Polish comma-decimal or percentage expression."""
        match = cls._DECIMAL_PATTERN.fullmatch(token)
        if match is None:
            return False
        integer = match.group("integer")
        for separator in cls._GROUPING_SEPARATORS[1:]:
            integer = integer.replace(separator, " ")
        groups = integer.split(" ")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=cls._GROUPING_SEPARATORS,
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        )

    @classmethod
    def _currency_form(cls, value: int, singular: str, paucal: str, plural: str) -> str:
        last_two = value % 100
        if value == 1:
            return singular
        if 12 <= last_two <= 14:
            return plural
        if 2 <= value % 10 <= 4:
            return paucal
        return plural

    @classmethod
    def _parse_amount(cls, amount: str) -> tuple[int, str | None] | None:
        integer, decimal, fraction = amount.partition(",")
        groups = regex.split(r"[ \u00a0\u202f]", integer)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in integer if not char.isspace()
            )
            fraction_digits = (
                "".join(str(unicodedata.decimal(char)) for char in fraction)
                if decimal
                else None
            )
        except (TypeError, ValueError):
            return None
        if len(digits) > 1 and digits.startswith("0"):
            return None
        value = int(digits)
        if value > cls.max_value:
            return None
        return value, fraction_digits

    @classmethod
    def _replace_currency_amounts(cls, text: str) -> str:
        """Expand explicitly marked Polish złoty amounts without rounding."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = cls._parse_amount(amount)
            if parsed is None:
                return match.group()
            value, fraction = parsed
            grosze = int(fraction.ljust(2, "0")) if fraction else 0
            parts = []
            if value or not grosze:
                parts.append(
                    f"{cls()._spell(value)} "
                    f"{cls._currency_form(value, 'złoty', 'złote', 'złotych')}"
                )
            if grosze:
                parts.append(
                    f"{cls()._spell(grosze)} "
                    f"{cls._currency_form(grosze, 'grosz', 'grosze', 'groszy')}"
                )
            result = " i ".join(parts)
            if match.group("sign") in {"-", "−"}:
                result = "minus " + result
            elif match.group("sign") == "+":
                result = "plus " + result
            return result

        return cls._PLN_PATTERN.sub(replace, text)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Expand supported PLN amounts and preserve other numeric syntax."""
        text = cls._replace_currency_amounts(text)
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=cls._UNSUPPORTED_NUMERIC_CONTEXT_PATTERN,
        )

    def _replace(self, match: re.Match[str]) -> str:
        digits = match.group()
        if len(digits) > 1 and digits.startswith("0"):
            return digits
        value = int(digits)
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int) -> str:
        words = []
        hundreds, remainder = divmod(value, 100)
        if hundreds:
            words.append(self._hundreds[hundreds])
        if 10 <= remainder < 20:
            words.append(self._teens[remainder - 10])
        else:
            tens, ones = divmod(remainder, 10)
            if tens:
                words.append(self._tens[tens])
            if ones:
                words.append(self._ones[ones])
        return " ".join(words)

    @staticmethod
    def _scale_form(value: int, forms: tuple[str, str, str]) -> str:
        last_two = value % 100
        if 11 <= last_two <= 14:
            return forms[2]
        last = value % 10
        if value == 1:
            return forms[0]
        if 2 <= last <= 4:
            return forms[1]
        return forms[2]

    def _spell(self, value: int) -> str:
        if value == 0:
            return "zero"
        groups = []
        for index, forms in enumerate(
            (
                None,
                ("tysiąc", "tysiące", "tysięcy"),
                ("milion", "miliony", "milionów"),
                ("miliard", "miliardy", "miliardów"),
            )
        ):
            value, group = divmod(value, 1000)
            if not group:
                continue
            group_words = self._under_thousand(group)
            if index > 0 and group == 1:
                group_words = ""
            scale = self._scale_form(group, forms) if forms else ""
            groups.append(" ".join(part for part in (group_words, scale) if part))
        return " ".join(reversed(groups))


class PolishWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Polish nominative cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired reverse converter for API metadata.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = PolishDigitsToWordsNumberNormalizer
    max_value = PolishDigitsToWordsNumberNormalizer.max_value
    # Ordinals are adjective-like and can follow cardinal-looking components
    # in compound expressions (e.g. ``tysiąc pierwszy`` = 1001st). Keep the
    # preceding cardinal candidate intact instead of partially rewriting it.
    _ordinal_stems = (
        "pierwsz",
        "drug",
        "trzeci",
        "czwart",
        "piąt",
        "szóst",
        "siódm",
        "ósm",
        "dziewiąt",
        "dziesiąt",
        "jedenast",
        "dwunast",
        "trzynast",
        "czternast",
        "piętnast",
        "szesnast",
        "siedemnast",
        "osiemnast",
        "dziewiętnast",
        "dwudziest",
        "trzydziest",
        "czterdziest",
        "pięćdziesiąt",
        "sześćdziesiąt",
        "siedemdziesiąt",
        "osiemdziesiąt",
        "dziewięćdziesiąt",
        "setn",
        "dwusetn",
        "trzechsetn",
        "czterechsetn",
        "pięćsetn",
        "sześćsetn",
        "siedemsetn",
        "osiemsetn",
        "dziewięćsetn",
        "tysięczn",
        "milionow",
        "miliardow",
    )
    _ordinal_endings = (
        "",
        "y",
        "a",
        "e",
        "ego",
        "ej",
        "emu",
        "ą",
        "ym",
        "ych",
        "ymi",
        "i",
        "ich",
        "im",
        "imi",
    )
    _unsupported_number_prefix_words = frozenset(
        {"minus", "ujemny", "ujemna", "ujemne"}
    )
    _unsupported_number_context_words = frozenset(
        {
            # Explicit arithmetic vocabulary used in spoken operations.
            "plus",
            "minus",
            "razy",
            "podzielone",
            "przez",
            "równa",
            "podzielić",
            "dodać",
            "odjąć",
            "pomnożyć",
            "przecinek",
            "procent",
            "procenta",
            "procentów",
            "złoty",
            "złote",
            "złotych",
            "grosz",
            "grosze",
            "groszy",
            "euro",
            "cent",
            "dolar",
            "dolary",
            "dolarów",
            "trzecia",
            "trzecie",
            "połowa",
            "pół",
            "półtora",
            "półtorej",
            "ćwierć",
            # Spoken decimal/fraction markers and units are not cardinal
            # integer constructions.
            "cała",
            "całe",
            "całych",
            "dziesiąta",
            "dziesiąte",
            "dziesiątych",
            "setna",
            "setne",
            "setnych",
            # Month genitives and the year noun in spoken/full dates.
            "stycznia",
            "lutego",
            "marca",
            "kwietnia",
            "maja",
            "czerwca",
            "lipca",
            "sierpnia",
            "września",
            "października",
            "listopada",
            "grudnia",
            "roku",
            # Counted time units signal duration/time expressions.
            "godzina",
            "godziny",
            "godzin",
            "minuta",
            "minuty",
            "minut",
            "sekunda",
            "sekundy",
            "sekund",
        }
    )
    _units = {
        "zero": 0,
        "jeden": 1,
        "jedna": 1,
        "jedno": 1,
        "dwa": 2,
        "dwie": 2,
        "trzy": 3,
        "cztery": 4,
        "pięć": 5,
        "sześć": 6,
        "siedem": 7,
        "osiem": 8,
        "dziewięć": 9,
    }
    _teens = {
        "dziesięć": 10,
        "jedenaście": 11,
        "dwanaście": 12,
        "trzynaście": 13,
        "czternaście": 14,
        "piętnaście": 15,
        "szesnaście": 16,
        "siedemnaście": 17,
        "osiemnaście": 18,
        "dziewiętnaście": 19,
    }
    _tens = {
        "dwadzieścia": 20,
        "trzydzieści": 30,
        "czterdzieści": 40,
        "pięćdziesiąt": 50,
        "sześćdziesiąt": 60,
        "siedemdziesiąt": 70,
        "osiemdziesiąt": 80,
        "dziewięćdziesiąt": 90,
    }
    _hundreds = {
        "sto": 100,
        "dwieście": 200,
        "trzysta": 300,
        "czterysta": 400,
        "pięćset": 500,
        "sześćset": 600,
        "siedemset": 700,
        "osiemset": 800,
        "dziewięćset": 900,
    }
    _scales = {
        "tysiąc": (1_000, "thousand-one"),
        "tysiące": (1_000, "thousand-few"),
        "tysięcy": (1_000, "thousand-many"),
        "milion": (1_000_000, "million-one"),
        "miliony": (1_000_000, "million-few"),
        "milionów": (1_000_000, "million-many"),
        "miliard": (1_000_000_000, "billion-one"),
        "miliardy": (1_000_000_000, "billion-few"),
        "miliardów": (1_000_000_000, "billion-many"),
    }
    _number_words = (
        set(_units) | set(_teens) | set(_tens) | set(_hundreds) | set(_scales)
    )
    _ambiguous_singletons = {"jeden", "jedna", "jedno", "sto"}
    _currency_words = {
        "złoty",
        "złote",
        "złotych",
        "grosz",
        "grosze",
        "groszy",
        "euro",
        "eur",
        "pln",
        "usd",
        "gbp",
        "zł",
        "cent",
        "centy",
        "centów",
        "dolar",
        "dolary",
        "dolarów",
        "funt",
        "funty",
        "funtów",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Preserve arithmetic and compound ordinal expressions."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if end < len(words) and cls._is_ordinal_form(words[end]):
            return False
        # In Polish, ``dwa/dwie i pół`` is one mixed-number expression. Do
        # not normalize the cardinal prefix on its own; this parser does not
        # implement fractional values or their agreement with scale nouns.
        if end + 1 < len(words) and words[end : end + 2] == ["i", "pół"]:
            first_gap = text[matches[end - 1].end() : matches[end].start()]
            second_gap = text[matches[end].end() : matches[end + 1].start()]
            if (
                first_gap.isspace()
                and second_gap.isspace()
                and not cls._contains_sentence_boundary(first_gap + second_gap)
            ):
                return False
        if start < 2 or words[start - 2 : start] != ["równa", "się"]:
            return True
        return not all(
            text[matches[index - 1].end() : matches[index].start()].isspace()
            for index in (start - 1, start)
        )

    @classmethod
    def _is_ordinal_form(cls, word: str) -> bool:
        """Return whether a token is a recognized inflected ordinal form."""
        return any(
            word == stem + ending
            for stem in cls._ordinal_stems
            for ending in cls._ordinal_endings
        )

    @classmethod
    def _parse_under_hundred(cls, words: list[str], start: int, end: int) -> int | None:
        if start >= end:
            return None
        if end - start == 1:
            word = words[start]
            if word in cls._units:
                return cls._units[word]
            if word in cls._teens:
                return cls._teens[word]
            return cls._tens.get(word)
        tens = cls._tens.get(words[start])
        if tens is None or end - start != 2:
            return None
        unit = cls._units.get(words[start + 1])
        if unit is None or not 1 <= unit <= 9:
            return None
        return tens + unit

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int
    ) -> int | None:
        if start >= end:
            return None
        hundreds = cls._hundreds.get(words[start])
        if hundreds is None:
            return cls._parse_under_hundred(words, start, end)
        if start + 1 == end:
            return hundreds
        remainder = cls._parse_under_hundred(words, start + 1, end)
        return None if remainder in {None, 0} else hundreds + remainder

    @classmethod
    def _scale_form_is_valid(cls, coefficient: int, word: str) -> bool:
        form = cls._scales[word][1]
        last_two = coefficient % 100
        last_digit = coefficient % 10
        few = 2 <= last_digit <= 4 and not 12 <= last_two <= 14
        one = coefficient == 1
        return {
            "thousand-one": one,
            "thousand-few": few,
            "thousand-many": not one and not few,
            "million-one": one,
            "million-few": few,
            "million-many": not one and not few,
            "billion-one": one,
            "billion-few": few,
            "billion-many": not one and not few,
        }[form]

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
            scale, _ = cls._scales[words[marker]]
            if scale >= previous_scale:
                return None
            # Polish scale nouns (tysiąc, milion, miliard) are masculine.
            # Feminine/neuter one and feminine two are valid elsewhere, but
            # not as coefficients of these masculine nouns.
            if any(word in {"jedna", "jedno", "dwie"} for word in words[cursor:marker]):
                return None
            coefficient = (
                1
                if marker == cursor
                else cls._parse_under_thousand(words, cursor, marker)
            )
            if coefficient is None or coefficient == 0:
                return None
            if not cls._scale_form_is_valid(coefficient, words[marker]):
                return None
            total += coefficient * scale
            cursor = marker + 1
            previous_scale = scale

        if cursor < end:
            remainder = cls._parse_under_thousand(words, cursor, end)
            if remainder is None or remainder == 0:
                return None
            total += remainder
        return (total, end) if total <= cls.max_value else None

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Keep unsupported currency and symbol expressions intact."""
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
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
