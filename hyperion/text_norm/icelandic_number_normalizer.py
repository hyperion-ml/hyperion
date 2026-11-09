"""Icelandic cardinal integer normalization.

References:
https://elon.io/grammar/icelandic/numbers/cardinals-5-plus
https://www.omniglot.com/language/numbers/icelandic.htm
https://www.lingalot.com/numbers-in-icelandic/
https://www.govinfo.gov/content/pkg/GOVPUB-W-067bbcbf643e5b64f199d9b90ccd2c75/pdf/GOVPUB-W-067bbcbf643e5b64f199d9b90ccd2c75.pdf
https://dspace.ut.ee/server/api/core/bitstreams/4e703410-e2b2-4f8c-9d29-089be0789ac0/content
https://elon.io/grammar/icelandic/numbers/fractions-and-arithmetic
https://island.is/handbaekur/handbok-efnisstefnunnar/stafsetning-og-greinarmerki
https://cb.is/payments/banknotes-and-coin/
https://islensku.ucoz.ru/BeginnersIcelandic.pdf
https://elon.io/grammar/icelandic/numbers/money-and-measures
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

_ICELANDIC_TEENS = {
    10: "tíu",
    11: "ellefu",
    12: "tólf",
    13: "þrettán",
    14: "fjórtán",
    15: "fimmtán",
    16: "sextán",
    17: "sautján",
    18: "átján",
    19: "nítján",
}
_ICELANDIC_TENS = {
    2: "tuttugu",
    3: "þrjátíu",
    4: "fjörutíu",
    5: "fimmtíu",
    6: "sextíu",
    7: "sjötíu",
    8: "áttatíu",
    9: "níutíu",
}


class IcelandicDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Icelandic cardinal and selected numeric expressions.

    Supports nominative cardinals through 999,999,999,999, comma decimals,
    leading minus signs, and percentages. Fractional digits are read one at a
    time to preserve zeros and precision. Explicit ISK amounts use feminine
    króna agreement; comma-decimal amounts are read as decimal krónur rather
    than obsolete eyrir units. Scientific
    notation uses the Icelandic technical reading ``margfaldað með veldi á
    tíu; veldisvísir ...`` and preserves the exponent.

    Attributes:
        max_value: Largest number converted.
    """

    max_value = 999_999_999_999
    _ones = (
        "núll",
        "einn",
        "tveir",
        "þrír",
        "fjórir",
        "fimm",
        "sex",
        "sjö",
        "átta",
        "níu",
    )
    _teens = _ICELANDIC_TEENS
    _tens = _ICELANDIC_TENS
    _NUMERIC_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        decimal_separators=(",",),
        grouping_separators=(".", " ", "\u00a0", "\u202f"),
        allow_positive_sign=True,
    )
    _ISK_AMOUNT = r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    _ISK_DECIMAL_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>ISK)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_ISK_AMOUNT},\p{{Nd}}{{1,18}})|"
        rf"(?P<suffix_amount>{_ISK_AMOUNT},\p{{Nd}}{{1,18}})\s*(?P<suffix>ISK))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
        r"(?!\s+(?i:USD|EUR|GBP|CAD|AUD|DKK|NOK|SEK|JPY|CNY|INR)\b)",
        flags=regex.IGNORECASE,
    )
    _ISK_MILLION_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<coefficient>\p{Nd}+)\s*m\.kr\."
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])[+\-−]?{_ISK_AMOUNT}"
        r"(?:,\p{Nd}+)?\s*[%％]?"
        rf"(?:\s*[+\-−*/×÷]\s*[+\-−]?{_ISK_AMOUNT}(?:,\p{{Nd}}+)?\s*[%％]?)+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _ISK_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>ISK)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_ISK_AMOUNT})|"
        rf"(?P<suffix_amount>{_ISK_AMOUNT})\s*(?P<suffix>ISK))"
        rf"(?!\s+(?:million|billion|trillion|milljón(?:ir)?|milljarð(?:ur|ar))\b)"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_ISK_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"ISK\s*[+\-−]?\s*(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^|\*\*)[+\-−]?\p{Nd}+)|"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^|\*\*)[+\-−]?\p{Nd}+)\s*ISK|"
        r"ISK\s*[+\-−]?\s*\p{Nd}+(?:[.,:/\u2212\- \u00a0\u202f]\p{Nd}+)*|"
        r"[+\-−]?\s*\p{Nd}+(?:[.,:/\u2212\- \u00a0\u202f]\p{Nd}+)*\s*ISK)"
        r"(?:\s+(?:million|billion|trillion|milljón(?:ir)?|milljarð(?:ur|ar)))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    # A scaled million-króna abbreviation is supported only for an integer
    # coefficient. Shield decimal coefficients as a whole so the ordinary
    # decimal pass cannot partially rewrite ``5,2 m.kr.`` while leaving the
    # unsupported currency scale behind.
    _UNSUPPORTED_ISK_MILLION_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)\s*m\.kr\."
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    @classmethod
    def _render_isk_amounts(cls, text: str) -> str:
        """Expand marked ISK amounts as decimal krónur or whole-unit forms."""

        def replace_decimal(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer_text, _, fraction_text = amount.partition(",")
            has_period = "." in integer_text
            has_space = any(char in integer_text for char in " \u00a0\u202f")
            if has_period and has_space:
                return match.group()
            groups = (
                integer_text.split(".")
                if has_period
                else regex.split(r"[ \u00a0\u202f]", integer_text)
            )
            if len(groups) > 1 and (
                not 1 <= len(groups[0]) <= 3
                or any(len(group) != 3 for group in groups[1:])
            ):
                return match.group()
            integer_digits = "".join(groups)
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return match.group()
            try:
                integer_value = int(
                    "".join(str(unicodedata.decimal(char)) for char in integer_digits)
                )
                fraction_digits = "".join(
                    str(unicodedata.decimal(char)) for char in fraction_text
                )
            except (TypeError, ValueError):
                return match.group()
            if integer_value > cls.max_value:
                return match.group()

            number = cls()._spell(integer_value)
            remainder = integer_value % 100
            feminine_forms = {
                1: ("einn", "ein"),
                2: ("tveir", "tvær"),
                3: ("þrír", "þrjár"),
                4: ("fjórir", "fjórar"),
            }
            if remainder % 10 in feminine_forms and not 11 <= remainder <= 14:
                masculine, feminine = feminine_forms[remainder % 10]
                if number.endswith(masculine):
                    number = number[: -len(masculine)] + feminine
            fraction_words = " ".join(
                cls._ones[int(digit)] for digit in fraction_digits
            )
            words = f"{number} komma {fraction_words} krónur"
            sign = sign_before or sign_after
            if sign in {"-", "−"}:
                words = "mínus " + words
            elif sign == "+":
                words = "plús " + words
            return words

        text = cls._ISK_DECIMAL_PATTERN.sub(replace_decimal, text)

        def replace_millions(match: regex.Match[str]) -> str:
            try:
                coefficient = int(
                    "".join(
                        str(unicodedata.decimal(char))
                        for char in match.group("coefficient")
                    )
                )
            except (TypeError, ValueError):
                return match.group()
            if coefficient > 999:
                return match.group()
            number = cls()._spell(coefficient)
            remainder = coefficient % 100
            if remainder % 10 == 1 and not 11 <= remainder <= 14:
                if number.endswith("einn"):
                    number = number[:-4] + "ein"
                elif number == "einn":
                    number = "ein"
            elif remainder % 10 == 2 and not 11 <= remainder <= 14:
                if number.endswith("tveir"):
                    number = number[:-5] + "tvær"
                elif number == "tveir":
                    number = "tvær"
            elif remainder % 10 == 3 and not 11 <= remainder <= 14:
                if number.endswith("þrír"):
                    number = number[:-4] + "þrjár"
                elif number == "þrír":
                    number = "þrjár"
            elif remainder % 10 == 4 and not 11 <= remainder <= 14:
                if number.endswith("fjórir"):
                    number = number[:-6] + "fjórar"
                elif number == "fjórir":
                    number = "fjórar"
            scale = "milljón" if coefficient == 1 else "milljónir"
            words = f"{number} {scale} króna"
            sign = match.group("sign")
            if sign in {"-", "−"}:
                words = "mínus " + words
            elif sign == "+":
                words = "plús " + words
            return words

        text = cls._ISK_MILLION_AMOUNT_PATTERN.sub(replace_millions, text)

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            has_period = "." in amount
            has_space = any(char in amount for char in " \u00a0\u202f")
            if has_period and has_space:
                return match.group()
            groups = (
                amount.split(".")
                if has_period
                else regex.split(r"[ \u00a0\u202f]", amount)
            )
            if len(groups) > 1 and (
                not 1 <= len(groups[0]) <= 3
                or any(len(group) != 3 for group in groups[1:])
            ):
                return match.group()
            digits = "".join(groups)
            if len(digits) > 1 and digits.startswith("0"):
                return match.group()
            try:
                value = int("".join(str(unicodedata.decimal(char)) for char in digits))
            except (TypeError, ValueError):
                return match.group()
            if value > cls.max_value:
                return match.group()
            if value == 100:
                words = "eitt hundrað"
            else:
                words = cls()._spell(value)
                if value >= 100 and words.startswith("hundrað"):
                    words = "eitt " + words
            remainder = value % 100
            if remainder % 10 == 1 and not 11 <= remainder <= 14:
                if words.endswith("einn"):
                    words = words[:-4] + "ein"
                unit = "króna"
            elif remainder % 10 == 2 and not 11 <= remainder <= 14:
                if words.endswith("tveir"):
                    words = words[:-5] + "tvær"
                unit = "krónur"
            elif remainder % 10 == 3 and not 11 <= remainder <= 14:
                if words.endswith("þrír"):
                    words = words[:-4] + "þrjár"
                unit = "krónur"
            elif remainder % 10 == 4 and not 11 <= remainder <= 14:
                if words.endswith("fjórir"):
                    words = words[:-6] + "fjórar"
                unit = "krónur"
            else:
                unit = "krónur"
            sign = sign_before or sign_after
            if sign in {"-", "−"}:
                words = "mínus " + words
            elif sign == "+":
                words = "plús " + words
            return words + " " + unit

        return cls._ISK_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Check supported Icelandic scientific, decimal, or percent syntax."""
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            return not (len(integer_digits) > 1 and integer_digits.startswith("0"))
        if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        ):
            return False
        match = cls._NUMERIC_PATTERN.fullmatch(token)
        if match is None:
            return False
        integer = match.group("integer")
        has_period_grouping = "." in integer
        has_space_grouping = any(char in integer for char in " \u00a0\u202f")
        if has_period_grouping and has_space_grouping:
            return False
        if has_period_grouping or has_space_grouping:
            groups = (
                integer.split(".")
                if has_period_grouping
                else regex.split(r"[ \u00a0\u202f]", integer)
            )
            if not 1 <= len(groups[0]) <= 3 or any(
                len(group) != 3 for group in groups[1:]
            ):
                return False
        if match.group("fraction") is None:
            return True
        try:
            fraction = int(
                "".join(
                    str(unicodedata.decimal(char)) for char in match.group("fraction")
                )
            )
            return fraction <= cls.max_value
        except (TypeError, ValueError):
            return False

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse comma-decimal scientific notation without evaluating it."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Allow validated Icelandic literals through text cleanup."""
        text = cls._render_isk_amounts(text)
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{cls._UNSUPPORTED_ISK_PATTERN.pattern}|{cls._UNSUPPORTED_ISK_MILLION_PATTERN.pattern}|{cls._ARITHMETIC_PATTERN.pattern})",
                flags=cls._UNSUPPORTED_ISK_PATTERN.flags
                | cls._UNSUPPORTED_ISK_MILLION_PATTERN.flags
                | cls._ARITHMETIC_PATTERN.flags,
            ),
        )

    _hundred_forms = (
        "",
        "hundrað",
        "tvö hundruð",
        "þrjú hundruð",
        "fjögur hundruð",
        "fimm hundruð",
        "sex hundruð",
        "sjö hundruð",
        "átta hundruð",
        "níu hundruð",
    )

    def __call__(self, text: str) -> str:
        """Expand supported unsigned cardinal integer tokens.

        Args:
            text: Text containing Icelandic cardinal expressions.

        Returns:
            Text with supported integers written as Icelandic words.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="komma",
            negative_word="mínus",
            positive_word="plús",
            percent_words=" prósent",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render a supported Icelandic power-of-ten expression."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()
        mantissa = integer_digits + ("," + fraction_digits if fraction_digits else "")
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="komma",
            negative_word="",
            percent_words="",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        if sign in {"-", "−"}:
            words = "mínus " + words
        elif sign == "+":
            words = "plús " + words
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "mínus " + exponent
        elif exponent_sign == "+":
            exponent = "plús " + exponent
        return f"{words} margfaldað með veldi á tíu veldisvísir {exponent}"

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(
        self, value: int, neuter: bool = False, feminine: bool = False
    ) -> str:
        if value < 10:
            if neuter and value in {1, 2, 3, 4}:
                return ("núll", "eitt", "tvö", "þrjú", "fjögur")[value]
            if feminine and value in {1, 2, 3, 4}:
                return ("núll", "ein", "tvær", "þrjár", "fjórar")[value]
            return self._ones[value]
        if value < 20:
            return self._teens[value]
        tens, ones = divmod(value, 10)
        unit = self._under_hundred(ones, neuter, feminine) if ones else ""
        return self._tens[tens] + (f" og {unit}" if ones else "")

    def _under_thousand(
        self, value: int, neuter: bool = False, feminine: bool = False
    ) -> str:
        if value < 100:
            return self._under_hundred(value, neuter, feminine)
        hundreds, remainder = divmod(value, 100)
        head = self._hundred_forms[hundreds]
        if not remainder:
            return head
        if remainder < 20 or remainder % 10 == 0:
            return f"{head} og {self._under_hundred(remainder, neuter, feminine)}"
        return f"{head} {self._under_hundred(remainder, neuter, feminine)}"

    def _spell(self, value: int) -> str:
        if value == 0:
            return "núll"

        def singular_scale(count: int) -> bool:
            return count % 10 == 1 and count % 100 != 11

        billions, remainder = divmod(value, 1_000_000_000)
        millions, remainder = divmod(remainder, 1_000_000)
        thousands, remainder = divmod(remainder, 1_000)
        parts = []
        if billions:
            coefficient = self._under_thousand(billions)
            scale = "milljarður" if singular_scale(billions) else "milljarðar"
            parts.append(f"{coefficient} {scale}")
        if millions:
            coefficient = self._under_thousand(millions, feminine=True)
            scale = "milljón" if singular_scale(millions) else "milljónir"
            parts.append(f"{coefficient} {scale}")
        if thousands:
            if thousands == 1:
                parts.append("eitt þúsund")
            else:
                parts.append(f"{self._under_thousand(thousands, neuter=True)} þúsund")
        if remainder:
            tail = self._under_thousand(remainder)
            if parts and remainder < 100 and (remainder < 20 or remainder % 10 == 0):
                parts.append("og " + tail)
            else:
                parts.append(tail)
        return " ".join(parts)


class IcelandicWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Icelandic nominative cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = IcelandicDigitsToWordsNumberNormalizer
    # The word parser has not yet independently validated milljarður phrases.
    max_value = 1_000_000
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+")
    _units = {
        "núll": 0,
        "einn": 1,
        "ein": 1,
        "eitt": 1,
        "tveir": 2,
        "tvær": 2,
        "tvö": 2,
        "þrír": 3,
        "þrjár": 3,
        "þrjú": 3,
        "fjórir": 4,
        "fjórar": 4,
        "fjögur": 4,
        "fimm": 5,
        "sex": 6,
        "sjö": 7,
        "átta": 8,
        "níu": 9,
    }
    _teen_values = {word: value for value, word in _ICELANDIC_TEENS.items()}
    _tens_values = {word: value * 10 for value, word in _ICELANDIC_TENS.items()}
    _teens = _ICELANDIC_TEENS
    _tens = _ICELANDIC_TENS
    _number_words = (
        set(_units)
        | set(_teens.values())
        | set(_tens.values())
        | {
            "og",
            "hundrað",
            "hundruð",
            "þúsund",
            "milljón",
        }
    )
    _unsupported_number_prefix_words = frozenset({"mínus", "plús"})
    _unsupported_number_context_words = frozenset(
        {"mínus", "plús", "komma", "prósent", "sinnum", "deilt"}
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int, end: int
    ) -> tuple[int, int] | None:
        if start >= end:
            return None
        word = words[start]
        if word in cls._units:
            return cls._units[word], start + 1
        if word in cls._teen_values:
            return cls._teen_values[word], start + 1
        if word not in cls._tens_values:
            return None
        value = cls._tens_values[word]
        if start + 2 < end and words[start + 1] == "og":
            unit = words[start + 2]
            if unit in cls._units and cls._units[unit] > 0:
                return value + cls._units[unit], start + 3
        return value, start + 1

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int
    ) -> tuple[int, int] | None:
        if start >= end:
            return None
        index = start
        value = 0
        if words[index] == "hundrað":
            value = 100
            index += 1
        else:
            hundred_marker = next(
                (marker for marker in range(index, end) if words[marker] == "hundruð"),
                None,
            )
            if hundred_marker is not None:
                coefficient = cls._parse_under_hundred(words, index, hundred_marker)
                if coefficient is None or coefficient[1] != hundred_marker:
                    return None
                count = coefficient[0]
                if count < 2 or count > 9:
                    return None
                if not cls._has_neuter_final_unit(words, index, hundred_marker, count):
                    return None
                value = count * 100
                index = hundred_marker + 1
            elif (
                words[index] == "eitt"
                and index + 1 < end
                and words[index + 1] == "hundrað"
            ):
                value = 100
                index += 2

        if index == start:
            parsed = cls._parse_under_hundred(words, start, end)
            return parsed
        if index < end:
            has_leading_and = words[index] == "og"
            number_start = index + 1 if has_leading_and else index
            remainder = cls._parse_under_hundred(words, number_start, end)
            if remainder is None:
                return None
            remainder_value, remainder_end = remainder
            if has_leading_and:
                if remainder_end - number_start != 1:
                    return None
            elif remainder_end - number_start == 1 or remainder_value < 20:
                return None
            value += remainder_value
            index = remainder_end
        return value, index

    @staticmethod
    def _has_neuter_final_unit(
        words: list[str], start: int, end: int, value: int
    ) -> bool:
        """Check gender agreement before neuter scale nouns."""
        if 11 <= value % 100 <= 14:
            return True
        neuter_forms = {1: "eitt", 2: "tvö", 3: "þrjú", 4: "fjögur"}
        expected = neuter_forms.get(value % 10)
        return expected is None or words[end - 1] == expected

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Preserve both operands of sourced ``deilt með`` expressions."""
        if (
            start >= 2
            and words[start - 2 : start] == ["deilt", "með"]
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            return False
        return super()._accept_number_span_in_text(text, matches, words, start, end)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None

        if end - start == 2 and words[start:end] == ["ein", "milljón"]:
            return 1_000_000, end
        if end - start == 1 and words[start] == "milljón":
            return None

        thousand_positions = [
            index for index in range(start, end) if words[index] == "þúsund"
        ]
        if len(thousand_positions) > 1:
            return None
        if thousand_positions:
            marker = thousand_positions[0]
            if marker == start:
                group = 1
            else:
                parsed_group = cls._parse_under_thousand(words, start, marker)
                if parsed_group is None or parsed_group[1] != marker:
                    return None
                group = parsed_group[0]
                if not cls._has_neuter_final_unit(words, start, marker, group):
                    return None
            if group < 1 or group > 999:
                return None
            value = group * 1000
            cursor = marker + 1
            if cursor < end:
                has_leading_and = words[cursor] == "og"
                number_start = cursor + 1 if has_leading_and else cursor
                remainder = cls._parse_under_thousand(words, number_start, end)
                if remainder is None or remainder[1] != end:
                    return None
                remainder_value = remainder[0]
                if remainder_value == 0:
                    return None
                if has_leading_and and not (
                    remainder_value < 20 or remainder_value % 10 == 0
                ):
                    return None
                if not has_leading_and and (
                    remainder_value < 20 or remainder_value % 10 == 0
                ):
                    return None
                value += remainder_value
            return (value, end) if value <= cls.max_value else None

        parsed = cls._parse_under_thousand(words, start, end)
        if parsed is None or parsed[1] != end:
            return None
        value = parsed[0]
        # A bare einn/ein/eitt is commonly an indefinite determiner or
        # pronoun. Keep it unless the number has clear compound context.
        if end - start == 1 and value == 1:
            return None
        return (value, end) if value <= cls.max_value else None
