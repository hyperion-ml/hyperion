"""Catalan numeric expressions and explicit word-to-digit parsing.

The reverse renderer follows the established ``num2words`` rules. The forward
parser uses a language-specific grammar, independently checked Catalan
orthography examples, and preserves unsupported or ambiguous expressions.

References:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_CA.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_ca.py

The reverse renderer covers cardinals through 1,000,000,000,000,000,000,
negative values, comma decimals, percentages, and explicitly identified EUR
amounts with up to two fractional digits, and standard scientific notation.
Scientific percentages append ``per cent`` without evaluating the exponent;
currency-attached scientific percentages remain unchanged.
The forward parser handles documented cardinal scale composition to that
bound; other numeric forms remain unchanged.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class CatalanDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Catalan cardinal integer tokens.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 1_000_000_000_000_000_000
    _SCIENTIFIC_NUMBER = (
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*\s*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:EUR|€)\s*"
        rf"[+\-−]?\s*{_SCIENTIFIC_NUMBER}|[+\-−]?{_SCIENTIFIC_NUMBER}\s*"
        r"(?:EUR|€))%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _units = (
        "zero",
        "un",
        "dos",
        "tres",
        "quatre",
        "cinc",
        "sis",
        "set",
        "vuit",
        "nou",
    )
    _under_thirty = (
        "zero",
        "un",
        "dos",
        "tres",
        "quatre",
        "cinc",
        "sis",
        "set",
        "vuit",
        "nou",
        "deu",
        "onze",
        "dotze",
        "tretze",
        "catorze",
        "quinze",
        "setze",
        "disset",
        "divuit",
        "dinou",
        "vint",
        "vint-i-un",
        "vint-i-dos",
        "vint-i-tres",
        "vint-i-quatre",
        "vint-i-cinc",
        "vint-i-sis",
        "vint-i-set",
        "vint-i-vuit",
        "vint-i-nou",
    )
    _tens = {
        3: "trenta",
        4: "quaranta",
        5: "cinquanta",
        6: "seixanta",
        7: "setanta",
        8: "vuitanta",
        9: "noranta",
    }
    _hundreds = (
        "",
        "cent",
        "dos-cents",
        "tres-cents",
        "quatre-cents",
        "cinc-cents",
        "sis-cents",
        "set-cents",
        "vuit-cents",
        "nou-cents",
    )

    def __call__(self, text: str) -> str:
        """Convert supported Catalan numeric expressions in text.

        Args:
            text: Text containing Catalan numeric expressions.

        Returns:
            Text with supported numeric expressions spelled in Catalan.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            currency_markers=("*",),
            additional_pattern=self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN,
        )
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
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="coma",
            negative_word="menys",
            percent_words=" per cent",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="cardinal",
            ambiguous_three_digit_fraction=False,
            ambiguous_single_grouping_separator=True,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate one Catalan scientific, EUR, decimal, percent, or integer token."""
        return (
            cls._is_supported_scientific_percentage(token)
            or cls._scientific_components(token) is not None
            or BaseNumberNormalizer._is_supported_euro_amount(
                token,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
            )
            or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=cls.max_value,
                decimal_separators=(",",),
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=False,
                ambiguous_single_grouping_separator=True,
            )
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        return (
            match is not None
            and cls._scientific_components(match.group("number")) is not None
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render Catalan scientific percentages without evaluating exponents."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_percentage(token):
                return token
            scientific = regex.fullmatch(
                rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", match.group("number")
            )
            if scientific is None:
                return token
            return f"{self._replace_scientific(scientific)} per cent"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(
        cls, token: str
    ) -> tuple[str, str, str, str, str] | None:
        """Parse normalized Catalan scientific notation with comma decimals."""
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
    def _replace_scientific(cls, match: regex.Match[str]) -> str:
        """Read a scientific value as a Catalan product and power of ten."""
        components = cls._scientific_components(match.group())
        if components is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = (
            components
        )
        normalizer = cls()
        mantissa = normalizer._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " coma " + " ".join(
                normalizer._spell(int(digit)) for digit in fraction_digits
            )
        exponent = normalizer._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "menys " + exponent
        elif exponent_sign == "+":
            exponent = "més " + exponent
        if sign in {"-", "−"}:
            mantissa = "menys " + mantissa
        elif sign == "+":
            mantissa = "més " + mantissa
        return f"{mantissa} per deu elevat a {exponent}"

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render an explicitly identified euro amount in Catalan."""
        words = f"{self._spell(value)} euro{'' if value == 1 else 's'}"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cent_words = (
                    "un cèntim" if cents == 1 else f"{self._spell(cents)} cèntims"
                )
                words = f"{words} amb {cent_words}" if value else cent_words
        return f"menys {words}" if negative else words

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Allow supported Catalan numeric expressions through text cleanup."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=(
                CatalanDigitsToWordsNumberNormalizer._is_supported_numeric_expression
            ),
            additional_pattern=(
                CatalanDigitsToWordsNumberNormalizer._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN
            ),
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 30:
            return self._under_thirty[value]
        tens, units = divmod(value, 10)
        return (
            self._tens[tens]
            if not units
            else f"{self._tens[tens]}-{self._units[units]}"
        )

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = self._hundreds[hundreds]
        return prefix if not remainder else f"{prefix} {self._under_hundred(remainder)}"

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = (
                "mil" if thousands == 1 else f"{self._under_thousand(thousands)} mil"
            )
            return (
                prefix
                if not remainder
                else f"{prefix} {self._under_thousand(remainder)}"
            )
        scales = (
            (10**18, "trilió", "trilions"),
            (10**15, "mil bilions", "mil bilions"),
            (10**12, "bilió", "bilions"),
            (10**9, "mil milions", "mil milions"),
            (10**6, "milió", "milions"),
        )
        for scale, singular, plural in scales:
            if value < scale:
                continue
            count, remainder = divmod(value, scale)
            count_words = "un" if count == 1 else self._spell(count)
            noun = singular if count == 1 else plural
            prefix = f"{count_words} {noun}"
            return prefix if not remainder else f"{prefix} {self._spell(remainder)}"
        return str(value)


class CatalanWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Catalan cardinal words with explicit compounds and scales.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = CatalanDigitsToWordsNumberNormalizer.max_value
    digits_to_words_normalizer_class = CatalanDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["zero"])

    _UNITS = {
        "zero": 0,
        "un": 1,
        "una": 1,
        "u": 1,
        "dos": 2,
        "dues": 2,
        "tres": 3,
        "quatre": 4,
        "cinc": 5,
        "sis": 6,
        "set": 7,
        "vuit": 8,
        "nou": 9,
    }
    _SMALL = {
        "deu": 10,
        "onze": 11,
        "dotze": 12,
        "tretze": 13,
        "catorze": 14,
        "quinze": 15,
        "setze": 16,
        "disset": 17,
        "divuit": 18,
        "dinou": 19,
        "vint": 20,
    }
    _TENS = {
        "trenta": 30,
        "quaranta": 40,
        "cinquanta": 50,
        "seixanta": 60,
        "setanta": 70,
        "vuitanta": 80,
        "noranta": 90,
    }
    _HUNDRED_COEFFICIENTS = {
        "dos": 2,
        "dues": 2,
        "tres": 3,
        "quatre": 4,
        "cinc": 5,
        "sis": 6,
        "set": 7,
        "vuit": 8,
        "nou": 9,
    }
    _NUMBER_WORDS = frozenset(
        {
            *_UNITS,
            *_SMALL,
            *_TENS,
            *_HUNDRED_COEFFICIENTS,
            "i",
            "cent",
            "cents",
            "centes",
            "mil",
            "milió",
            "milions",
            "bilió",
            "bilions",
            "trilió",
            "trilions",
        }
    )
    _UNSUPPORTED_CONTEXT_WORDS = frozenset(
        {
            "menys",
            "negatiu",
            "negativa",
            "coma",
            "punt",
            "vírgula",
            "per",
            "percent",
            "percentatge",
            "euro",
            "euros",
            "dòlar",
            "dòlars",
            "lliura",
            "lliures",
            "franc",
            "francs",
            "pesseta",
            "pessetes",
            "cèntim",
            "cèntims",
            "mig",
            "mitja",
            "terç",
            "terços",
            "quart",
            "quarts",
            "hora",
            "hores",
            "minut",
            "minuts",
            "segon",
            "segons",
            "gener",
            "febrer",
            "març",
            "abril",
            "maig",
            "juny",
            "juliol",
            "agost",
            "setembre",
            "octubre",
            "novembre",
            "desembre",
        }
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        # ``i`` is the ordinary conjunction as well as an internal bridge in
        # Catalan numeral compounds. Do not let a preceding prose ``i`` absorb
        # the following independently parseable number expression.
        return word != "i" and cls._is_number_word(word)

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        """Split an ordinary ``i`` from a following independent cardinal."""
        if (
            end + 1 >= len(words)
            or words[end] != "i"
            or not cls._can_start_number(words[end + 1])
        ):
            return False
        run_end = end + 2
        while run_end < len(words) and cls._is_number_word(words[run_end]):
            run_end += 1
        return cls._parse_value(words[start:run_end], cls.max_value) is None

    @classmethod
    def _is_number_boundary_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Use whitespace ``i`` as a list boundary, not a hyphenated part."""
        if end + 1 >= len(words) or words[end] != "i":
            return False
        before = text[matches[end - 1].end() : matches[end].start()]
        after = text[matches[end].end() : matches[end + 1].start()]
        if not before.isspace() or not after.isspace():
            return False
        return cls._is_number_boundary(words, start, end)

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Keep unsupported numeric phrases intact instead of converting a prefix."""
        for index in (start - 1, end):
            if index < 0 or index >= len(matches):
                continue
            gap = (
                text[matches[index].end() : matches[start].start()]
                if index < start
                else text[matches[end - 1].end() : matches[index].start()]
            )
            if gap and not (gap.isspace() or gap == "-"):
                continue
            if (
                cls._normalize_word(matches[index].group())
                in cls._UNSUPPORTED_CONTEXT_WORDS
            ):
                return False
            if (
                index == end
                and cls._normalize_word(matches[index].group()) == "de"
                and index + 1 < len(matches)
                and cls._normalize_word(matches[index + 1].group())
                in {
                    "gener",
                    "febrer",
                    "març",
                    "abril",
                    "maig",
                    "juny",
                    "juliol",
                    "agost",
                    "setembre",
                    "octubre",
                    "novembre",
                    "desembre",
                }
            ):
                return False
        return True

    @classmethod
    def _is_joinable_gap(cls, gap: str) -> bool:
        """Allow whitespace and Catalan cardinal hyphens between components."""
        if cls._contains_sentence_boundary(gap):
            return False
        return bool(gap) and (gap.isspace() or gap == "-")

    @classmethod
    def _under_hundred(cls, words: list[str]) -> int | None:
        if not words:
            return None
        if len(words) == 1:
            word = words[0]
            if word in cls._UNITS:
                return cls._UNITS[word]
            return cls._SMALL.get(word, cls._TENS.get(word))
        if len(words) == 2 and words[0] == "vint" and words[1] == "i":
            return None
        if len(words) == 3 and words[0] == "vint" and words[1] == "i":
            unit = cls._UNITS.get(words[2])
            return 20 + unit if unit is not None and unit > 0 else None
        if words[0] in cls._TENS:
            rest = words[1:]
            if len(rest) == 1:
                unit = cls._UNITS.get(rest[0])
                if unit is not None and 0 < unit < 10:
                    return cls._TENS[words[0]] + unit
        return None

    @classmethod
    def _under_thousand(cls, words: list[str]) -> int | None:
        if not words:
            return None
        direct = cls._under_hundred(words)
        if direct is not None:
            return direct
        if words == ["cent"]:
            return 100

        hundred = None
        remainder_start = 0
        if words[0] == "cent":
            hundred = 100
            remainder_start = 1
        elif len(words) >= 2 and words[1] in {"cents", "centes"}:
            coefficient = cls._HUNDRED_COEFFICIENTS.get(words[0])
            if coefficient is not None:
                hundred = coefficient * 100
                remainder_start = 2
        if hundred is None:
            return None
        if remainder_start == len(words):
            return hundred
        remainder = cls._under_hundred(words[remainder_start:])
        if remainder is None or remainder == 0:
            return None
        return hundred + remainder

    @classmethod
    def _parse_value(cls, words: list[str], max_value: int) -> int | None:
        if not words:
            return 0
        direct = cls._under_thousand(words)
        if direct is not None and direct <= max_value:
            return direct

        # Long-scale multiword names must be matched before their inner ``mil``.
        for phrase, scale in (
            (["mil", "bilions"], 10**15),
            (["mil", "milions"], 10**9),
        ):
            for i in range(len(words) - 1):
                if words[i : i + 2] != phrase:
                    continue
                if max_value < scale:
                    return None
                coefficient = 1 if i == 0 else cls._parse_value(words[:i], 999)
                if coefficient is None:
                    return None
                if i > 0 and (
                    coefficient == 1
                    or any(item in {"una", "dues", "centes"} for item in words[:i])
                ):
                    return None
                remainder = cls._parse_value(words[i + 2 :], scale - 1)
                if remainder is None:
                    return None
                value = coefficient * scale + remainder
                return value if value <= max_value else None

        scales = (
            ("trilió", "trilions", 10**18, 999),
            ("bilió", "bilions", 10**12, 999),
            ("milió", "milions", 10**6, 999),
            ("mil", "mil", 10**3, 999),
        )
        for singular, plural, scale, coefficient_max in scales:
            if scale > max_value:
                continue
            for i, word in enumerate(words):
                if word not in {singular, plural}:
                    continue
                coefficient = (
                    1 if i == 0 else cls._parse_value(words[:i], coefficient_max)
                )
                if coefficient is None:
                    return None
                # Milió, bilió, and trilió are masculine scale nouns. Their
                # cardinal coefficients therefore require masculine forms
                # (``un milió``, ``dos milions``), unlike feminine quantities
                # such as ``dues-centes mil``.
                if singular == "mil" and i > 0 and coefficient == 1:
                    # Catalan uses bare ``mil`` for exactly 1,000 (not
                    # ``un/una mil``), but coefficients can agree with a
                    # feminine counted noun: ``dues mil persones`` or
                    # ``vint-i-una mil persones``.
                    return None
                if singular != "mil" and any(
                    item in {"una", "dues", "centes"} for item in words[:i]
                ):
                    return None
                if singular != "mil" and i == 0:
                    return None
                if singular != "mil" and coefficient == 1 and words[i - 1] != "un":
                    return None
                if singular != "mil" and ((word == singular) != (coefficient == 1)):
                    return None
                remainder = cls._parse_value(words[i + 1 :], scale - 1)
                if remainder is None:
                    return None
                value = coefficient * scale + remainder
                return value if value <= max_value else None
        return None

    def _parse_number_words(
        self, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Return the longest complete Catalan cardinal prefix."""
        end = start
        best = None
        while end < len(words) and self._is_number_word(words[end]):
            end += 1
            candidate = words[start:end]
            if len(candidate) == 1 and candidate[0] in {"un", "una", "u"}:
                continue
            value = self._parse_value(candidate, self.max_value)
            if value is not None:
                best = (value, end)
        return best
