"""Standard Malagasy cardinal integer normalization.

Positive-sign wording follows the Malagasy mathematics glossary's ``isa miabo``
("positive number") entry:
https://tenymalagasy.org/bins/contextLists?ctxt=math_arit
https://motmalgache.org/bins/teny2/miabo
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


class MalagasyDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell sourced Malagasy cardinals and selected numeric expressions.

    Attributes:
        max_value: Largest supported value (999,999,999,999).
    """

    max_value = 999_999_999_999
    _DECIMAL_PERCENT_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        (",",), allow_positive_sign=True
    )
    _ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}_])faha-(?P<value>\p{Nd}+)" r"(?![\p{L}\p{M}\p{N}_])",
        flags=regex.IGNORECASE,
    )
    _ORDINAL_SMALL = {
        1: "voalohany",
        2: "faharoa",
        3: "fahatelo",
        4: "fahefatra",
        5: "fahadimy",
        6: "fahenina",
        7: "fahafito",
        8: "fahavalo",
        9: "fahasivy",
        10: "fahafolo",
    }
    _ARIARY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>MGA|Ar)\s*"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_value>\d+(?:,\d{1,2})?)|"
        r"(?P<suffix_value>\d+(?:,\d{1,2})?)\s*(?P<suffix>MGA|Ar))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _BINARY_ADDITION_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:\s*\+\s*\p{Nd}+(?:,\p{Nd}+)?)+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _small = (
        "aotra",
        "iray",
        "roa",
        "telo",
        "efatra",
        "dimy",
        "enina",
        "fito",
        "valo",
        "sivy",
    )
    _tens = {
        1: "folo",
        2: "roapolo",
        3: "telopolo",
        4: "efapolo",
        5: "dimampolo",
        6: "enimpolo",
        7: "fitopolo",
        8: "valopolo",
        9: "sivifolo",
    }
    _hundreds = {
        1: "zato",
        2: "roanjato",
        3: "telonjato",
        4: "efajato",
        5: "dimanjato",
        6: "eninjato",
        7: "fitonjato",
        8: "valonjato",
        9: "sivinjato",
    }

    def __call__(self, text: str) -> str:
        """Expand supported expressions and preserve unsupported formats.

        Args:
            text: Text containing ASCII digit tokens.

        Returns:
            Text with supported numeric expressions written in standard Malagasy.
        """
        text, currency_arithmetic = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"MGA|Ar"
        )
        text = self._replace_numeric_ordinals(text)
        text, originals = self.protect_unsupported_numbers(text)
        originals = BaseNumberNormalizer.merge_protected_numbers(
            currency_arithmetic, originals
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_ariary_amounts(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="faingo",
            negative_word="isa miiba",
            positive_word="isa miabo",
            percent_words=" isan-jato",
            fractional_reading="cardinal",
            ambiguous_three_digit_fraction=True,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return BaseNumberNormalizer.restore_protected_numbers(text, originals)

    def _replace_numeric_ordinals(self, text: str) -> str:
        """Expand explicitly marked Malagasy ``faha-`` ordinal numbers."""

        def replace(match: regex.Match[str]) -> str:
            raw = match.group("value")
            try:
                digits = "".join(str(unicodedata.decimal(char)) for char in raw)
                if len(digits) > 1 and digits.startswith("0"):
                    return match.group()
                value = int(digits)
            except ValueError:
                return match.group()
            if value < 1 or value > self.max_value:
                return match.group()
            if value in self._ORDINAL_SMALL:
                return self._ORDINAL_SMALL[value]
            # The sourced Malagasy number-word model uses ``faha`` as a
            # separate word before the cardinal phrase; use that consistently
            # as the canonical scoring form.
            return f"faha {self._spell(value)}"

        return self._ORDINAL_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse comma-decimal Malagasy scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Read a scientific literal using sourced Malagasy math terms."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " faingo " + " ".join(
                self._small[unicodedata.decimal(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = f"isa miiba {mantissa}"
        elif sign == "+":
            mantissa = f"isa miabo {mantissa}"
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = f"isa miiba {exponent}"
        elif exponent_sign == "+":
            exponent = f"isa miabo {exponent}"
        # The dictionary sources document the multiplication and exponentiation
        # terms, but not one mandatory complete spoken scientific phrase.
        return f"{mantissa} ampitomboina folo toraka {exponent}"

    def _replace_ariary_amounts(self, text: str) -> str:
        """Render exact ariary amounts, including representable iraimbilanja."""

        def replace(match: regex.Match[str]) -> str:
            raw = match.group("prefix_value") or match.group("suffix_value")
            components = self._parse_ariary_amount(raw)
            if components is None:
                return match.group()
            value, subunits = components
            words = f"{self._spell(value)} ariary"
            if subunits:
                words += f" sy {self._spell(subunits)} iraimbilanja"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if match.group("sign_before") and match.group("sign_after"):
                return match.group()
            if sign == "+":
                return f"isa miabo {words}"
            return f"isa miiba {words}" if sign in {"-", "−"} else words

        return self._ARIARY_PATTERN.sub(replace, text)

    @classmethod
    def _parse_ariary_amount(cls, raw: str) -> tuple[int, int] | None:
        """Parse an exact decimal ariary amount as whole ariary and fifths."""
        whole, decimal_mark, fraction = raw.partition(",")
        if len(fraction) > 2 or (len(whole) > 1 and whole.startswith("0")):
            return None
        try:
            value = int(whole)
            subunits = 0
            if decimal_mark:
                denominator = 10 ** len(fraction)
                numerator = int(fraction) * 5
                if numerator % denominator:
                    return None
                subunits = numerator // denominator
        except ValueError:
            return None
        if value > cls.max_value:
            return None
        return value, subunits

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Allow supported Malagasy decimal, percent, and ariary forms through."""

        supported_ariary = regex.compile(
            r"(?i)(?:[+\-−]?\s*(?:MGA|Ar)\s*\d+(?:[.,]\d+)?|"
            r"[+\-−]?\s*\d+(?:[.,]\d+)?\s*(?:MGA|Ar))"
        )

        def is_supported(token: str) -> bool:
            token = token.strip()
            if self._scientific_components(token) is not None:
                return True
            ariary_match = self._ARIARY_PATTERN.fullmatch(token)
            if ariary_match:
                sign_before = ariary_match.group("sign_before") or ""
                sign_after = ariary_match.group("sign_after") or ""
                if sign_before and sign_after:
                    return False
                raw = ariary_match.group("prefix_value") or ariary_match.group(
                    "suffix_value"
                )
                return self._parse_ariary_amount(raw) is not None
            return BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=self.max_value,
                decimal_separators=(",",),
                ambiguous_three_digit_fraction=True,
                allow_positive_sign=True,
            )

        additional_pattern = regex.compile(
            rf"(?:{supported_ariary.pattern}|{self._BINARY_ADDITION_PATTERN.pattern})",
            flags=supported_ariary.flags | self._BINARY_ADDITION_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=is_supported,
            additional_pattern=additional_pattern,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int, compound: bool = False) -> str:
        if value < 10:
            if compound and value == 1:
                return "iraika"
            return self._small[value]
        tens, units = divmod(value, 10)
        if tens == 1:
            if not units:
                return "folo"
            # The independently sourced rule uses iraika, not iray, as the
            # units digit in a larger number such as 11 or 111.
            unit = "iraika" if units == 1 else self._small[units]
            return f"{unit} ambin'ny folo"
        return (
            self._tens[tens]
            if not units
            else f"{self._small[units]} amby {self._tens[tens]}"
        )

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        hundreds, remainder = divmod(value, 100)
        if hundreds == 1:
            if remainder == 0:
                return "zato"
            return f"{self._under_hundred(remainder, compound=True)} amby zato"
        words = [self._hundreds[hundreds]]
        if remainder:
            words.insert(0, self._under_hundred(remainder, compound=True))
        return " sy ".join(words)

    def _under_million(self, value: int, composite: bool = False) -> str:
        """Spell a positive value below one million in ascending place order."""
        components = []
        units = value % 10
        tens = value // 10 % 10
        hundreds = value // 100 % 10
        thousands = value // 1_000 % 10
        ten_thousands = value // 10_000 % 10
        hundred_thousands = value // 100_000 % 10

        if value == 100:
            return "zato"
        if 100 < value < 200:
            return f"{self._under_hundred(value - 100, compound=True)} amby zato"
        if units:
            unit_word = (
                "iraika"
                if units == 1 and (value != 1 or composite)
                else self._small[units]
            )
            components.append(unit_word)
        if tens:
            if tens == 1:
                components.append("folo")
            else:
                components.append(self._tens[tens])
        if hundreds:
            components.append(self._hundreds[hundreds])
        if thousands:
            components.append(
                "arivo" if thousands == 1 else f"{self._small[thousands]} arivo"
            )
        if ten_thousands:
            components.append(f"{self._small[ten_thousands]} alina")
        if hundred_thousands:
            components.append(f"{self._small[hundred_thousands]} hetsy")

        if not components:
            return self._small[0]
        if units and tens:
            connector = "ambin'ny" if tens == 1 else "amby"
            first = f"{components[0]} {connector} {components[1]}"
            return " sy ".join((first, *components[2:]))
        return " sy ".join(components)

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._small[0]
        millions, remainder = divmod(value, 1_000_000)
        if millions:
            million_part = f"{self._under_million(millions)} tapitrisa"
            if remainder:
                remainder_part = self._under_million(remainder, composite=True)
                return f"{remainder_part} sy {million_part}"
            return million_part
        return self._under_million(value)


class MalagasyWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse sourced standard Malagasy cardinal expressions.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = MalagasyDigitsToWordsNumberNormalizer
    max_value = 1_000_000
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*")

    _units = {
        "iray": 1,
        "iraika": 1,
        "roa": 2,
        "telo": 3,
        "efatra": 4,
        "dimy": 5,
        "enina": 6,
        "fito": 7,
        "valo": 8,
        "sivy": 9,
    }
    _tens = {
        "folo": 10,
        "roapolo": 20,
        "telopolo": 30,
        "efapolo": 40,
        "dimampolo": 50,
        "enimpolo": 60,
        "fitopolo": 70,
        "valopolo": 80,
        "sivifolo": 90,
    }
    _hundreds = {
        "zato": 100,
        "roanjato": 200,
        "telonjato": 300,
        "efajato": 400,
        "dimanjato": 500,
        "eninjato": 600,
        "fitonjato": 700,
        "valonjato": 800,
        "sivinjato": 900,
    }
    _scales = {"arivo": 1_000, "alina": 10_000, "hetsy": 100_000}
    _number_words = (
        set(_units)
        | set(_tens)
        | set(_hundreds)
        | set(_scales)
        | {"aotra", "amby", "ambin'ny", "sy", "tapitrisa"}
    )
    _unsupported_context = {
        "ariary",
        "iraimbilanja",
        "isan",
        "faha",
        "amin'ny",
        "ora",
        "minitra",
        "segondra",
    }

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        return super()._normalize_word(word).replace("’", "'")

    @classmethod
    def _parse_component(cls, word: str) -> tuple[int, int] | None:
        """Return a simple place component as ``(value, place rank)``."""
        if word == "aotra":
            return 0, 1
        if word in cls._units:
            return cls._units[word], 1
        if word in cls._tens:
            return cls._tens[word], 10
        if word in cls._hundreds:
            return cls._hundreds[word], 100
        return None

    @classmethod
    def _parse_under_two_hundred(cls, words: list[str]) -> tuple[int, int] | None:
        if len(words) == 3 and words[1:] == ["ambin'ny", "folo"]:
            unit = cls._units.get(words[0])
            return (10 + unit, 10) if unit is not None and unit > 0 else None

        if "amby" not in words:
            if len(words) != 1:
                return None
            component = cls._parse_component(words[0])
            if component is None:
                return None
            value, rank = component
            return (value, rank) if value <= 99 else None

        terms = []
        current = []
        for word in words:
            if word == "amby":
                if not current:
                    return None
                terms.append(current)
                current = []
            else:
                current.append(word)
        if not current:
            return None
        terms.append(current)
        if len(terms) not in {2, 3}:
            return None

        components = []
        for term in terms:
            # The low-order side may itself be a teen expression, as in
            # ``iraika ambin'ny folo amby zato`` (111). Parse each chunk with
            # the under-200 grammar before checking ascending place ranks.
            component = cls._parse_under_two_hundred(term)
            if component is None and len(term) == 1:
                component = cls._parse_component(term[0])
            if component is None:
                return None
            components.append(component)
        ranks = [rank for _, rank in components]
        if any(left >= right for left, right in zip(ranks, ranks[1:])):
            return None
        value = sum(value for value, _ in components)
        return (value, ranks[-1]) if 0 < value <= 199 else None

    @classmethod
    def _parse_chunk(cls, words: list[str]) -> tuple[int, int] | None:
        if not words:
            return None
        if len(words) == 1 and words[0] in cls._hundreds:
            return cls._hundreds[words[0]], 100
        if words[-1] in cls._scales:
            if len(words) == 1:
                coefficient = 1 if words[0] == words[-1] else None
            elif len(words) == 2 and words[0] in cls._units:
                coefficient = cls._units[words[0]]
            else:
                return None
            if coefficient is None or coefficient <= 0:
                return None
            scale = cls._scales[words[-1]]
            return coefficient * scale, scale
        return cls._parse_under_two_hundred(words)

    @classmethod
    def _parse_phrase(cls, words: list[str]) -> int | None:
        if "tapitrisa" in words:
            if words[-1] != "tapitrisa":
                return None
            coefficient_words = words[:-1]
            if coefficient_words in ([], ["iray"]):
                return 1_000_000
            if len(coefficient_words) == 1 and coefficient_words[0] in cls._units:
                return cls._units[coefficient_words[0]] * 1_000_000
            return None

        chunks = []
        current = []
        for word in words:
            if word == "sy":
                if not current:
                    return None
                chunks.append(current)
                current = []
            else:
                current.append(word)
        if not current:
            return None
        chunks.append(current)

        components = []
        for chunk in chunks:
            component = cls._parse_chunk(chunk)
            if component is None:
                return None
            components.append(component)
        ranks = [rank for _, rank in components]
        if any(left >= right for left, right in zip(ranks, ranks[1:])):
            return None
        total = sum(value for value, _ in components)
        # ``sy`` joins place components of a number whose complete value is
        # above 199. Do not reject an early low-order subtotal before later
        # (higher-place) components have been included. A single lexical
        # component, including zero, does not use ``sy`` and remains valid.
        return total if len(components) == 1 or total > 199 else None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        best = None
        for end in range(start + 1, min(start + 33, len(words) + 1)):
            value = cls._parse_phrase(words[start:end])
            if value is not None:
                best = (value, end)
        return best

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word not in {"amby", "ambin'ny", "sy"} and cls._is_number_word(word)

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        return (
            previous not in cls._unsupported_context
            and following not in cls._unsupported_context
            and not (following is not None and following.startswith("ampaha"))
        )
