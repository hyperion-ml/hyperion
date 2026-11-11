"""Slovenian cardinal and numeric-expression normalization.

References:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_SL.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_sl.py
https://github.com/gregopet/zapis-slovenskih-stevil
https://pravopis8v2.amebis.si/gen/sp8.html
https://svetovalnica.zrc-sazu.si/topic/378/branje-in-pisanje-decimalno-zapis%C4%8Danih-%C5%A1tevil/1
https://european-union.europa.eu/document/download/b9fdeae1-dc66-47a7-a902-fb941309e744_sl?filename=publication6336_en.pdf

The digit-to-words renderer supports cardinal integers through
999,999,999,999, comma decimals, signed values, percentages, scientific
notation, and explicitly marked EUR amounts. Decimal fractions preserve their
written precision, reading zero-containing fractions digitwise and other
fractions as cardinals. EUR amounts accept up to two cent digits and use
Slovenian agreement for ``evro``/``cent``. Unsupported or ambiguous
expressions remain unchanged. The configured cardinal ceiling is broader than
the independently sourced examples and is not validated at every composition
boundary.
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


class SlovenianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Slovenian cardinal integer tokens.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _GROUPING_SEPARATORS = (".", " ", "\u00a0", "\u202f")
    _DECIMAL_PERCENT_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        (",",), _GROUPING_SEPARATORS, allow_positive_sign=True
    )
    _ones = (
        "nič",
        "ena",
        "dve",
        "tri",
        "štiri",
        "pet",
        "šest",
        "sedem",
        "osem",
        "devet",
    )
    _teens = (
        "deset",
        "enajst",
        "dvanajst",
        "trinajst",
        "štirinajst",
        "petnajst",
        "šestnajst",
        "sedemnajst",
        "osemnajst",
        "devetnajst",
    )
    _tens = (
        "",
        "",
        "dvajset",
        "trideset",
        "štirideset",
        "petdeset",
        "šestdeset",
        "sedemdeset",
        "osemdeset",
        "devetdeset",
    )
    _hundreds = (
        "",
        "sto",
        "dvesto",
        "tristo",
        "štiristo",
        "petsto",
        "šeststo",
        "sedemsto",
        "osemsto",
        "devetsto",
    )

    def __call__(self, text: str) -> str:
        """Convert supported Slovenian numeric expressions in text.

        Args:
            text: Text containing supported numeric expressions.

        Returns:
            Text with supported numeric expressions spelled in Slovenian.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = BaseNumberNormalizer._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=self._GROUPING_SEPARATORS,
            allow_positive_sign=True,
            positive_word="plus",
        )
        text = self._replace_percentages(text)
        text = self._replace_decimals(text)
        text = self._replace_signed_integers(text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    def _replace_signed_integers(self, text: str) -> str:
        """Render explicitly signed standalone cardinal integers."""
        pattern = regex.compile(
            r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
            r"(?P<sign>[+\-−])(?P<digits>\p{Nd}+)"
            r"(?![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        )

        def replace(match: regex.Match[str]) -> str:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("digits")
            )
            value = int(digits)
            if value > self.max_value or (len(digits) > 1 and digits.startswith("0")):
                return match.group()
            sign_word = "plus" if match.group("sign") == "+" else "minus"
            return f"{sign_word} {self._spell(value)}"

        return pattern.sub(replace, text)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported forms and admit validated Slovenian syntax."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text, supported_pattern=cls._is_supported_numeric_expression
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        if BaseNumberNormalizer._is_supported_euro_amount(
            token,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=cls._GROUPING_SEPARATORS,
            allow_positive_sign=True,
        ):
            return True
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer, _, _, _ = scientific
            return not (len(integer) > 1 and integer.startswith("0"))
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=cls._GROUPING_SEPARATORS,
            ambiguous_three_digit_fraction=False,
            ambiguous_single_grouping_separator=False,
            allow_positive_sign=True,
        ) and cls._fraction_is_supported(token)

    @classmethod
    def _fraction_is_supported(cls, token: str) -> bool:
        """Bound fraction length while retaining exact decimal precision."""
        match = cls._DECIMAL_PERCENT_PATTERN.fullmatch(token)
        return match is not None and (
            match.group("fraction") is None or len(match.group("fraction")) <= 18
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Slovenian comma-decimal scientific notation."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render a base-ten scientific literal without evaluating its power."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        if len(integer) > 1 and integer.startswith("0"):
            return match.group()
        if fraction:
            mantissa = self._render_decimal_parts(integer, fraction, sign)
        else:
            mantissa = self._spell(int(integer))
            if sign in {"-", "−"}:
                mantissa = f"minus {mantissa}"
            elif sign == "+":
                mantissa = f"plus {mantissa}"
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = f"minus {exponent_words}"
        elif exponent_sign == "+":
            exponent_words = f"plus {exponent_words}"
        return f"{mantissa} krat deset na potenco {exponent_words}"

    def _replace_percentages(self, text: str) -> str:
        """Render percentages with Slovenian numeral and noun agreement."""

        def replace(match: regex.Match[str]) -> str:
            if not match.group("percent"):
                return match.group()
            parsed = self._parse_grouped_integer(match.group("integer"))
            if parsed is None or parsed > self.max_value:
                return match.group()
            fraction = match.group("fraction")
            if fraction is not None:
                words = self._render_decimal_parts(
                    str(parsed),
                    self._decimal_digits(fraction),
                    match.group("sign") or "",
                )
                # Slovenian decimal percentages take the genitive singular
                # ``odstotka`` after the fractional quantity.
                return f"{words} odstotka"

            words, noun = self._percentage_integer_form(parsed)
            if match.group("sign") in {"-", "−"}:
                words = f"minus {words}"
            elif match.group("sign") == "+":
                words = f"plus {words}"
            return f"{words} {noun}"

        return self._DECIMAL_PERCENT_PATTERN.sub(replace, text)

    def _replace_decimals(self, text: str) -> str:
        """Render comma decimals and signed values using ``cela`` agreement."""

        def replace(match: regex.Match[str]) -> str:
            if match.group("percent") or match.group("fraction") is None:
                return match.group()
            integer = self._parse_grouped_integer(match.group("integer"))
            if integer is None or integer > self.max_value:
                return match.group()
            return self._render_decimal_parts(
                str(integer),
                self._decimal_digits(match.group("fraction")),
                match.group("sign") or "",
            )

        return self._DECIMAL_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_grouped_integer(cls, text: str) -> int | None:
        """Parse an ungrouped or correctly grouped Slovenian integer."""
        for separator in cls._GROUPING_SEPARATORS:
            if separator in text:
                groups = text.split(separator)
                if not 1 <= len(groups[0]) <= 3 or any(
                    len(group) != 3 for group in groups[1:]
                ):
                    return None
                text = "".join(groups)
                break
        try:
            digits = "".join(str(unicodedata.decimal(char)) for char in text)
            if not digits or (len(digits) > 1 and digits.startswith("0")):
                return None
            return int(digits)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _decimal_digits(text: str) -> str:
        """Convert Unicode decimal digits to an ASCII digit string."""
        return "".join(str(unicodedata.decimal(char)) for char in text)

    def _render_decimal_parts(self, integer: str, fraction: str, sign: str = "") -> str:
        """Render exact decimal digits with Slovenian feminine whole forms."""
        value = int(integer)
        last_two = value % 100
        whole_form = (
            "cela"
            if last_two == 1
            else "celi" if last_two == 2 else "cele" if last_two in {3, 4} else "celih"
        )
        words = f"{self._spell(value)} {whole_form}"
        if "0" in fraction:
            fraction_words = " ".join(self._ones[int(digit)] for digit in fraction)
        else:
            fraction_value = int(fraction)
            fraction_words = (
                " ".join(self._ones[int(digit)] for digit in fraction)
                if fraction_value > self.max_value
                else self._spell(fraction_value)
            )
        words += f" {fraction_words}"
        if sign in {"-", "−"}:
            return f"minus {words}"
        return f"plus {words}" if sign == "+" else words

    def _percentage_integer_form(self, value: int) -> tuple[str, str]:
        """Return number words and the conventional percent noun form."""
        form = value % 100
        words = self._spell(value)
        if form == 1:
            words = self._masculine_final_unit(words)
            return words, "odstotek"
        if form == 2:
            return self._masculine_final_unit(words), "odstotka"
        if form in {3, 4}:
            return self._masculine_final_unit(words), "odstotki"
        return words, "odstotkov"

    @staticmethod
    def _masculine_final_unit(words: str) -> str:
        """Use masculine free-standing unit forms before masculine nouns."""
        forms = {"ena": "en", "dve": "dva", "tri": "trije", "štiri": "štirje"}
        head, separator, tail = words.rpartition(" ")
        if tail in forms:
            return f"{head}{separator}{forms[tail]}"
        if not separator and words in forms:
            return forms[words]
        return words

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render an explicitly marked EUR amount with Slovenian noun forms."""
        words = self._spell(value)
        form = value % 100
        major = {1: "evro", 2: "evra", 3: "evri", 4: "evri"}.get(form, "evrov")
        if form in {1, 2, 3, 4}:
            words = self._masculine_final_unit(words)
        parts = []
        if value or not fraction:
            parts.append(f"{words} {major}")
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_words = self._spell(cents)
                minor = {1: "cent", 2: "centa", 3: "centi", 4: "centi"}.get(
                    cents % 100, "centov"
                )
                parts.append(f"{cents_words} {minor}")
        amount = " in ".join(parts)
        return f"minus {amount}" if negative else amount

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 20:
            return self._ones[value] if value < 10 else self._teens[value - 10]
        tens, ones = divmod(value, 10)
        if not ones:
            return self._tens[tens]
        unit = "dva" if ones == 2 else self._ones[ones]
        return f"{unit}in{self._tens[tens]}"

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        hundreds, remainder = divmod(value, 100)
        prefix = self._hundreds[hundreds]
        return prefix if not remainder else f"{prefix} {self._under_hundred(remainder)}"

    @staticmethod
    def _million_form(value: int) -> tuple[str, str | None]:
        last_two = value % 100
        if last_two == 1:
            return "milijon", "en"
        if last_two == 2:
            return "milijona", "dva"
        if last_two in (3, 4):
            return "milijoni", "trije" if last_two == 3 else "štirje"
        return "milijonov", None

    @staticmethod
    def _billion_form(value: int) -> tuple[str, str | None]:
        last_two = value % 100
        if last_two == 1:
            return "milijarda", None
        if last_two == 2:
            return "milijardi", "dve"
        if last_two in (3, 4):
            return "milijarde", "tri" if last_two == 3 else "štiri"
        return "milijard", None

    def _scale_group(self, value: int, scale: str) -> str:
        if value == 1:
            scale_names = {
                "thousand": "tisoč",
                "million": "milijon",
                "billion": "milijarda",
            }
            return scale_names[scale]
        words = self._under_thousand(value)
        if scale == "thousand":
            last_two = value % 100
            if last_two == 1:
                words = words.rsplit(" ", 1)[0] + " en" if " " in words else "en"
            elif last_two == 2:
                words = words.rsplit(" ", 1)[0] + " dva" if " " in words else "dva"
            return words + " tisoč"
        if scale == "million":
            noun, cardinal_form = self._million_form(value)
            if cardinal_form:
                if " " in words:
                    words = words.rsplit(" ", 1)[0] + " " + cardinal_form
                else:
                    words = cardinal_form
            return words + " " + noun
        noun, cardinal_form = self._billion_form(value)
        if cardinal_form:
            if value < 100:
                words = cardinal_form
            elif " " in words:
                words = words.rsplit(" ", 1)[0] + " " + cardinal_form
        return words + " " + noun

    def _spell(self, value: int) -> str:
        if value == 0:
            return "nič"
        groups = []
        scales = (
            (1_000_000_000, "billion"),
            (1_000_000, "million"),
            (1_000, "thousand"),
        )
        for divisor, scale in scales:
            group, value = divmod(value, divisor)
            if group:
                groups.append(self._scale_group(group, scale))
        if value:
            groups.append(self._under_thousand(value))
        return " ".join(groups)


class SlovenianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Slovenian cardinal groups and their agreement-sensitive scales.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word class for API metadata.
        max_value: Largest cardinal integer accepted by the parser.
    """

    digits_to_words_normalizer_class = SlovenianDigitsToWordsNumberNormalizer
    max_value = SlovenianDigitsToWordsNumberNormalizer.max_value

    _units = {
        "nič": 0,
        "ena": 1,
        "en": 1,
        "dve": 2,
        "dva": 2,
        "tri": 3,
        "trije": 3,
        "štiri": 4,
        "štirje": 4,
        "pet": 5,
        "šest": 6,
        "sedem": 7,
        "osem": 8,
        "devet": 9,
    }
    _teens = {
        "deset": 10,
        "enajst": 11,
        "dvanajst": 12,
        "trinajst": 13,
        "štirinajst": 14,
        "petnajst": 15,
        "šestnajst": 16,
        "sedemnajst": 17,
        "osemnajst": 18,
        "devetnajst": 19,
    }
    _tens = {
        "dvajset": 20,
        "trideset": 30,
        "štirideset": 40,
        "petdeset": 50,
        "šestdeset": 60,
        "sedemdeset": 70,
        "osemdeset": 80,
        "devetdeset": 90,
    }
    _compound_units = {
        "ena": 1,
        "dva": 2,
        "tri": 3,
        "štiri": 4,
        "pet": 5,
        "šest": 6,
        "sedem": 7,
        "osem": 8,
        "devet": 9,
    }
    _hundreds = {
        "sto": 100,
        "dvesto": 200,
        "tristo": 300,
        "štiristo": 400,
        "petsto": 500,
        "šeststo": 600,
        "sedemsto": 700,
        "osemsto": 800,
        "devetsto": 900,
    }
    _scales = {
        "tisoč": 1_000,
        "milijon": 1_000_000,
        "milijona": 1_000_000,
        "milijoni": 1_000_000,
        "milijonov": 1_000_000,
        "milijarda": 1_000_000_000,
        "milijardi": 1_000_000_000,
        "milijarde": 1_000_000_000,
        "milijard": 1_000_000_000,
    }
    _number_words = (
        set(_units) | set(_teens) | set(_tens) | set(_hundreds) | set(_scales)
    )
    _currency_words = {
        "evro",
        "evra",
        "evri",
        "evrov",
        "euro",
        "eur",
        "cent",
        "centa",
        "centi",
        "centov",
        "dolar",
        "dolarja",
        "dolarji",
        "dolarjev",
        "funt",
        "funta",
        "funti",
        "funtov",
    }
    _unsupported_context = _currency_words | {
        "minus",
        "plus",
        "cel",
        "cela",
        "celi",
        "celih",
        "vejica",
        "odstotek",
        "odstotka",
        "odstotki",
        "odstotkov",
        "procent",
        "procenta",
        "procenti",
        "procentov",
        "ura",
        "uri",
        "ure",
        "ur",
        "minuta",
        "minute",
        "minut",
        "sekunda",
        "sekunde",
        "sekund",
        "dan",
        "dni",
        "mesec",
        "meseca",
        "meseci",
        "mesecev",
        "leto",
        "leta",
        "let",
        "letu",
        "letih",
        "pol",
        "pola",
        "polovica",
        "polovice",
        "polovici",
        "tretjina",
        "tretjine",
        "tretjini",
        "četrtina",
        "četrtine",
        "četrtini",
        "prvi",
        "prva",
        "prvo",
        "drugi",
        "druga",
        "drugo",
        "tretji",
        "tretja",
        "tretje",
        "četrti",
        "četrta",
        "četrto",
        "peti",
        "šesti",
        "sedmi",
        "osmi",
        "deveti",
        "deseti",
        "tisoči",
        "milijonti",
        "milijardti",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token can participate in a Slovenian cardinal."""
        # Unit-before-tens compounds are single orthographic words, so they
        # are not present in the whitespace-delimited lexical table. They
        # still need to extend a number span after a scale (``tisoč
        # enaindvajset``), otherwise the parser partially converts it as
        # ``1000 21``.
        return word in cls._number_words or cls._parse_under_hundred(word) is not None

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        # ``in pol`` is a spoken mixed-number construction (for example 2.5),
        # not an integer followed by an independent conjunction and noun.
        if words[end : end + 2] == ["in", "pol"]:
            return False
        return super()._accept_number_span_in_text(text, matches, words, start, end)

    @classmethod
    def _parse_under_hundred(cls, word: str) -> int | None:
        """Parse Slovenian units, teens, tens, and unit-before-tens compounds."""
        if word in cls._units:
            return cls._units[word]
        if word in cls._teens:
            return cls._teens[word]
        if word in cls._tens:
            return cls._tens[word]
        for unit_word, unit_value in cls._compound_units.items():
            for tens_word, tens_value in cls._tens.items():
                if word == f"{unit_word}in{tens_word}":
                    return unit_value + tens_value
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse a Slovenian group below one thousand."""
        if start >= len(words):
            return None
        if words[start] in cls._hundreds:
            value = cls._hundreds[words[start]]
            end = start + 1
            if end < len(words):
                remainder = cls._parse_under_hundred(words[end])
                if remainder is not None:
                    if remainder == 0:
                        return None
                    return value + remainder, end + 1
            return value, end
        value = cls._parse_under_hundred(words[start])
        return None if value is None else (value, start + 1)

    @classmethod
    def _valid_scale_form(cls, value: int, scale_word: str) -> bool:
        """Check Slovenian singular, dual, and plural scale agreement."""
        last_two = value % 100
        if scale_word == "tisoč":
            return True
        if scale_word in {"milijon", "milijona", "milijoni", "milijonov"}:
            expected = (
                "milijon"
                if last_two == 1
                else (
                    "milijona"
                    if last_two == 2
                    else "milijoni" if last_two in {3, 4} else "milijonov"
                )
            )
            return scale_word == expected
        expected = (
            "milijarda"
            if last_two == 1
            else (
                "milijardi"
                if last_two == 2
                else "milijarde" if last_two in {3, 4} else "milijard"
            )
        )
        return scale_word == expected

    @classmethod
    def _valid_scale_agreement(
        cls, value: int, scale_word: str, coefficient_words: list[str]
    ) -> bool:
        """Check gender agreement for masculine/feminine million scales."""
        if scale_word == "tisoč":
            last_two = value % 100
            expected = {1: "en", 2: "dva"}.get(last_two)
            return expected is None or (
                bool(coefficient_words) and coefficient_words[-1] == expected
            )
        last_two = value % 100
        if scale_word in {"milijon", "milijona", "milijoni", "milijonov"}:
            expected = {1: "en", 2: "dva", 3: "trije", 4: "štirje"}.get(last_two)
        else:
            expected = {1: "ena", 2: "dve", 3: "tri", 4: "štiri"}.get(last_two)
        if expected is None:
            return True
        return bool(coefficient_words) and coefficient_words[-1] == expected

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one Slovenian cardinal with descending scale groups."""
        index = start
        total = 0
        previous_scale = cls.max_value + 1
        saw_scale = False
        while index < len(words):
            if words[index] in cls._scales:
                scale_word = words[index]
                scale = cls._scales[scale_word]
                group, end = 1, index + 1
            else:
                parsed = cls._parse_under_thousand(words, index)
                if parsed is None:
                    break
                group, end = parsed
                if end < len(words) and words[end] in cls._scales:
                    scale_word = words[end]
                    scale = cls._scales[scale_word]
                    if not cls._valid_scale_agreement(
                        group, scale_word, words[index:end]
                    ):
                        return None
                    end += 1
                else:
                    scale_word = None
                    scale = None

            if scale is not None:
                if (
                    group == 0
                    or scale >= previous_scale
                    or not cls._valid_scale_form(group, scale_word)
                ):
                    return None
                total += group * scale
                previous_scale = scale
                saw_scale = True
                index = end
                if index < len(words) and cls._is_number_word(words[index]):
                    continue
                break

            if saw_scale:
                if group == 0 or group >= previous_scale:
                    return None
                total += group
                index = end
            else:
                total = group
                index = end
            break

        if index == start or total > cls.max_value:
            return None
        return total, index

    @classmethod
    def _is_valid_number_span(
        cls,
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
    ) -> bool:
        """Preserve Slovenian number-like expressions outside cardinal scope."""
        prefix = text[: matches[start].start()]
        suffix = text[matches[end - 1].end() :]
        if re.search(r"[$€£¥₹]\s*$", prefix) or re.match(r"\s*%", suffix):
            return False
        for index in range(start, end):
            if cls._normalize_word(matches[index].group()) != "en":
                continue
            if (
                index == start
                or index + 1 >= end
                or cls._normalize_word(matches[index - 1].group()) not in cls._hundreds
                or cls._normalize_word(matches[index + 1].group()) not in cls._scales
            ):
                return False
        context = [
            cls._normalize_word(matches[index].group())
            for index in range(max(0, start - 4), min(len(matches), end + 4))
            if (
                index < start
                and cls._tokens_share_sentence(text, matches, index, start)
            )
            or (
                index >= end
                and cls._tokens_share_sentence(text, matches, end - 1, index)
            )
        ]
        if any(word in cls._unsupported_context for word in context):
            return False
        # Do not consume a cardinal prefix of joined Slovenian ordinals (for
        # example ``enaindvajseti`` or ``dvestoti``).
        if any(
            word.endswith("i") and cls._parse_under_hundred(word[:-1]) is not None
            for word in context
        ):
            return False
        return True
