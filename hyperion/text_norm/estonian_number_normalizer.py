"""Estonian cardinal and selected numeric-expression normalization.

References:
https://www.omniglot.com/language/numbers/estonian.htm
https://teatmik.eki.ee/teatmik/arvsonade-kokku-ja-lahkukirjutamine/
https://eki.ee/teatmik/keelenouvakk/kuidas-kirjutada-eurot/
https://keeleabi.eki.ee/pdf/vaikesed_tarbetekstid2.pdf

Supports cardinal integers through 999,999,999,999, comma decimals and
percentages through three fractional digits, signed values, scientific
notation, and explicitly marked EUR amounts through two cent digits. Number
words use Estonian spelling: teens, tens, and hundreds are joined internally,
while other components are separated by spaces. Unsupported and ambiguous
expressions are preserved.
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


class EstonianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Estonian cardinal integers and numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer. Decimal and percentage
            fractions are limited to three digits, EUR fractions to two cents,
            and scientific mantissas to the shared parser's precision limit.
    """

    max_value = 999_999_999_999
    _GROUPED_INTEGER = r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    _ARITHMETIC_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]){_GROUPED_INTEGER}"
        r"(?:,\p{Nd}+)?(?:\s*\+\s*"
        rf"{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?)+(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
    )
    _EURO_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>EUR|€)\s*(?P<prefix_sign>[+\-−]?)"
        rf"(?P<prefix_amount>{_GROUPED_INTEGER}(?:[.,]\p{{Nd}}{{1,2}})?)|"
        rf"(?P<suffix_amount>{_GROUPED_INTEGER}(?:,\p{{Nd}}{{1,2}})?)"
        r"\s*(?P<suffix>EUR|€))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _EURO_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"(?:EUR|€)\s*[+\-−]?\s*{_GROUPED_INTEGER}(?:[.,]\p{{Nd}}+)?|"
        rf"{_GROUPED_INTEGER}(?:[.,]\p{{Nd}}+)?\s*(?:EUR|€))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _PERCENT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)"
        rf"(?P<number>{_GROUPED_INTEGER})(?P<decimal>,\p{{Nd}}+)?"
        r"\s*[%％](?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _small = (
        "null",
        "üks",
        "kaks",
        "kolm",
        "neli",
        "viis",
        "kuus",
        "seitse",
        "kaheksa",
        "üheksa",
    )
    _teens = (
        "kümme",
        "üksteist",
        "kaksteist",
        "kolmteist",
        "neliteist",
        "viisteist",
        "kuusteist",
        "seitseteist",
        "kaheksateist",
        "üheksateist",
    )
    _tens = (
        "",
        "",
        "kakskümmend",
        "kolmkümmend",
        "nelikümmend",
        "viiskümmend",
        "kuuskümmend",
        "seitsekümmend",
        "kaheksakümmend",
        "üheksakümmend",
    )
    _scales = (
        (1_000_000_000, "miljard", "miljardit"),
        (1_000_000, "miljon", "miljonit"),
        (1_000, "tuhat", "tuhat"),
    )

    def __call__(self, text: str) -> str:
        """Convert Estonian integers, decimals, signs, percents, and EUR.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported integers spelled in Estonian.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_euro_amounts(text)
        text = self._replace_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="koma",
            negative_word="miinus",
            positive_word="pluss",
            percent_words=" protsenti",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            fractional_reading="cardinal",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported numeric forms through text cleanup."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{cls._EURO_CANDIDATE_PATTERN.pattern}|{cls._ARITHMETIC_PATTERN.pattern})",
                flags=cls._EURO_CANDIDATE_PATTERN.flags | cls._ARITHMETIC_PATTERN.flags,
            ),
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        if cls._is_supported_euro_amount(token):
            return True
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return False
            return True
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(" ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        ) and ("," not in token or len(token.rsplit(",", 1)[1].rstrip("%％")) <= 3)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse comma-decimal Estonian scientific notation exactly."""
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )
        if parts is not None:
            return parts
        # Scientific notation makes a point unambiguous as the mantissa's
        # decimal mark even though ordinary Estonian decimals use a comma.
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Spell Estonian scientific notation without evaluating its power."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()

        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            if "0" in fraction_digits:
                fraction_words = " ".join(
                    self._spell(int(digit)) for digit in fraction_digits
                )
            else:
                fraction_words = self._spell(int(fraction_digits))
            mantissa += f" koma {fraction_words}"
        if sign in {"-", "−"}:
            mantissa = f"miinus {mantissa}"
        elif sign == "+":
            mantissa = f"pluss {mantissa}"

        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = f"miinus {exponent}"
        elif exponent_sign == "+":
            exponent = f"pluss {exponent}"
        return f"{mantissa} korrutatud kümnega astmes {exponent}"

    @classmethod
    def _is_supported_euro_amount(cls, token: str) -> bool:
        match = cls._EURO_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign") and match.group("prefix_sign")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        separator = (
            ("." if "." in amount else ",") if match.group("prefix_amount") else ","
        )
        integer, _, fraction = amount.partition(separator)
        groups = regex.split(r"[ \u00a0\u202f]", integer)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        return (
            cls._integer_value("".join(groups)) <= cls.max_value and len(fraction) <= 2
        )

    @staticmethod
    def _integer_value(digits: str) -> int:
        return int("".join(str(unicodedata.decimal(char)) for char in digits))

    def _replace_euro_amounts(self, text: str) -> str:
        """Render explicitly marked euros using Estonian amount wording."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_euro_amount(match.group()):
                return match.group()
            prefix = match.group("prefix") is not None
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            separator = ("." if "." in amount else ",") if prefix else ","
            integer_text, decimal_mark, fraction = amount.partition(separator)
            integer_text = regex.sub(r"[ \u00a0\u202f]", "", integer_text)
            integer = self._integer_value(integer_text)
            sign = match.group("sign") or match.group("prefix_sign") or ""
            words = self._spell(integer)
            words += " euro" if integer == 1 else " eurot"
            if decimal_mark:
                cents = self._integer_value(fraction.ljust(2, "0"))
                if cents:
                    words += f" {self._spell(cents)}"
                    words += " sent" if cents == 1 else " senti"
            if sign in {"-", "−"}:
                words = f"miinus {words}"
            elif sign == "+":
                words = f"pluss {words}"
            return words

        return self._EURO_AMOUNT_PATTERN.sub(replace, text)

    def _replace_percentages(self, text: str) -> str:
        """Render percentages with Estonian partitive singular agreement."""

        def replace(match: regex.Match[str]) -> str:
            integer = self._integer_value(
                regex.sub(r"[ \u00a0\u202f]", "", match.group("number"))
            )
            if integer > self.max_value:
                return match.group()
            words = self._spell(integer)
            if match.group("decimal"):
                fraction = self._decimal_digits(match.group("decimal")[1:])
                if fraction is None:
                    return match.group()
                if "0" in fraction:
                    fraction_words = " ".join(
                        self._spell(int(digit)) for digit in fraction
                    )
                else:
                    fraction_words = self._spell(int(fraction))
                words += f" koma {fraction_words}"
            suffix = (
                " protsent"
                if integer == 1 and not match.group("decimal")
                else " protsenti"
            )
            if match.group("sign") in {"-", "−"}:
                words = f"miinus {words}"
            elif match.group("sign") == "+":
                words = f"pluss {words}"
            return words + suffix

        return self._PERCENT_PATTERN.sub(replace, text)

    @staticmethod
    def _decimal_digits(text: str) -> str | None:
        try:
            return "".join(str(unicodedata.decimal(char)) for char in text)
        except ValueError:
            return None

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._small[value]
        if value < 20:
            return self._teens[value - 10]
        tens, units = divmod(value, 10)
        if not units:
            return self._tens[tens]
        return f"{self._tens[tens]} {self._small[units]}"

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = "sada" if hundreds == 1 else f"{self._small[hundreds]}sada"
        return prefix if not remainder else f"{prefix} {self._under_hundred(remainder)}"

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._small[0]
        words = []
        for scale, singular, plural in self._scales:
            group, value = divmod(value, scale)
            if not group:
                continue
            if scale == 1_000 and group == 1:
                words.append(singular)
            else:
                scale_word = singular if group == 1 else plural
                words.append(f"{self._under_thousand(group)} {scale_word}")
        if value:
            words.append(self._under_thousand(value))
        return " ".join(words)


class EstonianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Estonian cardinal words using their compound and spacing rules.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word class for API metadata.
        max_value: Largest cardinal integer accepted by the parser.
    """

    digits_to_words_normalizer_class = EstonianDigitsToWordsNumberNormalizer
    max_value = EstonianDigitsToWordsNumberNormalizer.max_value

    _small = {
        "null": 0,
        "üks": 1,
        "kaks": 2,
        "kolm": 3,
        "neli": 4,
        "viis": 5,
        "kuus": 6,
        "seitse": 7,
        "kaheksa": 8,
        "üheksa": 9,
    }
    _teens = {
        "kümme": 10,
        "üksteist": 11,
        "kaksteist": 12,
        "kolmteist": 13,
        "neliteist": 14,
        "viisteist": 15,
        "kuusteist": 16,
        "seitseteist": 17,
        "kaheksateist": 18,
        "üheksateist": 19,
    }
    _tens = {
        "kakskümmend": 20,
        "kolmkümmend": 30,
        "nelikümmend": 40,
        "viiskümmend": 50,
        "kuuskümmend": 60,
        "seitsekümmend": 70,
        "kaheksakümmend": 80,
        "üheksakümmend": 90,
    }
    _hundreds = {
        "sada": 100,
        "kakssada": 200,
        "kolmsada": 300,
        "nelisada": 400,
        "viissada": 500,
        "kuussada": 600,
        "seitsesada": 700,
        "kaheksasada": 800,
        "üheksasada": 900,
    }
    _scales = {
        "tuhat": (1_000, None),
        "miljon": (1_000_000, 1),
        "miljonit": (1_000_000, -1),
        "miljard": (1_000_000_000, 1),
        "miljardit": (1_000_000_000, -1),
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in cls._small
            or word in cls._teens
            or word in cls._tens
            or word in cls._hundreds
            or word in cls._scales
        )

    @classmethod
    def _parse_sub_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one Estonian under-thousand group.

        Args:
            words: Normalized word tokens in the current span.
            start: First token to parse.

        Returns:
            The value and exclusive end index, or ``None`` if no group starts
            at ``start``.
        """
        if start >= len(words):
            return None
        word = words[start]
        if word == "üks" and start + 1 < len(words) and words[start + 1] == "sada":
            end = start + 2
            remainder = cls._parse_sub_hundred(words, end)
            if remainder is not None and remainder[0] == 0:
                return None
            return (
                (100 + remainder[0], remainder[1])
                if remainder is not None
                else (100, end)
            )
        if word in cls._hundreds:
            value = cls._hundreds[word]
            end = start + 1
            remainder = cls._parse_sub_hundred(words, end)
            if remainder is not None and remainder[0] == 0:
                return None
            if remainder is not None:
                value += remainder[0]
                end = remainder[1]
            return value, end
        return cls._parse_sub_hundred(words, start)

    @classmethod
    def _parse_sub_hundred(cls, words: list[str], start: int) -> tuple[int, int] | None:
        """Parse an Estonian unit, teen, or tens-plus-unit group."""
        if start >= len(words):
            return None
        word = words[start]
        if word in cls._small or word in cls._teens:
            return cls._small.get(word, cls._teens.get(word)), start + 1
        if word in cls._tens:
            value = cls._tens[word]
            if start + 1 < len(words) and words[start + 1] in cls._small:
                unit = cls._small[words[start + 1]]
                if unit:
                    return value + unit, start + 2
            return value, start + 1
        return None

    @classmethod
    def _parse_number_words(cls, words: list[str], start: int):
        """Parse a cardinal composed from Estonian number groups and scales.

        Args:
            words: Normalized words in the current punctuation-bounded span.
            start: Index of the first candidate number word.

        Returns:
            The integer and exclusive end index, or ``None`` for invalid or
            ambiguous input.
        """
        index = start
        total = 0
        previous_scale = cls.max_value + 1
        saw_scale = False
        while index < len(words):
            if words[index] == "tuhat":
                scale, _ = cls._scales["tuhat"]
                if scale >= previous_scale:
                    return None
                total += scale
                previous_scale = scale
                saw_scale = True
                index += 1
                continue

            parsed = cls._parse_sub_thousand(words, index)
            if parsed is None:
                break
            group, group_end = parsed
            if group_end < len(words) and words[group_end] in cls._scales:
                scale_word = words[group_end]
                scale, agreement = cls._scales[scale_word]
                if group == 0:
                    return None
                if scale >= previous_scale:
                    return None
                if agreement == 1 and group != 1:
                    return None
                if agreement == -1 and group == 1:
                    return None
                total += group * scale
                previous_scale = scale
                saw_scale = True
                index = group_end + 1
                continue

            if saw_scale and group >= previous_scale:
                return None
            if saw_scale and group == 0:
                return None
            total += group
            index = group_end
            break

        if index == start:
            return None
        # A bare ``üks`` can be a pronoun; only convert it as part of a larger
        # numeric construction where its interpretation is clear.
        if index == start + 1 and words[start] == "üks":
            return None
        if total > cls.max_value:
            return None
        return total, index
