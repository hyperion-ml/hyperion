"""Bulgarian cardinal integers with standalone neuter forms.

References:
https://deos.mu-sofia.bg/sector_bulgarian_programs/materiali/grammar/7%20numerale.pdf
https://www.fsi-language-courses.org/fsi-bulgarian-basic-course/19-an-excursion/
https://ibl.bas.bg/ezikovispravki/vaprosi/znachenie-i-upotreba-na-dumi-i-izrazi-1/2170
https://www.bnb.bg/AboutUs/AUEurosystem/AUAccessionToTheEuroArea/AUAEFIQuestionsAndAnswers/POAEFI_QUESTIONSANDANS8_BG

Supports ungrouped nonnegative cardinal integers through 999,999,999,999,
Bulgarian decimal/sign/percentage forms, scientific notation, and explicit EUR
amounts with up to two fractional digits. BGN amounts are preserved as
historical currency expressions; the Bulgarian National Bank states that EUR
became Bulgaria's official currency on 2026-01-01.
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


class BulgarianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Bulgarian cardinal integer tokens.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _GROUPED_INTEGER = r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    _ARITHMETIC_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]){_GROUPED_INTEGER}"
        r"(?:,\p{Nd}+)?(?:\s*\+\s*"
        rf"{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?)+(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
    )
    _DECIMAL_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)"
        rf"(?P<integer>{_GROUPED_INTEGER}),(?P<fraction>\p{{Nd}}{{1,3}})"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _PERCENT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)"
        rf"(?P<number>{_GROUPED_INTEGER})(?P<decimal>,\p{{Nd}}{{1,3}})?"
        r"\s*[%％](?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _SIGNED_INTEGER_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−])"
        rf"(?P<number>{_GROUPED_INTEGER})(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})"
    )
    _EUR_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>EUR|€)\s*(?P<prefix_amount>{_GROUPED_INTEGER}"
        r"(?:,\p{Nd}{1,2})?)|"
        rf"(?P<suffix_amount>{_GROUPED_INTEGER}(?:,\p{{Nd}}{{1,2}})?)"
        r"\s*(?P<suffix>EUR|€))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _EUR_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"(?:EUR|€)\s*[+\-−]?\s*{_GROUPED_INTEGER}(?:[.,]\p{{Nd}}+)?|"
        rf"{_GROUPED_INTEGER}(?:[.,]\p{{Nd}}+)?\s*(?:EUR|€))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    # BGN is historical since Bulgaria adopted EUR. Preserve old lev amounts
    # atomically; otherwise their comma-decimal portion is mistaken for an
    # ordinary Bulgarian decimal and only partially normalized.
    _BGN_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)(?:"
        r"BGN\s*[+\-−]?\s*\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*\s*BGN)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _DECIMAL_DENOMINATORS = {
        1: ("десета", "десети"),
        2: ("стотна", "стотни"),
        3: ("хилядна", "хилядни"),
    }
    _ones_m = (
        "нула",
        "един",
        "два",
        "три",
        "четири",
        "пет",
        "шест",
        "седем",
        "осем",
        "девет",
    )
    _ones_f = (
        "нула",
        "една",
        "две",
        "три",
        "четири",
        "пет",
        "шест",
        "седем",
        "осем",
        "девет",
    )
    _ones_n = (
        "нула",
        "едно",
        "две",
        "три",
        "четири",
        "пет",
        "шест",
        "седем",
        "осем",
        "девет",
    )
    _teens = (
        "десет",
        "единадесет",
        "дванадесет",
        "тринадесет",
        "четиринадесет",
        "петнадесет",
        "шестнадесет",
        "седемнадесет",
        "осемнадесет",
        "деветнадесет",
    )
    _tens = (
        "",
        "",
        "двадесет",
        "тридесет",
        "четиридесет",
        "петдесет",
        "шестдесет",
        "седемдесет",
        "осемдесет",
        "деветдесет",
    )
    _hundreds = (
        "",
        "сто",
        "двеста",
        "триста",
        "четиристотин",
        "петстотин",
        "шестстотин",
        "седемстотин",
        "осемстотин",
        "деветстотин",
    )

    def __call__(self, text: str) -> str:
        """Convert Bulgarian integers, decimals, percentages, and EUR amounts.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported numbers and explicit EUR amounts spelled in
            Bulgarian; historical BGN amounts remain unchanged.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_eur_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_percentages(text)
        text = self._replace_decimals(text)
        text = self._replace_signed_integers(text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect unsupported expressions while allowing Bulgarian forms."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{cls._EUR_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._BGN_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._ARITHMETIC_PATTERN.pattern})",
                flags=(
                    cls._EUR_CANDIDATE_PATTERN.flags
                    | cls._BGN_CANDIDATE_PATTERN.flags
                    | cls._ARITHMETIC_PATTERN.flags
                ),
            ),
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer, fraction, _, _ = scientific
            return (
                not (len(integer) > 1 and integer.startswith("0"))
                and len(fraction) <= 3
            )
        if cls._is_supported_eur_amount(token):
            return True
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        ) and ("," not in token or len(token.rsplit(",", 1)[1].rstrip("%％")) <= 3)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse a Bulgarian scientific literal without evaluating its power."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render a sourced Bulgarian power-of-ten expression."""
        parts = self._scientific_components(match.group())
        if parts is None or not self._is_supported_numeric_expression(match.group()):
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("," + fraction if fraction else "")
        if fraction:
            words = self._replace_decimals(mantissa)
        else:
            words = self._spell(int(integer))
        if sign in {"-", "−"}:
            words = "минус " + words
        elif sign == "+":
            words = "плюс " + words
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "минус " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "плюс " + exponent_words
        return f"{words} умножено по десет на степен {exponent_words}"

    @classmethod
    def _is_supported_eur_amount(cls, token: str) -> bool:
        match = cls._EUR_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        integer, _, fraction = amount.partition(",")
        groups = regex.split(r"[. \u00a0\u202f]", integer)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        return int("".join(groups)) <= cls.max_value and len(fraction) <= 2

    def _replace_eur_amounts(self, text: str) -> str:
        """Render explicit euro amounts using Bulgarian currency forms."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_eur_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer_text, separator, fraction = amount.partition(",")
            integer = int(regex.sub(r"[. \u00a0\u202f]", "", integer_text))
            words = f"{self._spell(integer)} евро"
            if separator:
                cents = int(fraction.ljust(2, "0"))
                if cents:
                    cents_words = self._spell(cents, "m")
                    cents_noun = "евроцент" if cents == 1 else "евроцента"
                    words += f" и {cents_words} {cents_noun}"
            if match.group("sign") in {"-", "−"}:
                return f"минус {words}"
            return f"плюс {words}" if match.group("sign") == "+" else words

        return self._EUR_PATTERN.sub(replace, text)

    def _replace_percentages(self, text: str) -> str:
        """Render Bulgarian percentage values with masculine agreement."""

        def replace(match: regex.Match[str]) -> str:
            number = match.group("number") + (match.group("decimal") or "")
            integer_text, separator, fraction = number.partition(",")
            integer_value = self._parse_grouped_integer(integer_text)
            if integer_value is None:
                return match.group()
            if integer_value > self.max_value:
                return match.group()
            if separator:
                fraction_digits = self._decimal_digits(fraction)
                decimal = self._decimal_words(fraction_digits)
                if decimal is None:
                    return match.group()
                words = f"{self._spell(integer_value)} цяло и {decimal}"
            else:
                words = self._spell(integer_value, "m")
            suffix = "процент" if integer_value == 1 and not separator else "процента"
            if match.group("sign"):
                sign_word = "плюс" if match.group("sign") == "+" else "минус"
                words = f"{sign_word} {words}"
            return f"{words} {suffix}"

        return self._PERCENT_PATTERN.sub(replace, text)

    def _replace_decimals(self, text: str) -> str:
        """Read comma decimals as whole units and fractional-place names."""

        def replace(match: regex.Match[str]) -> str:
            integer = self._parse_grouped_integer(match.group("integer"))
            fraction = self._decimal_digits(match.group("fraction"))
            if integer is None or fraction is None or integer > self.max_value:
                return match.group()
            denominator = self._DECIMAL_DENOMINATORS.get(len(fraction))
            if denominator is None:
                return match.group()
            fraction_value = int(fraction)
            numerator = self._spell(fraction_value, "f")
            denominator_word = denominator[0] if fraction_value == 1 else denominator[1]
            words = f"{self._spell(integer)} цяло и {numerator} {denominator_word}"
            if match.group("sign") in {"-", "−"}:
                return f"минус {words}"
            return f"плюс {words}" if match.group("sign") == "+" else words

        return self._DECIMAL_PATTERN.sub(replace, text)

    def _replace_signed_integers(self, text: str) -> str:
        """Render standalone negative cardinal integers."""

        def replace(match: regex.Match[str]) -> str:
            value = self._parse_grouped_integer(match.group("number"))
            if value is None or value > self.max_value:
                return match.group()
            words = self._spell(value)
            return f"плюс {words}" if match.group("sign") == "+" else f"минус {words}"

        return self._SIGNED_INTEGER_PATTERN.sub(replace, text)

    @staticmethod
    def _decimal_digits(text: str) -> str | None:
        try:
            return "".join(str(unicodedata.decimal(char)) for char in text)
        except ValueError:
            return None

    @classmethod
    def _decimal_integer(cls, text: str) -> int | None:
        digits = cls._decimal_digits(text)
        return int(digits) if digits is not None else None

    @classmethod
    def _parse_grouped_integer(cls, text: str) -> int | None:
        groups = regex.split(r"[. \u00a0\u202f]", text)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        return cls._decimal_integer("".join(groups))

    def _decimal_words(self, fraction: str) -> str | None:
        if len(fraction) not in self._DECIMAL_DENOMINATORS:
            return None
        numerator = self._spell(int(fraction), "f")
        denominator = self._DECIMAL_DENOMINATORS[len(fraction)]
        return f"{numerator} {denominator[0] if int(fraction) == 1 else denominator[1]}"

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_twenty(self, value: int, gender: str = "n") -> str:
        if value < 10:
            return (
                self._ones_m
                if gender == "m"
                else self._ones_f if gender == "f" else self._ones_n
            )[value]
        return self._teens[value - 10]

    def _under_hundred(self, value: int, gender: str = "n") -> str:
        if value < 20:
            return self._under_twenty(value, gender)
        tens, ones = divmod(value, 10)
        if not ones:
            return self._tens[tens]
        return f"{self._tens[tens]} и {self._under_twenty(ones, gender)}"

    def _under_thousand(self, value: int, gender: str = "n") -> str:
        if value < 100:
            return self._under_hundred(value, gender)
        hundreds, remainder = divmod(value, 100)
        words = self._hundreds[hundreds]
        if not remainder:
            return words
        # Sources join hundreds to low remainders with ``и`` (205, 318, 420),
        # while 536 uses a space before its compound tens-and-units remainder.
        joiner = " и " if remainder < 20 or remainder % 10 == 0 else " "
        return words + joiner + self._under_hundred(remainder, gender)

    @staticmethod
    def _scale_form(value: int, singular: str, plural: str) -> str:
        return singular if value == 1 else plural

    def _spell(self, value: int, gender: str = "n") -> str:
        if value == 0:
            return "нула"
        groups = []
        scales = (
            (1_000_000_000, "милиард", "милиарда", "m"),
            (1_000_000, "милион", "милиона", "m"),
            (1_000, "хиляда", "хиляди", "f"),
        )
        for divisor, singular, plural, scale_gender in scales:
            group, value = divmod(value, divisor)
            if not group:
                continue
            if group == 1 and scale_gender == "f":
                group_text = ""
            elif group == 1:
                group_text = "един"
            else:
                group_text = self._under_thousand(group, scale_gender)
            scale = self._scale_form(group, singular, plural)
            groups.append(" ".join(part for part in (group_text, scale) if part))
        if value:
            tail = self._under_thousand(value, gender)
            groups.append(("и " if value < 20 and groups else "") + tail)
        return " ".join(groups)


class BulgarianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Bulgarian cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired reverse converter for API metadata.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = BulgarianDigitsToWordsNumberNormalizer
    max_value = BulgarianDigitsToWordsNumberNormalizer.max_value
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+")

    _unit_forms = {
        "нула": 0,
        "един": 1,
        "една": 1,
        "едно": 1,
        "два": 2,
        "две": 2,
        "три": 3,
        "четири": 4,
        "пет": 5,
        "шест": 6,
        "седем": 7,
        "осем": 8,
        "девет": 9,
    }
    _unit_by_gender = {
        "m": {"един": 1, "два": 2},
        "f": {"една": 1, "две": 2},
        "n": {"едно": 1, "две": 2},
    }
    # The Sofia University grammar explicitly lists these forms for masculine
    # persons; they are not valid coefficients for thousand/million scales.
    _personal_unit_forms = {
        "двама": 2,
        "трима": 3,
        "четирима": 4,
        "петима": 5,
    }
    _teens = {
        "десет": 10,
        "единадесет": 11,
        "дванадесет": 12,
        "тринадесет": 13,
        "четиринадесет": 14,
        "петнадесет": 15,
        "шестнадесет": 16,
        "седемнадесет": 17,
        "осемнадесет": 18,
        "деветнадесет": 19,
        "единайсет": 11,
        "дванайсет": 12,
        "тринайсет": 13,
        "четиринайсет": 14,
        "петнайсет": 15,
        "шестнайсет": 16,
        "седемнайсет": 17,
        "осемнайсет": 18,
        "деветнайсет": 19,
    }
    _tens = {
        "двадесет": 20,
        "двайсет": 20,
        "тридесет": 30,
        "трийсет": 30,
        "четиридесет": 40,
        "четирийсет": 40,
        "петдесет": 50,
        "шестдесет": 60,
        "шейсет": 60,
        "седемдесет": 70,
        "осемдесет": 80,
        "деветдесет": 90,
    }
    _hundreds = {
        "сто": 100,
        "двеста": 200,
        "триста": 300,
        "четиристотин": 400,
        "петстотин": 500,
        "шестстотин": 600,
        "седемстотин": 700,
        "осемстотин": 800,
        "деветстотин": 900,
    }
    _scales = {
        "хиляда": (1_000, "f", "singular"),
        "хиляди": (1_000, "f", "plural"),
        "милион": (1_000_000, "m", "singular"),
        "милиона": (1_000_000, "m", "plural"),
        "милиард": (1_000_000_000, "m", "singular"),
        "милиарда": (1_000_000_000, "m", "plural"),
    }
    _number_words = (
        set(_unit_forms)
        | set(_teens)
        | set(_tens)
        | set(_hundreds)
        | set(_scales)
        | set(_personal_unit_forms)
        | {"и"}
    )
    _ambiguous_ones = {"един", "една", "едно"}
    _unsupported_number_prefix_words = frozenset({"плюс", "минус"})
    _unsupported_number_context_words = frozenset(
        {
            "плюс",
            "минус",
            "по",
            "без",
            "процент",
            "процента",
            "проценти",
            "процентът",
            "лев",
            "лева",
            "левове",
            "лв",
            "евро",
            "долар",
            "долара",
            "долари",
            "стотинка",
            "стотинки",
            "цяло",
            "цели",
            "точка",
            "запетая",
            "десети",
            "стотни",
            "хилядни",
            "половин",
            "половина",
            "половини",
            "втора",
            "втори",
            "второ",
            "трети",
            "трета",
            "трето",
            "четвърти",
            "четвърта",
            "четвърто",
            "пета",
            "пети",
            "пето",
            "шеста",
            "шести",
            "шесто",
            "седма",
            "седми",
            "седмо",
            "осма",
            "осми",
            "осмо",
            "девета",
            "девети",
            "девето",
            "десета",
            "десети",
            "десето",
            "час",
            "часа",
            "часове",
            "минута",
            "минути",
            "януари",
            "февруари",
            "март",
            "април",
            "май",
            "юни",
            "юли",
            "август",
            "септември",
            "октомври",
            "ноември",
            "декември",
        }
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _unit_value(cls, word: str, gender: str | None) -> int | None:
        if gender is None:
            return cls._unit_forms.get(word)
        if word in cls._unit_by_gender[gender]:
            return cls._unit_by_gender[gender][word]
        if word in cls._unit_forms and cls._unit_forms[word] >= 3:
            return cls._unit_forms[word]
        return 0 if word == "нула" else None

    @classmethod
    def _parse_under_hundred(
        cls,
        words: list[str],
        start: int,
        end: int,
        gender: str | None = None,
    ) -> int | None:
        if start >= end:
            return None
        if end - start == 1:
            word = words[start]
            if gender is None and word in cls._personal_unit_forms:
                return cls._personal_unit_forms[word]
            value = cls._unit_value(word, gender)
            if value is not None:
                return value
            if word in cls._teens:
                return cls._teens[word]
            return cls._tens.get(word)
        if words[start] not in cls._tens:
            return None
        if end - start != 3 or words[start + 1] != "и":
            return None
        unit_start = start + 2
        unit = cls._unit_value(words[unit_start], gender)
        if unit is None or not 1 <= unit <= 9:
            return None
        return cls._tens[words[start]] + unit

    @classmethod
    def _parse_under_thousand(
        cls,
        words: list[str],
        start: int,
        end: int,
        gender: str | None = None,
    ) -> int | None:
        if start >= end:
            return None
        if words[start] not in cls._hundreds:
            return cls._parse_under_hundred(words, start, end, gender)
        hundreds = cls._hundreds[words[start]]
        if start + 1 == end:
            return hundreds
        remainder_start = start + 1
        has_conjunction = words[remainder_start] == "и"
        if has_conjunction:
            remainder_start += 1
        remainder = cls._parse_under_hundred(words, remainder_start, end, gender)
        if remainder is None or remainder == 0:
            return None
        # The grammar's sourced examples use one conjunction across the
        # hundred remainder: ``двеста и пет`` but ``петстотин тридесет и
        # шест``. Do not accept either omission or a duplicated ``и``.
        has_internal_conjunction = "и" in words[remainder_start:end]
        if has_conjunction == has_internal_conjunction:
            return None
        return hundreds + remainder

    @classmethod
    def _scale_form_is_valid(cls, value: int, word: str) -> bool:
        _, _, form = cls._scales[word]
        return (value == 1) == (form == "singular")

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None

        scale_markers = [
            index for index in range(start, end) if words[index] in cls._scales
        ]
        if not scale_markers:
            value = cls._parse_under_thousand(words, start, end)
            if value is None or (
                end - start == 1 and words[start] in cls._ambiguous_ones
            ):
                return None
            return value, end

        total = 0
        cursor = start
        previous_scale = cls.max_value + 1
        for marker in scale_markers:
            scale, gender, _ = cls._scales[words[marker]]
            if scale >= previous_scale:
                return None
            if marker == cursor:
                if scale != 1_000:
                    return None
                coefficient = 1
            else:
                coefficient = cls._parse_under_thousand(words, cursor, marker, gender)
                if coefficient is None or coefficient == 0:
                    return None
            if not cls._scale_form_is_valid(coefficient, words[marker]):
                return None
            total += coefficient * scale
            cursor = marker + 1
            previous_scale = scale

        if cursor < end:
            remainder_start = cursor
            has_conjunction = words[remainder_start] == "и"
            if has_conjunction:
                remainder_start += 1
            remainder = cls._parse_under_thousand(words, remainder_start, end)
            if remainder is None or remainder == 0:
                return None
            if has_conjunction != (remainder < 20):
                return None
            total += remainder
        if total > cls.max_value:
            return None
        return total, end
