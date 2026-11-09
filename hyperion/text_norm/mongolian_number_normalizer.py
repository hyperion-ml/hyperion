"""Modern Khalkha Mongolian cardinal and numeric-expression normalization.

References:
https://www.coelang.tufs.ac.jp/mt/mn/gmod/contents/explanation/022.html
https://www.mongolianlanguage.mn/free-lessons/numbers-in-mongolian
https://preply.com/en/blog/numbers-in-mongolian/
https://mongolian.hi-edus.com/mongolian-vocabulary/numbers
https://www.coelang.tufs.ac.jp/mt/mn/gmod/contents/explanation/081.html
https://dnom.mn/storage/2023/11/09_matematic.pdf
https://mnier.mn/api/media/file/B5_gariin_avlaga_1_550e3a924d.pdf
https://www.ekhlelschool.mn/formulas.php?lang=mn
https://library.huree.edu.mn/data/201021/2023-05-19/An%20Elementary%20Mongolian%20Grammar%20%28%20PDFDrive.com%20%29.pdf
https://www.mongolbank.mn/mn/p/banknotes

Supports cardinals through 1,000,000,000,000, comma decimals through thousandths,
signed numbers, percentages, explicitly marked MNT/₮ amounts, whole-unit CNY
amounts, and scientific notation. Decimal fractions use Mongolian denominator
phrases. Scientific notation is read as the coefficient multiplied by ten to
the signed exponent, without evaluating the power. Ordinals, dates, times,
currency-attached scientific notation, and unsupported precision are preserved.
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


class MongolianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Expand validated modern Mongolian cardinal and numeric expressions.

    Attributes:
        max_value: Largest supported cardinal value, including scale groups.
    """

    max_value = 1_000_000_000_000
    _ones = (
        "тэг",
        "нэг",
        "хоёр",
        "гурав",
        "дөрөв",
        "тав",
        "зургаа",
        "долоо",
        "найм",
        "ес",
    )
    _ones_n = (
        "нэгэн",
        "нэгэн",
        "хоёр",
        "гурван",
        "дөрвөн",
        "таван",
        "зургаан",
        "долоон",
        "найман",
        "есөн",
    )
    _teens = {
        10: "арав",
        11: "арван нэг",
        12: "арван хоёр",
        13: "арван гурав",
        14: "арван дөрөв",
        15: "арван тав",
        16: "арван зургаа",
        17: "арван долоо",
        18: "арван найм",
        19: "арван ес",
    }
    _tens = {
        20: "хорь",
        30: "гуч",
        40: "дөч",
        50: "тавь",
        60: "жар",
        70: "дал",
        80: "ная",
        90: "ер",
    }
    _tens_n = {
        20: "хорин",
        30: "гучин",
        40: "дөчин",
        50: "тавин",
        60: "жаран",
        70: "далан",
        80: "наян",
        90: "ерэн",
    }
    _scales = (
        (1_000_000_000_000, "их наяд"),
        (1_000_000_000, "тэрбум"),
        (1_000_000, "сая"),
        (1_000, "мянга"),
    )
    _NUMBER = r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    _CNY_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>(?i:CNY))\s*(?P<prefix_amount>\p{{Nd}}+)|"
        rf"(?P<suffix_amount>\p{{Nd}}+)\s*(?P<suffix>(?i:CNY)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})"
    )
    _CNY_ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"(?i:CNY)\s*\p{Nd}+(?:\s*[+\-−]\s*\p{Nd}+)+|"
        r"\p{Nd}+(?:\s*[+\-−]\s*\p{Nd}+)*\s*[+\-−]\s*"
        r"(?i:CNY)\s*\p{Nd}+(?:\s*[+\-−]\s*\p{Nd}+)*|"
        r"\p{Nd}+(?:\s*[+\-−]\s*\p{Nd}+)+\s*(?i:CNY))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _RICH_EXPRESSION_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−\p{Sc}\p{Sm}])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix>(?i:MNT)|₮)\s*)?"
        rf"(?P<number>{_NUMBER})(?:,(?P<fraction>\p{{Nd}}+))?"
        r"(?P<between>\s*)(?P<suffix>(?i:MNT)|₮|[%％])?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−\p{Sc}\p{Sm}]|[.,]\p{Nd})"
    )
    _DECIMAL_DENOMINATORS = {1: "аравны", 2: "зууны", 3: "мянганы"}

    @staticmethod
    def _sign_word(sign: str) -> str:
        """Render a signed number with Mongolian positive/negative wording."""
        return {"-": "сөрөг", "−": "сөрөг", "+": "эерэг"}.get(sign, "")

    def __call__(self, text: str) -> str:
        """Expand isolated Western and Mongolian digit strings.

        Args:
            text: Text containing numeric expressions.

        Returns:
            Text with supported cardinal integers written in Cyrillic.
        """
        digit_translation = str.maketrans(
            "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"
        )
        text = text.translate(digit_translation)
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_cny_amounts(text)
        text = self._replace_currency_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._RICH_EXPRESSION_PATTERN.sub(self._replace_rich_expression, text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace_digits,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _parse_number(cls, token: str) -> tuple[int, str] | None:
        """Parse a comma decimal and optional triplet-space grouping."""
        integer, comma, fraction = token.partition(",")
        separators = {char for char in integer if char in " \u00a0\u202f"}
        if len(separators) > 1:
            return None
        if separators:
            separator = next(iter(separators))
            groups = integer.split(separator)
            if not 1 <= len(groups[0]) <= 3 or any(
                len(group) != 3 for group in groups[1:]
            ):
                return None
            integer = "".join(groups)
        try:
            integer_digits = "".join(str(unicodedata.decimal(char)) for char in integer)
            fraction_digits = (
                "".join(str(unicodedata.decimal(char)) for char in fraction)
                if comma
                else ""
            )
            if not integer_digits or (
                len(integer_digits) > 1 and integer_digits.startswith("0")
            ):
                return None
            value = int(integer_digits)
        except (ValueError, TypeError):
            return None
        if value > cls.max_value or len(fraction_digits) > 3:
            return None
        return value, fraction_digits

    @classmethod
    def _parse_rich_expression(
        cls, token: str
    ) -> tuple[str, int, str, bool, bool] | None:
        match = cls._RICH_EXPRESSION_PATTERN.fullmatch(token)
        if match is None or (match.group("prefix") and match.group("suffix")):
            return None
        number = match.group("number")
        if match.group("fraction") is not None:
            number += "," + match.group("fraction")
        parsed = cls._parse_number(number)
        if parsed is None:
            return None
        value, fraction = parsed
        suffix = match.group("suffix") or ""
        is_percent = suffix in {"%", "％"}
        is_currency = bool(match.group("prefix") or suffix and not is_percent)
        if is_currency and len(fraction) > 2:
            return None
        return match.group("sign"), value, fraction, is_currency, is_percent

    @classmethod
    def _is_supported_expression(cls, token: str) -> bool:
        return (
            cls._parse_rich_expression(token) is not None
            or cls._is_supported_cny_amount(token)
            or cls._parse_scientific(token) is not None
        )

    @classmethod
    def _is_supported_cny_amount(cls, token: str) -> bool:
        """Validate a complete integer amount marked with the CNY code."""
        match = cls._CNY_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        digits = "".join(
            str(unicodedata.decimal(char))
            for char in (match.group("prefix_amount") or match.group("suffix_amount"))
        )
        if len(digits) > 1 and digits.startswith("0"):
            return False
        value = int(digits)
        sign = match.group("sign") or ""
        return value <= cls.max_value and not (value == 0 and sign in {"-", "−"})

    @classmethod
    def _parse_scientific(cls, token: str) -> tuple[str, str, str, str, str] | None:
        """Parse scientific notation using either common mantissa decimal mark."""
        for separator in (".", ","):
            parts = BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=separator, max_value=cls.max_value
            )
            if parts is not None:
                return parts
        return None

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render a power-of-ten expression without evaluating its exponent.

        Mongolian mathematics materials describe multiplication by a power of
        ten with an integer exponent. This is a deterministic spoken
        normalization convention using that terminology.
        """
        original = match.group()
        parts = self._parse_scientific(original)
        if parts is None:
            return original
        sign, integer, fraction, exponent_sign, exponent_digits = parts
        value = int(integer)
        coefficient = (
            self._spell_decimal(value, fraction, percent=False)
            if fraction
            else self._spell(value)
        )
        if not coefficient:
            return original
        sign_word = self._sign_word(sign)
        if sign_word:
            coefficient = sign_word + " " + coefficient

        exponent = self._spell(int(exponent_digits))
        sign_word = self._sign_word(exponent_sign)
        if sign_word:
            exponent = sign_word + " " + exponent
        return f"{coefficient} үржих аравын {exponent} зэрэг"

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Protect unsupported numeric forms while allowing sourced forms."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=MongolianDigitsToWordsNumberNormalizer._is_supported_expression,
            additional_pattern=regex.compile(
                rf"(?:{MongolianDigitsToWordsNumberNormalizer._CNY_AMOUNT_PATTERN.pattern}|"
                rf"{MongolianDigitsToWordsNumberNormalizer._CNY_ARITHMETIC_PATTERN.pattern})",
                flags=(
                    MongolianDigitsToWordsNumberNormalizer._CNY_AMOUNT_PATTERN.flags
                    | MongolianDigitsToWordsNumberNormalizer._CNY_ARITHMETIC_PATTERN.flags
                ),
            ),
        )

    def _spell_before_noun(self, value: int) -> str:
        """Render a cardinal in the connective stem before a counted noun."""
        words = self._spell(value).split()
        if value in {0, 1, 2}:
            return " ".join(words)
        last = words[-1]
        if last == "арав":
            words[-1] = "арван"
        elif last in {form: key for key, form in self._tens.items()}:
            words[-1] = {form: self._tens_n[key] for key, form in self._tens.items()}[
                last
            ]
        elif last == "зуу":
            words[-1] = "зуун"
        elif last == "мянга":
            words[-1] = "мянган"
        else:
            for index in range(3, len(self._ones)):
                if last == self._ones[index]:
                    words[-1] = self._ones_n[index]
                    break
        return " ".join(words)

    def _spell_decimal(self, value: int, fraction: str, *, percent: bool) -> str:
        denominator = self._DECIMAL_DENOMINATORS.get(len(fraction))
        if denominator is None:
            return ""
        fractional_value = int(fraction)
        if value:
            whole = self._spell_before_noun(value)
            phrase = f"{whole} бүхэл {denominator}"
        else:
            # TUFS gives ``ноль, аравны тав`` for 0.5 and notes that both
            # ``тэг`` and ``ноль`` are used for zero. Keep its decimal reading.
            phrase = f"ноль {denominator}"
        fractional_words = (
            self._spell_before_noun(fractional_value)
            if percent
            else self._spell(fractional_value)
        )
        phrase += " " + fractional_words
        return phrase + (" хувь" if percent else "")

    def _replace_currency_amounts(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_rich_expression(match.group())
            if parsed is None:
                return match.group()
            sign, value, fraction, is_currency, _ = parsed
            if not is_currency:
                return match.group()
            words = self._spell_before_noun(value) + " төгрөг"
            if fraction:
                minor = int(fraction.ljust(2, "0"))
                words += " " + self._spell_before_noun(minor) + " мөнгө"
            if sign in {"-", "−"}:
                words = "сөрөг " + words
            elif sign == "+":
                words = "эерэг " + words
            if match.group("suffix") is None:
                words += match.group("between")
            return words

        return self._RICH_EXPRESSION_PATTERN.sub(replace, text)

    def _replace_cny_amounts(self, text: str) -> str:
        """Render explicit whole-unit CNY amounts with the Mongolian currency name."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            digits = "".join(str(unicodedata.decimal(char)) for char in amount)
            if (len(digits) > 1 and digits.startswith("0")) or int(
                digits
            ) > self.max_value:
                return match.group()
            sign = match.group("sign") or ""
            if sign in {"-", "−"} and int(digits) == 0:
                return match.group()
            words = f"{self._spell_before_noun(int(digits))} Хятадын юань"
            if sign in {"-", "−"}:
                return "сөрөг " + words
            if sign == "+":
                return "эерэг " + words
            return words

        return self._CNY_AMOUNT_PATTERN.sub(replace, text)

    def _replace_rich_expression(self, match: regex.Match[str]) -> str:
        original = match.group()
        parsed = self._parse_rich_expression(original)
        if parsed is None:
            return original
        sign, value, fraction, is_currency, is_percent = parsed
        if is_currency:
            return original
        grouped = any(char in match.group("number") for char in " \u00a0\u202f")
        if not sign and not fraction and not is_percent and not grouped:
            return original
        if fraction:
            words = self._spell_decimal(value, fraction, percent=is_percent)
            if not words:
                return original
        elif is_percent:
            words = self._spell_before_noun(value) + " хувь"
        else:
            words = self._spell(value)
        if sign in {"-", "−"}:
            words = "сөрөг " + words
        elif sign == "+":
            words = "эерэг " + words
        if match.group("suffix") is None:
            words += match.group("between")
        return words

    def _replace_digits(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._ones[value]
        if value < 20:
            return self._teens[value]
        tens = value // 10 * 10
        remainder = value % 10
        if not remainder:
            return self._tens[tens]
        return f"{self._tens_n[tens]} {self._ones[remainder]}"

    def _under_thousand(self, value: int, followed_by_number: bool = False) -> str:
        if value < 100:
            return self._under_hundred(value)
        hundreds, remainder = divmod(value, 100)
        if hundreds == 1:
            prefix = "зуу" if remainder == 0 and not followed_by_number else "зуун"
        else:
            suffix = "зуу" if remainder == 0 and not followed_by_number else "зуун"
            prefix = f"{self._ones_n[hundreds]} {suffix}"
        if not remainder:
            return prefix
        return f"{prefix} {self._under_hundred(remainder)}"

    def _before_scale(self, value: int) -> str:
        """Use connective stems when a number group modifies a scale word."""
        if value < 100:
            if value < 10:
                return self._ones_n[value]
            if value < 20:
                return "арван" if value == 10 else f"арван {self._ones_n[value - 10]}"
            tens = value // 10 * 10
            remainder = value % 10
            if remainder:
                return f"{self._tens_n[tens]} {self._ones_n[remainder]}"
            return self._tens_n[tens]
        hundreds, remainder = divmod(value, 100)
        if hundreds == 1:
            prefix = "зуун"
        else:
            prefix = f"{self._ones_n[hundreds]} зуун"
        return f"{prefix} {self._before_scale(remainder)}" if remainder else prefix

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._ones[0]
        parts = []
        for scale, scale_word in self._scales:
            group, value = divmod(value, scale)
            if not group:
                continue
            if scale == 1_000 and group == 1:
                parts.append("мянга")
            else:
                group_words = "нэг" if group == 1 else self._before_scale(group)
                parts.append(f"{group_words} {scale_word}")
        if value:
            parts.append(self._under_thousand(value, followed_by_number=bool(parts)))
        return " ".join(parts)


class MongolianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse modern Khalkha Mongolian cardinal phrases into digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        digits_to_words_normalizer: Paired renderer retained for API compatibility.
        max_value: Largest value supported by the independently described scales.
    """

    digits_to_words_normalizer_class = MongolianDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["ноль", "тэг"])
    max_value = 1_000_000_000_000
    _unsupported_number_context_words = frozenset(
        {"он", "оны", "онд", "оныг", "оноос", "оноор"}
    )

    # Both citation forms and the connective stems used inside compounds are
    # listed in the TUFS grammar. These tables are parser-owned; no forms are
    # generated by calling the reverse normalizer.
    _UNITS = {
        "тэг": 0,
        "ноль": 0,
        "нэг": 1,
        "нэгэн": 1,
        "хоёр": 2,
        "гурав": 3,
        "гурван": 3,
        "дөрөв": 4,
        "дөрвөн": 4,
        "тав": 5,
        "таван": 5,
        "зургаа": 6,
        "зургаан": 6,
        "долоо": 7,
        "долоон": 7,
        "найм": 8,
        "найман": 8,
        "ес": 9,
        "есөн": 9,
    }
    _TENS = {
        "арав": 10,
        "арван": 10,
        "хорь": 20,
        "хорин": 20,
        "гуч": 30,
        "гучин": 30,
        "дөч": 40,
        "дөчин": 40,
        "тавь": 50,
        "тавин": 50,
        "жар": 60,
        "жаран": 60,
        "дал": 70,
        "далан": 70,
        "ная": 80,
        "наян": 80,
        "ер": 90,
        "ерэн": 90,
    }
    _SCALES = {
        "мянга": 1_000,
        "сая": 1_000_000,
        "тэрбум": 1_000_000_000,
    }
    _NUMBER_WORDS = (
        set(_UNITS)
        | set(_TENS)
        | set(_SCALES)
        | {
            "зуу",
            "зуун",
            "их",
            "наяд",
            "триллион",
        }
    )

    def __init__(self) -> None:
        """Retain the paired renderer attribute provided by the old API."""
        self.digits_to_words_normalizer = self.digits_to_words_normalizer_class()

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        # A bare ``нэг`` is a frequent determiner (“a/one”). It is numeric
        # when it participates in a larger cardinal phrase. The same policy
        # applies to the connective stem ``нэгэн``.
        if words[start] in {"нэг", "нэгэн"}:
            return start + 1 < len(words) and cls._is_number_word(words[start + 1])
        return True

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word in cls._TENS:
            value = cls._TENS[word]
            if word in {
                "арван",
                "хорин",
                "гучин",
                "дөчин",
                "тавин",
                "жаран",
                "далан",
                "наян",
                "ерэн",
            }:
                if start + 1 < len(words) and words[start + 1] in cls._UNITS:
                    unit = cls._UNITS[words[start + 1]]
                    if 1 <= unit <= 9:
                        return value + unit, start + 2
            return value, start + 1
        if word in cls._UNITS:
            return cls._UNITS[word], start + 1
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] in {"зуу", "зуун"}:
            hundreds, index = 1, start + 1
        elif start + 1 < len(words) and words[start + 1] in {"зуу", "зуун"}:
            coefficient = cls._UNITS.get(words[start])
            if coefficient is None or not 1 <= coefficient <= 9:
                return None
            hundreds, index = coefficient, start + 2
        else:
            return cls._parse_under_hundred(words, start)

        remainder = cls._parse_under_hundred(words, index)
        if remainder is None:
            return hundreds * 100, index
        value, end = remainder
        if value == 0:
            return None
        return hundreds * 100 + value, end

    @classmethod
    def _scale_at(cls, words: list[str], start: int) -> tuple[int, int] | None:
        if start < len(words) and words[start] in cls._SCALES:
            return cls._SCALES[words[start]], start + 1
        # ``их наяд`` is the reverse renderer's named trillion form; retain it
        # as an exact supported scale while other trillion compositions stay
        # outside this parser's independently validated range.
        if words[start : start + 2] == ["их", "наяд"]:
            return 1_000_000_000_000, start + 2
        if start < len(words) and words[start] == "триллион":
            return 1_000_000_000_000, start + 1
        return None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words) or not cls._is_number_word(words[start]):
            return None

        index = start
        total = 0
        previous_scale = cls.max_value + 1
        consumed_scale = False
        while index < len(words):
            # Exact scale names can stand alone, and Mongolian commonly omits
            # “one” before a leading thousand/million/billion.
            scale_match = cls._scale_at(words, index)
            if scale_match is not None:
                scale, scale_end = scale_match
                if scale >= previous_scale:
                    return None
                total += scale
                previous_scale = scale
                index = scale_end
                consumed_scale = True
                continue

            group = cls._parse_under_thousand(words, index)
            if group is None:
                break
            group_value, group_end = group
            following_scale = cls._scale_at(words, group_end)
            if following_scale is None:
                if consumed_scale:
                    total += group_value
                    index = group_end
                elif index == start:
                    return group_value, group_end
                else:
                    return None
                break

            scale, scale_end = following_scale
            if scale >= previous_scale or group_value == 0:
                return None
            total += group_value * scale
            previous_scale = scale
            index = scale_end
            consumed_scale = True

        if not consumed_scale:
            return None
        if index < len(words):
            remainder = cls._parse_under_thousand(words, index)
            if remainder is not None:
                group_value, index = remainder
                total += group_value
        if total > cls.max_value:
            return None
        return total, index
