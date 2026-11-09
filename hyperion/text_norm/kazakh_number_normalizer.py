"""Kazakh numeric expressions in the standard Cyrillic script.

References:
https://www.omniglot.com/language/numbers/kazakh.htm
https://api.qazcorpus.kz/learner/
https://tili.softmaker.kz/en/san-esimder-numerals-en/cardinal-numeral-eseptik-san-esim-of-the-kazakh-language.html
https://tilqural.kz/assets/books/cb629afb50c5776e46abd6f854b9056f.pdf
https://old.adilet.zan.kz/eng/docs/Z950002155_
https://nationalbank.kz/kz/news/banknoty/6781
https://unicode.org/cldr/charts/49/summary/kk.html
https://lex.uz/en/acts/-292069
https://clil.kz/courses/physx/lesson/electric-fields/

Supports cardinal integers through 999,999,999,999, comma decimals with one to
three fractional places, negative values, percentages, explicitly marked KZT
amounts with up to two tiyn digits, explicitly marked UZS amounts with up to
two tiyin digits, and whole-unit CNY amounts. The canonical decimal style uses
``бүтін`` and the sourced tenths/hundredths/thousandths denominator forms.
Scientific notation with a signed exponent from 0 through 99 is read using
``көбейтілген онның ... дәрежесі``; its exponent uses a Kazakh ordinal.
Arabic-digit numbers are converted to standalone nominative forms; case
suffixes are not inferred. Unsupported forms are preserved.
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


class KazakhDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Kazakh cardinal integer tokens.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _GROUPED_INTEGER = r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    _RICH_NUMBER_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        (",",), (" ", "\u00a0", "\u202f")
    )
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[+\-−]?\p{Nd}+"
        r"(?:,\p{Nd}+)?(?:\s*[%％])?"
        r"(?:\s*[+*/×÷]\s*[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:\s*[%％])?|\s+[\-−]\s+[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:\s*[%％])?|[\-−](?=\p{Nd})\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:\s*[%％])?)+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>₸|KZT)\s*(?P<prefix_sign>[+\-−]?)"
        rf"(?P<prefix_amount>{_GROUPED_INTEGER}(?:,\p{{Nd}}{{1,2}})?)|"
        rf"(?P<cny_prefix>CNY)\s*(?P<cny_prefix_sign>[+\-−]?)"
        rf"(?P<cny_prefix_amount>{_GROUPED_INTEGER})|"
        rf"(?P<uzs_prefix>UZS)\s*(?P<uzs_prefix_sign>[+\-−]?)"
        rf"(?P<uzs_prefix_amount>{_GROUPED_INTEGER}(?:,\p{{Nd}}{{1,2}})?)|"
        rf"(?P<suffix_amount>{_GROUPED_INTEGER}(?:,\p{{Nd}}{{1,2}})?)"
        r"\s*(?P<suffix>KZT|₸)|"
        rf"(?P<cny_suffix_amount>{_GROUPED_INTEGER})\s*(?P<cny_suffix>CNY)|"
        rf"(?P<uzs_suffix_amount>{_GROUPED_INTEGER}(?:,\p{{Nd}}{{1,2}})?)"
        r"\s*(?P<uzs_suffix>UZS))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|,\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"(?:₸|KZT)\s*[+\-−]?\s*{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?|"
        rf"{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?\s*(?:KZT|₸)|"
        rf"CNY\s*[+\-−]?\s*{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?|"
        rf"{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?\s*CNY|"
        rf"UZS\s*[+\-−]?\s*{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?|"
        rf"{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?\s*UZS)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ones = ("нөл", "бір", "екі", "үш", "төрт", "бес", "алты", "жеті", "сегіз", "тоғыз")
    _tens = (
        "",
        "он",
        "жиырма",
        "отыз",
        "қырық",
        "елу",
        "алпыс",
        "жетпіс",
        "сексен",
        "тоқсан",
    )
    _scales = (
        (1_000_000_000, "миллиард"),
        (1_000_000, "миллион"),
        (1_000, "мың"),
    )
    _ORDINAL_FINAL_FORMS = {
        "нөл": "нөлінші",
        "бір": "бірінші",
        "екі": "екінші",
        "үш": "үшінші",
        "төрт": "төртінші",
        "бес": "бесінші",
        "алты": "алтыншы",
        "жеті": "жетінші",
        "сегіз": "сегізінші",
        "тоғыз": "тоғызыншы",
        "он": "оныншы",
        "жиырма": "жиырмасыншы",
        "отыз": "отызыншы",
        "қырық": "қырқыншы",
        "елу": "елуінші",
        "алпыс": "алпысыншы",
        "жетпіс": "жетпісінші",
        "сексен": "сексенінші",
        "тоқсан": "тоқсаныншы",
        "жүз": "жүзінші",
        "мың": "мыңыншы",
        "миллион": "миллионыншы",
        "миллиард": "миллиардыншы",
    }
    _ORDINAL_NUMERAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+−])"
        r"(?P<number>\p{Nd}+)-(?P<suffix>ыншы|інші|ншы|нші|шы|ші)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+−]\p{Nd})",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Convert sourced Kazakh numbers, percentages, and marked currencies.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported numeric expressions spelled in Kazakh.
        """
        text = self._replace_ordinal_numerals(text)
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_currency_amounts(text)
        text = self._RICH_NUMBER_PATTERN.sub(self._replace_rich_number, text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Preserve numeric syntax that has no validated Kazakh reading."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_rich_number,
            additional_pattern=regex.compile(
                rf"(?:{cls._CURRENCY_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._ARITHMETIC_PATTERN.pattern})",
                flags=cls._CURRENCY_CANDIDATE_PATTERN.flags
                | cls._ARITHMETIC_PATTERN.flags,
            ),
        )

    @classmethod
    def _is_supported_rich_number(cls, token: str) -> bool:
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, _, _, _, exponent = scientific
            return int(exponent) <= 99
        currency = cls._CURRENCY_PATTERN.fullmatch(token)
        if currency is not None:
            return cls._is_supported_currency(currency)
        match = cls._RICH_NUMBER_PATTERN.fullmatch(token)
        if match is None or match.group("sign") == "+":
            return False
        integer = regex.sub(r"[ \u00a0\u202f]", "", match.group("integer"))
        if len(integer) > 1 and integer.startswith("0"):
            return False
        try:
            if cls._integer_value(integer) > cls.max_value:
                return False
        except ValueError:
            return False
        fraction = match.group("fraction")
        return fraction is None or len(fraction) <= 3

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse comma- or point-decimal scientific notation exactly."""
        for separator in (",", "."):
            components = BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=separator, max_value=cls.max_value
            )
            if components is not None:
                return components
        return None

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render validated notation with the sourced Kazakh power phrase."""
        token = match.group()
        components = self._scientific_components(token)
        if components is None:
            return token
        sign, integer, fraction, exponent_sign, exponent_digits = components
        exponent = int(exponent_digits)
        if exponent > 99 or (len(integer) > 1 and integer.startswith("0")):
            return token

        words = self._spell(int(integer))
        if fraction:
            fractional_words = " ".join(self._spell(int(digit)) for digit in fraction)
            words += f" бүтін {fractional_words}"
        if sign in {"-", "−"}:
            words = f"минус {words}"
        elif sign == "+":
            words = f"плюс {words}"

        exponent_words = self._spell(exponent)
        ordinal_words = self._ordinal_words(exponent, allow_zero=True)
        if ordinal_words is None:
            return token
        exponent_words = ordinal_words
        if exponent_sign in {"-", "−"}:
            exponent_words = f"минус {exponent_words}"
        elif exponent_sign == "+":
            exponent_words = f"плюс {exponent_words}"
        return f"{words} көбейтілген онның {exponent_words} дәрежесі"

    @staticmethod
    def _integer_value(digits: str) -> int:
        return int("".join(str(unicodedata.decimal(char)) for char in digits))

    def _replace_currency_amounts(self, text: str) -> str:
        """Render explicitly identified KZT and whole-unit CNY amounts."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_currency(match):
                return match.group()
            cny_amount = match.group("cny_prefix_amount") or match.group(
                "cny_suffix_amount"
            )
            if cny_amount is not None:
                if not self._is_supported_cny(match, cny_amount):
                    return match.group()
                integer = self._integer_value(
                    regex.sub(r"[ \u00a0\u202f]", "", cny_amount)
                )
                words = f"{self._spell(integer)} қытай юані"
                sign = match.group("sign") or match.group("cny_prefix_sign") or ""
                return self._apply_currency_sign(words, sign)

            uzs_amount = match.group("uzs_prefix_amount") or match.group(
                "uzs_suffix_amount"
            )
            if uzs_amount is not None:
                if not self._is_supported_uzs(match, uzs_amount):
                    return match.group()
                integer_text, comma, fraction = uzs_amount.partition(",")
                integer = self._integer_value(
                    regex.sub(r"[ \u00a0\u202f]", "", integer_text)
                )
                words = f"{self._spell(integer)} өзбекстан сомы"
                if comma:
                    tiyin = self._integer_value(fraction.ljust(2, "0"))
                    if tiyin:
                        words += f" {self._spell(tiyin)} тиын"
                sign = match.group("sign") or match.group("uzs_prefix_sign") or ""
                return self._apply_currency_sign(words, sign)

            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer_text, comma, fraction = amount.partition(",")
            integer = self._integer_value(
                regex.sub(r"[ \u00a0\u202f]", "", integer_text)
            )
            words = f"{self._spell(integer)} теңге"
            if comma:
                tiyn = self._integer_value(fraction.ljust(2, "0"))
                if tiyn:
                    words += f" {self._spell(tiyn)} тиын"
            sign = match.group("sign") or match.group("prefix_sign") or ""
            return self._apply_currency_sign(words, sign)

        return self._CURRENCY_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_currency(cls, match: regex.Match[str]) -> bool:
        cny_amount = match.group("cny_prefix_amount") or match.group(
            "cny_suffix_amount"
        )
        if cny_amount is not None:
            return cls._is_supported_cny(match, cny_amount)
        uzs_amount = match.group("uzs_prefix_amount") or match.group(
            "uzs_suffix_amount"
        )
        if uzs_amount is not None:
            return cls._is_supported_uzs(match, uzs_amount)
        sign = match.group("sign") or ""
        prefix_sign = match.group("prefix_sign") or ""
        if sign and prefix_sign:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        integer_text, _, fraction = amount.partition(",")
        groups = regex.split(r"[ \u00a0\u202f]", integer_text)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        try:
            integer_digits = "".join(groups)
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return False
            return (
                cls._integer_value(integer_digits) <= cls.max_value
                and len(fraction) <= 2
            )
        except ValueError:
            return False

    @classmethod
    def _is_supported_cny(cls, match: regex.Match[str], amount: str) -> bool:
        sign = match.group("sign") or ""
        prefix_sign = match.group("cny_prefix_sign") or ""
        groups = regex.split(r"[ \u00a0\u202f]", amount)
        if sign and prefix_sign:
            return False
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        digits = "".join(groups)
        if len(digits) > 1 and digits.startswith("0"):
            return False
        try:
            return cls._integer_value(digits) <= cls.max_value
        except ValueError:
            return False

    @classmethod
    def _is_supported_uzs(cls, match: regex.Match[str], amount: str) -> bool:
        """Validate an explicitly identified Uzbek sum amount."""
        sign = match.group("sign") or ""
        prefix_sign = match.group("uzs_prefix_sign") or ""
        if sign and prefix_sign:
            return False
        integer_text, _, fraction = amount.partition(",")
        groups = regex.split(r"[ \u00a0\u202f]", integer_text)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        digits = "".join(groups)
        if len(digits) > 1 and digits.startswith("0"):
            return False
        try:
            return cls._integer_value(digits) <= cls.max_value and len(fraction) <= 2
        except ValueError:
            return False

    @staticmethod
    def _apply_currency_sign(words: str, sign: str) -> str:
        """Apply the standard Kazakh unary sign wording to a currency phrase."""
        if sign in {"-", "−"}:
            return f"теріс {words}"
        if sign == "+":
            return f"плюс {words}"
        return words

    def _replace_rich_number(self, match: regex.Match[str]) -> str:
        token = match.group()
        if not self._is_supported_rich_number(token):
            return token
        integer = self._integer_value(
            regex.sub(r"[ \u00a0\u202f]", "", match.group("integer"))
        )
        words = self._spell(integer)
        fraction = match.group("fraction")
        if fraction is not None:
            digits = "".join(str(unicodedata.decimal(char)) for char in fraction)
            denominator = {1: "оннан", 2: "жүзден", 3: "мыңнан"}[len(digits)]
            numerator = self._spell(self._integer_value(digits))
            words = f"{words} бүтін {denominator} {numerator}"
        if match.group("percent"):
            words += " пайыз"
        if match.group("sign") in {"-", "−"}:
            words = f"теріс {words}"
        return words

    def _ordinal_words(self, value: int, *, allow_zero: bool = False) -> str | None:
        """Build a sourced ordinal by suffixing the final cardinal component."""
        if value < 0 or (value == 0 and not allow_zero) or value > self.max_value:
            return None
        cardinal = self._spell(value)
        final_word = cardinal.rsplit(" ", 1)[-1]
        ordinal = self._ORDINAL_FINAL_FORMS.get(final_word)
        if ordinal is None:
            return None
        return cardinal[: -len(final_word)] + ordinal

    def _replace_ordinal_numerals(self, text: str) -> str:
        """Expand Arabic-digit ordinals written with a hyphenated suffix."""

        def replace(match: regex.Match[str]) -> str:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("number")
            )
            if len(digits) > 1 and digits.startswith("0"):
                return match.group()
            try:
                words = self._ordinal_words(int(digits))
            except ValueError:
                return match.group()
            return words if words is not None else match.group()

        return self._ORDINAL_NUMERAL_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        words = []
        if hundreds:
            if hundreds > 1:
                words.append(self._ones[hundreds])
            words.append("жүз")
        tens, ones = divmod(remainder, 10)
        if tens:
            words.append(self._tens[tens])
        if ones:
            words.append(self._ones[ones])
        return " ".join(words)

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._ones[0]
        words = []
        for scale, name in self._scales:
            group, value = divmod(value, scale)
            if group:
                if group > 1:
                    words.append(self._under_thousand(group))
                words.append(name)
        if value:
            words.append(self._under_thousand(value))
        return " ".join(words)


class KazakhWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse standard Kazakh cardinal expressions into digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        digits_to_words_normalizer: Paired renderer retained for API compatibility.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = KazakhDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["нөл"])
    max_value = KazakhDigitsToWordsNumberNormalizer.max_value
    _UNITS = {
        "нөл": 0,
        "бір": 1,
        "екі": 2,
        "үш": 3,
        "төрт": 4,
        "бес": 5,
        "алты": 6,
        "жеті": 7,
        "сегіз": 8,
        "тоғыз": 9,
    }
    _TENS = {
        "он": 10,
        "жиырма": 20,
        "отыз": 30,
        "қырық": 40,
        "елу": 50,
        "алпыс": 60,
        "жетпіс": 70,
        "сексен": 80,
        "тоқсан": 90,
    }
    _SCALES = {"мың": 1_000, "миллион": 1_000_000, "миллиард": 1_000_000_000}
    _NUMBER_WORDS = set(_UNITS) | set(_TENS) | set(_SCALES) | {"жүз"}
    _ORDINAL_SUFFIXES = ("сыншы", "сінші", "ыншы", "інші", "ншы", "нші")

    def __init__(self) -> None:
        """Retain the paired renderer attribute provided by the old API."""
        self.digits_to_words_normalizer = self.digits_to_words_normalizer_class()

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        # ``бір`` is also an indefinite determiner, and ``жүз`` means both
        # “hundred” and “face”. Convert them only within larger numerals.
        if words[start] in {"бір", "жүз"}:
            return start + 1 < len(words) and cls._is_number_word(words[start + 1])
        return True

    @classmethod
    def _is_ordinal_word(cls, word: str) -> bool:
        """Recognize sourced ordinal suffixes on a cardinal number word."""
        return any(
            word.endswith(suffix) and word[: -len(suffix)] in cls._NUMBER_WORDS
            for suffix in cls._ORDINAL_SUFFIXES
        )

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        # Kazakh forms multiword ordinals by suffixing the final cardinal
        # element (e.g. ``он бесінші`` and ``үш мың ... сегізінші``). Keep an
        # otherwise parseable cardinal prefix intact when that suffix follows.
        return not (
            (previous is not None and cls._is_ordinal_word(previous))
            or (following is not None and cls._is_ordinal_word(following))
        )

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word in cls._TENS:
            value = cls._TENS[word]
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
        if words[start] == "жүз":
            hundreds, index = 1, start + 1
        elif (
            start + 1 < len(words)
            and words[start] in cls._UNITS
            and 1 <= cls._UNITS[words[start]] <= 9
            and words[start + 1] == "жүз"
        ):
            hundreds, index = cls._UNITS[words[start]], start + 2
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
            if words[index] in cls._SCALES:
                scale = cls._SCALES[words[index]]
                # A bare scale can stand for one scale unit by itself, but
                # adjacent scale words need an explicit coefficient. Without
                # this check they are incorrectly added (e.g. ``миллиард
                # миллион`` becomes 1,001,000,000).
                if consumed_scale or scale >= previous_scale:
                    return None
                total += scale
                previous_scale = scale
                index += 1
                consumed_scale = True
                continue

            group = cls._parse_under_thousand(words, index)
            if group is None:
                break
            group_value, group_end = group
            if group_end < len(words) and words[group_end] in cls._SCALES:
                scale = cls._SCALES[words[group_end]]
                if scale >= previous_scale or group_value == 0:
                    return None
                total += group_value * scale
                previous_scale = scale
                index = group_end + 1
                consumed_scale = True
                continue

            if consumed_scale:
                total += group_value
                index = group_end
            elif index == start:
                return group_value, group_end
            else:
                return None
            break

        if not consumed_scale or total > cls.max_value:
            return None
        if index < len(words):
            remainder = cls._parse_under_thousand(words, index)
            if remainder is not None:
                group_value, index = remainder
                total += group_value
        if total > cls.max_value:
            return None
        return total, index
