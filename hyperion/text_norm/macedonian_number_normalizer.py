"""Macedonian cardinal integer normalization.

The masculine standalone forms and scale-word inflection follow the
Macedonian course grammar and independent Macedonian orthography references.
The explicit MKD renderer uses the Government of North Macedonia's
Macedonian language corpus for ``денар``/``денари`` and National Bank
documentation for the denar and its 100-to-1 deni subdivision. The signed
positive form follows Macedonian school mathematics examples reading ``+`` as
``плус``.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class MacedonianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Macedonian cardinal, decimal, sign, and percent forms.

    Attributes:
        max_value: Largest supported value (999,999,999,999).
    """

    max_value = 999_999_999_999
    _MKD_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)(?:"
        r"(?P<prefix>MKD|ден\.?)[ \u00a0\u202f]*"
        r"(?P<prefix_sign>[+\-−]?)[ \u00a0\u202f]*(?P<prefix_amount>"
        r"(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)(?:,\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)[ \u00a0\u202f]*(?P<suffix>MKD|ден\.?))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _MKD_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)(?:"
        r"(?:MKD|ден\.?)\s*[+\-−]?\s*\d+"
        r"(?:(?:[.,:/−-]|[ \u00a0\u202f])\d+)*|"
        r"\d+(?:(?:[.,:/−-]|[ \u00a0\u202f])\d+)*\s*(?:MKD|ден\.?))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _small = (
        "нула",
        "еден",
        "два",
        "три",
        "четири",
        "пет",
        "шест",
        "седум",
        "осум",
        "девет",
        "десет",
        "единаесет",
        "дванаесет",
        "тринаесет",
        "четиринаесет",
        "петнаесет",
        "шеснаесет",
        "седумнаесет",
        "осумнаесет",
        "деветнаесет",
    )
    _tens = {
        2: "дваесет",
        3: "триесет",
        4: "четириесет",
        5: "педесет",
        6: "шеесет",
        7: "седумдесет",
        8: "осумдесет",
        9: "деведесет",
    }
    _hundreds = {
        1: "сто",
        2: "двесте",
        3: "триста",
        4: "четиристотини",
        5: "петстотини",
        6: "шестотини",
        7: "седумстотини",
        8: "осумстотини",
        9: "деветстотини",
    }
    _scales = (
        (1_000_000_000, "милијарда", "милијарди", "fem"),
        (1_000_000, "милион", "милиони", "masc"),
        (1_000, "илјада", "илјади", "fem"),
    )
    _scientific_exponent_ordinals = (
        "нулти",
        "прв",
        "втор",
        "трет",
        "четврти",
        "петти",
        "шести",
        "седми",
        "осми",
        "деветти",
        "десетти",
        "единаесетти",
        "дванаесетти",
        "тринаесетти",
        "четиринаесетти",
        "петнаесетти",
        "шеснаесетти",
        "седумнаесетти",
        "осумнаесетти",
        "деветнаесетти",
        "дваесетти",
    )

    def __call__(self, text: str) -> str:
        """Expand supported Macedonian cardinal and decimal expressions.

        Args:
            text: Text containing ASCII integer tokens.

        Returns:
            Text with supported values written in Macedonian.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._MKD_CANDIDATE_PATTERN,
        )
        text = self._replace_mkd_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="запирка",
            negative_word="минус",
            percent_words=self._percent_suffix,
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate one complete supported Macedonian numeric expression."""
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, exponent_digits = scientific
            return not (
                len(integer_digits) > 1 and integer_digits.startswith("0")
            ) and int(exponent_digits) < len(cls._scientific_exponent_ordinals)
        return cls._is_supported_mkd_amount(
            token
        ) or BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse comma-decimal scientific literals without evaluating them.

        Period decimals are accepted as machine notation except when three
        digits after the period make the mantissa ambiguous with Macedonian
        triplet grouping.
        """
        if regex.search(r"\p{Nd}\.\p{Nd}{3}[eE]", token):
            return None
        for separator in (",", "."):
            parts = BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=separator, max_value=cls.max_value
            )
            if parts is not None:
                return parts
        return None

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Read scientific notation compositionally in Macedonian.

        The spoken phrase is a deterministic scoring convention assembled
        from Macedonian notation and power terminology; the exponent is not
        evaluated.
        """
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        exponent_value = int(exponent)
        if (len(integer) > 1 and integer.startswith("0")) or exponent_value >= len(
            self._scientific_exponent_ordinals
        ):
            return match.group()
        mantissa = self._spell(int(integer or "0"))
        if fraction:
            mantissa += " запирка " + " ".join(
                self._small[int(digit)] for digit in fraction
            )
        if sign in {"-", "−"}:
            mantissa = "минус " + mantissa
        elif sign == "+":
            mantissa = "плус " + mantissa
        exponent_words = self._scientific_exponent_ordinals[exponent_value]
        if exponent_sign in {"-", "−"}:
            exponent_words = "минус " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "плус " + exponent_words
        return f"{mantissa} пати десет на {exponent_words} степен"

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect unsupported expressions while allowing Macedonian forms."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=cls._MKD_CANDIDATE_PATTERN,
        )

    @classmethod
    def _is_supported_mkd_amount(cls, token: str) -> bool:
        """Check a complete explicit denar amount with at most two decimals."""
        match = cls._MKD_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign") and match.group("prefix_sign")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        groups = regex.split(r"[. \u00a0\u202f]", amount.split(",")[0])
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        integer = int("".join(groups))
        return integer <= cls.max_value

    def _replace_mkd_amounts(self, text: str) -> str:
        """Render explicitly identified MKD amounts with Macedonian units."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_mkd_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer_text, separator, fraction = amount.partition(",")
            integer = int(regex.sub(r"[. \u00a0\u202f]", "", integer_text))
            major = "денар" if integer == 1 else "денари"
            words = f"{self._spell(integer)} {major}"
            if separator:
                minor_value = int(fraction.ljust(2, "0"))
                if minor_value:
                    minor = "ден" if minor_value == 1 else "дени"
                    words += f" и {self._spell(minor_value)} {minor}"
            sign = match.group("sign") or match.group("prefix_sign") or ""
            if sign in {"-", "−"}:
                return f"минус {words}"
            if sign == "+":
                return f"плус {words}"
            return words

        return self._MKD_AMOUNT_PATTERN.sub(replace, text)

    @staticmethod
    def _percent_suffix(value: int) -> str:
        """Return the canonical Macedonian percentage noun form."""
        singular = value % 10 == 1 and value % 100 != 11
        return " процент" if singular else " проценти"

    def _replace(self, match: re.Match[str]) -> str:
        token = match.group()
        significant = token.lstrip("0") or "0"
        if len(significant) > len(str(self.max_value)):
            return token
        value = int(significant)
        return self._spell(value) if value <= self.max_value else token

    def _under_hundred(self, value: int, gender: str | None = None) -> str:
        if value < 20:
            if value == 1 and gender == "fem":
                return "една"
            if value == 1 and gender == "neu":
                return "едно"
            if value == 2 and gender in {"fem", "neu"}:
                return "две"
            return self._small[value]
        tens, units = divmod(value, 10)
        words = self._tens[tens]
        if not units:
            return words
        unit = self._under_hundred(units, gender)
        return f"{words} и {unit}"

    def _under_thousand(self, value: int, gender: str | None = None) -> str:
        hundreds, remainder = divmod(value, 100)
        words = []
        if hundreds:
            words.append(self._hundreds[hundreds])
        if remainder:
            # Macedonian joins a simple remainder and exact tens with "и";
            # compound tens already contain "и" before the units.
            needs_conjunction = remainder < 20 or remainder % 10 == 0
            conjunction = " и " if hundreds and needs_conjunction else " "
            words.append(
                (conjunction if words else "") + self._under_hundred(remainder, gender)
            )
        return "".join(words)

    def _scale_count(self, count: int, gender: str) -> str:
        if count == 1:
            return ""
        return self._spell(count, gender) + " "

    def _spell(self, value: int, gender: str | None = None) -> str:
        if value == 0:
            return self._small[0]
        words = []
        for scale, singular, plural, scale_gender in self._scales:
            count, value = divmod(value, scale)
            if count:
                count_words = self._scale_count(count, scale_gender)
                uses_singular = count % 10 == 1 and count % 100 != 11
                scale_word = singular if uses_singular else plural
                words.append(f"{count_words}{scale_word}")
        if value:
            needs_conjunction = value < 20 or value % 10 == 0
            conjunction = "и " if words and needs_conjunction else ""
            words.append(conjunction + self._under_thousand(value, gender))
        return " ".join(words)


class MacedonianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert sourced Macedonian cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired reverse converter for API metadata.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = MacedonianDigitsToWordsNumberNormalizer
    max_value = MacedonianDigitsToWordsNumberNormalizer.max_value
    _units = {
        "еден": 1,
        "една": 1,
        "едно": 1,
        "два": 2,
        "две": 2,
        "три": 3,
        "четири": 4,
        "пет": 5,
        "шест": 6,
        "седум": 7,
        "осум": 8,
        "девет": 9,
    }
    _teens = {
        "нула": 0,
        "десет": 10,
        "единаесет": 11,
        "дванаесет": 12,
        "тринаесет": 13,
        "четиринаесет": 14,
        "петнаесет": 15,
        "шеснаесет": 16,
        "седумнаесет": 17,
        "осумнаесет": 18,
        "деветнаесет": 19,
    }
    _tens = {
        "дваесет": 20,
        "триесет": 30,
        "четириесет": 40,
        "педесет": 50,
        "шеесет": 60,
        "седумдесет": 70,
        "осумдесет": 80,
        "деведесет": 90,
    }
    _hundreds = {
        "сто": 100,
        "двесте": 200,
        "триста": 300,
        "четиристотини": 400,
        "петстотини": 500,
        "шестотини": 600,
        "седумстотини": 700,
        "осумстотини": 800,
        "деветстотини": 900,
    }
    _scales = {
        "илјада": (1_000, "one", "feminine"),
        "илјади": (1_000, "many", "feminine"),
        "милион": (1_000_000, "one", "masculine"),
        "милиони": (1_000_000, "many", "masculine"),
        "милијарда": (1_000_000_000, "one", "feminine"),
        "милијарди": (1_000_000_000, "many", "feminine"),
    }
    _number_words = (
        set(_units) | set(_teens) | set(_tens) | set(_hundreds) | set(_scales) | {"и"}
    )
    _ambiguous_singletons = {"еден", "една", "едно"}
    _ordinal_words = {
        "прв",
        "прва",
        "прво",
        "први",
        "првиот",
        "првата",
        "првото",
        "втор",
        "втора",
        "второ",
        "втори",
        "вториот",
        "втората",
        "второто",
        "трет",
        "трета",
        "трето",
        "трети",
        "третиот",
        "третата",
        "третото",
        "четврт",
        "четврта",
        "четврто",
        "четврти",
        "четвртиот",
        "четвртата",
        "четвртото",
        "петти",
        "петта",
        "петто",
        "шести",
        "шеста",
        "шесто",
        "седми",
        "седма",
        "седмо",
        "осми",
        "осма",
        "осмо",
        "деветти",
        "деветта",
        "деветто",
        "десетти",
        "десетта",
        "десетто",
    }
    _ordinal_stems = (frozenset(_teens) - {"нула"}) | frozenset(_tens)
    _month_words = {
        "јануари",
        "февруари",
        "март",
        "април",
        "мај",
        "јуни",
        "јули",
        "август",
        "септември",
        "октомври",
        "ноември",
        "декември",
    }
    _currency_words = {
        "денар",
        "денари",
        "денара",
        "евро",
        "долар",
        "долари",
        "долара",
        "цент",
        "центи",
        "лира",
        "лири",
        "фунта",
        "фунти",
    }
    _percent_words = {"процент", "проценти", "процента"}
    _fraction_words = {
        "половина",
        "половини",
        "третина",
        "третини",
        "четвртина",
        "четвртини",
        "петтина",
        "петтини",
    }
    _multiplicative_words = {"пат", "пати"}
    _date_time_prefixes = {
        "година",
        "години",
        "годината",
        "часот",
        "часа",
        "минута",
        "минути",
        "секунда",
        "секунди",
        "во",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word != "и" and cls._is_number_word(word)

    @classmethod
    def _is_ordinal_form(cls, word: str) -> bool:
        """Recognize common ordinal forms that must not be partly converted."""
        if word in cls._ordinal_words:
            return True
        stems = cls._ordinal_stems
        for ending in ("ти", "та", "то"):
            if word.endswith(ending) and word[: -len(ending)] in stems:
                return True
        for ending in ("тиот", "тата", "тото", "тите"):
            if word.endswith(ending) and word[: -len(ending)] in stems:
                return True
        return False

    @classmethod
    def _parse_under_hundred(
        cls,
        words: list[str],
        start: int,
        end: int,
        gender: str | None = None,
        in_compound: bool = False,
    ) -> int | None:
        if start >= end:
            return None
        if end - start == 1:
            word = words[start]
            if word in cls._ambiguous_singletons and not in_compound:
                return None
            if word in cls._units:
                value = cls._units[word]
                if gender == "feminine" and value == 1 and word != "една":
                    return None
                if gender == "feminine" and value == 2 and word != "две":
                    return None
                if gender == "masculine" and value == 1 and word != "еден":
                    return None
                if gender == "masculine" and value == 2 and word != "два":
                    return None
                return value
            return cls._teens.get(word, cls._tens.get(word))
        if (
            end - start == 3
            and words[start] in cls._tens
            and words[start + 1] == "и"
            and words[start + 2] in cls._units
        ):
            word = words[start + 2]
            unit = cls._units[word]
            if gender == "feminine" and unit == 1 and word != "една":
                return None
            if gender == "feminine" and unit == 2 and word != "две":
                return None
            if gender == "masculine" and unit == 1 and word != "еден":
                return None
            if gender == "masculine" and unit == 2 and word != "два":
                return None
            return cls._tens[words[start]] + unit
        return None

    @classmethod
    def _parse_under_thousand(
        cls,
        words: list[str],
        start: int,
        end: int,
        gender: str | None = None,
        in_compound: bool = False,
    ) -> int | None:
        if start >= end:
            return None
        if words[start] not in cls._hundreds:
            return cls._parse_under_hundred(words, start, end, gender, in_compound)
        hundred = cls._hundreds[words[start]]
        if start + 1 == end:
            return hundred
        remainder_start = start + 1
        has_conjunction = words[remainder_start] == "и"
        if has_conjunction:
            remainder_start += 1
        remainder = cls._parse_under_hundred(
            words, remainder_start, end, gender, in_compound=True
        )
        if remainder is None or remainder == 0:
            return None
        requires_conjunction = remainder < 20 or remainder % 10 == 0
        if has_conjunction != requires_conjunction:
            return None
        return hundred + remainder

    @classmethod
    def _parse_cardinal(cls, words: list[str], start: int, end: int) -> int | None:
        if start >= end:
            return None
        markers = [index for index in range(start, end) if words[index] in cls._scales]
        if not markers:
            return cls._parse_under_thousand(words, start, end)
        total = 0
        cursor = start
        previous_scale = cls.max_value + 1
        for marker in markers:
            scale, form, gender = cls._scales[words[marker]]
            if scale >= previous_scale:
                return None
            if marker == cursor:
                coefficient = 1 if form == "one" and not total else None
            elif marker == cursor + 1 and words[cursor] in {"еден", "една", "едно"}:
                expected = "една" if gender == "feminine" else "еден"
                coefficient = 1 if words[cursor] == expected else None
            else:
                coefficient = cls._parse_under_thousand(words, cursor, marker, gender)
            if coefficient is None or coefficient == 0:
                return None
            uses_singular = coefficient % 10 == 1 and coefficient % 100 != 11
            if (form == "one") != uses_singular:
                return None
            total += coefficient * scale
            cursor = marker + 1
            previous_scale = scale
        if cursor < end:
            has_conjunction = words[cursor] == "и"
            remainder_start = cursor + 1 if has_conjunction else cursor
            remainder = cls._parse_under_thousand(
                words, remainder_start, end, in_compound=has_conjunction
            )
            if remainder is None or remainder == 0:
                return None
            requires_conjunction = remainder < 20 or remainder % 10 == 0
            if has_conjunction != requires_conjunction:
                return None
            total += remainder
        return total if total <= cls.max_value else None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        stop = start
        while stop < len(words) and cls._is_number_word(words[stop]):
            stop += 1
        for end in range(stop, start, -1):
            value = cls._parse_cardinal(words, start, end)
            if value is not None:
                return value, end
        return None

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        if end >= len(words) or words[end] != "и" or end + 1 >= len(words):
            return False
        previous, following = words[end - 1], words[end + 1]
        if cls._is_ordinal_form(following):
            return False
        if previous in cls._hundreds:
            value = cls._following_under_hundred(words, end + 1)
            return value is None
        if previous in cls._scales:
            value = cls._following_under_hundred(words, end + 1)
            return value is None
        if previous in cls._tens and following in cls._units:
            return False
        return True

    @classmethod
    def _following_under_hundred(cls, words: list[str], start: int) -> int | None:
        for end in range(min(len(words), start + 3), start, -1):
            value = cls._parse_under_hundred(words, start, end)
            if value is not None:
                return value
        return None

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        preceding = cls._previous_word_in_sentence(text, matches, start)
        if preceding is not None:
            if preceding in {"минус", "плус", "негативен"} | cls._date_time_prefixes:
                return False
            if (
                start >= 2
                and preceding == "и"
                and cls._tokens_share_sentence(text, matches, start - 2, start - 1)
                and cls._normalize_word(matches[start - 2].group())
                in cls._currency_words | cls._percent_words
            ):
                return False
        following = cls._following_word_in_sentence(text, matches, end)
        if following is not None:
            gap = text[matches[end - 1].end() : matches[end].start()]
            if gap.isspace() and (
                following in cls._currency_words
                or following in cls._percent_words
                or following in cls._fraction_words
                or following in cls._multiplicative_words
                or following in cls._month_words
                or cls._is_ordinal_form(following)
                or following in cls._date_time_prefixes
            ):
                return False
        return True
