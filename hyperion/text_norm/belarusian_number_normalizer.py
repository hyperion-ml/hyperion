"""Belarusian cardinal and numeric-expression normalization."""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_BE_ONES = {
    "нуль": 0,
    "адзін": 1,
    "адна": 1,
    "адно": 1,
    "два": 2,
    "дзве": 2,
    "тры": 3,
    "чатыры": 4,
    "пяць": 5,
    "шэсць": 6,
    "сем": 7,
    "восем": 8,
    "дзевяць": 9,
}
_BE_TEENS = {
    "дзесяць": 10,
    "адзінаццаць": 11,
    "дванаццаць": 12,
    "трынаццаць": 13,
    "чатырнаццаць": 14,
    "пятнаццаць": 15,
    "шаснаццаць": 16,
    "сямнаццаць": 17,
    "васямнаццаць": 18,
    "дзевятнаццаць": 19,
}
_BE_TENS = {
    "дваццаць": 20,
    "трыццаць": 30,
    "сорак": 40,
    "пяцьдзясят": 50,
    "шэсцьдзясят": 60,
    "семдзесят": 70,
    "восемдзесят": 80,
    "дзевяноста": 90,
}
_BE_HUNDREDS = {
    "сто": 100,
    "дзвесце": 200,
    "трыста": 300,
    "чатырыста": 400,
    "пяцьсот": 500,
    "шэсцьсот": 600,
    "семсот": 700,
    "восемсот": 800,
    "дзевяцьсот": 900,
}
_BE_SCALES = {
    "тысяча": (1_000, ("тысяча", "тысячы", "тысяч")),
    "тысячы": (1_000, ("тысяча", "тысячы", "тысяч")),
    "тысяч": (1_000, ("тысяча", "тысячы", "тысяч")),
    "мільён": (1_000_000, ("мільён", "мільёны", "мільёнаў")),
    "мільёны": (1_000_000, ("мільён", "мільёны", "мільёнаў")),
    "мільёнаў": (1_000_000, ("мільён", "мільёны", "мільёнаў")),
    "мільярд": (1_000_000_000, ("мільярд", "мільярды", "мільярдаў")),
    "мільярды": (1_000_000_000, ("мільярд", "мільярды", "мільярдаў")),
    "мільярдаў": (1_000_000_000, ("мільярд", "мільярды", "мільярдаў")),
}
_BE_NUMBER_WORDS = (
    set(_BE_ONES) | set(_BE_TEENS) | set(_BE_TENS) | set(_BE_HUNDREDS) | set(_BE_SCALES)
)
_BE_GROUPED_INTEGER = r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
_BE_BYN_AMOUNT = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
    r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:BYN))\s*"
    r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>"
    + _BE_GROUPED_INTEGER
    + r"(?:,\p{Nd}{1,2})?)|(?P<suffix_amount>"
    + _BE_GROUPED_INTEGER
    + r"(?:,\p{Nd}{1,2})?)\s*(?P<suffix>(?i:BYN)))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
)
_BE_BYN_CANDIDATE = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[+\-−]?"
    r"(?:BYN\s*[+\-−]?\s*"
    + _BE_GROUPED_INTEGER
    + r"(?:,\p{Nd}+)?|"
    + _BE_GROUPED_INTEGER
    + r"(?:,\p{Nd}+)?\s*BYN)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
    flags=regex.IGNORECASE,
)
_BE_BYN_SCIENTIFIC = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])(?:"
    r"(?P<prefix_sign>[+\-−]?)(?P<prefix>(?i:BYN))\s*"
    r"(?P<prefix_number_sign>[+\-−]?)\s*"
    r"(?P<prefix_number>\p{Nd}+(?:,\p{Nd}+)?"
    r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
    r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))|"
    r"(?P<suffix_number>[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
    r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
    r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))\s*"
    r"(?P<suffix>(?i:BYN)))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
)
_BE_ARITHMETIC_CANDIDATE = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
    r"[+\-−]?\p{Nd}+(?:,\p{Nd}+)?\s*"
    r"(?:\+|−|-|×|x|X|÷|/)\s*[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
)
_BE_FRACTION_DENOMINATORS = {
    1: ("дзясятая", "дзясятыя", "дзясятых"),
    2: ("сотая", "сотыя", "сотых"),
    3: ("тысячная", "тысячныя", "тысячных"),
    4: ("дзесяцітысячная", "дзесяцітысячныя", "дзесяцітысячных"),
}


class BelarusianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Belarusian cardinals and numeric expressions.

    Args:
        gender: Canonical gender for standalone groups, ``masculine`` or
            ``feminine``. Scale agreement, such as feminine ``тысяча``, is
            applied independently.

    Attributes:
        max_value: Largest supported value (999,999,999,999).
        gender: Gender used for standalone groups.
    """

    max_value = 999_999_999_999
    _ones_m = (
        "нуль",
        "адзін",
        "два",
        "тры",
        "чатыры",
        "пяць",
        "шэсць",
        "сем",
        "восем",
        "дзевяць",
    )
    _ones_f = (
        "нуль",
        "адна",
        "дзве",
        "тры",
        "чатыры",
        "пяць",
        "шэсць",
        "сем",
        "восем",
        "дзевяць",
    )
    _teens = (
        "дзесяць",
        "адзінаццаць",
        "дванаццаць",
        "трынаццаць",
        "чатырнаццаць",
        "пятнаццаць",
        "шаснаццаць",
        "сямнаццаць",
        "васямнаццаць",
        "дзевятнаццаць",
    )
    _tens = (
        "",
        "",
        "дваццаць",
        "трыццаць",
        "сорак",
        "пяцьдзясят",
        "шэсцьдзясят",
        "семдзесят",
        "восемдзесят",
        "дзевяноста",
    )
    _hundreds = (
        "",
        "сто",
        "дзвесце",
        "трыста",
        "чатырыста",
        "пяцьсот",
        "шэсцьсот",
        "семсот",
        "восемсот",
        "дзевяцьсот",
    )
    _scales = (
        (1_000_000_000, ("мільярд", "мільярды", "мільярдаў"), False),
        (1_000_000, ("мільён", "мільёны", "мільёнаў"), False),
        (1_000, ("тысяча", "тысячы", "тысяч"), True),
    )

    def __init__(self, gender: str = "masculine") -> None:
        """Initialize the Belarusian number normalizer.

        Args:
            gender: Canonical gender for standalone one/two forms.

        Raises:
            ValueError: If ``gender`` is not ``masculine`` or ``feminine``.
        """
        if gender not in ("masculine", "feminine"):
            raise ValueError("gender must be 'masculine' or 'feminine'")
        self.gender = gender

    def __call__(self, text: str) -> str:
        """Expand sourced Belarusian numeric forms and protect unsupported ones.

        Args:
            text: Text containing Belarusian numeric expressions.

        Returns:
            Text with supported numeric expressions spelled in Belarusian.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"BYN|Br|руб(?:ль|ля|лі|лёў|лёў)?"
        )
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_expression,
            additional_pattern=regex.compile(
                rf"(?:{_BE_ARITHMETIC_CANDIDATE.pattern}|"
                rf"{_BE_BYN_CANDIDATE.pattern}|{_BE_BYN_SCIENTIFIC.pattern})",
                flags=_BE_ARITHMETIC_CANDIDATE.flags
                | _BE_BYN_CANDIDATE.flags
                | _BE_BYN_SCIENTIFIC.flags,
            ),
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_byn_scientific_amounts(text)
        text = _BE_BYN_AMOUNT.sub(self._replace_byn_amount, text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_decimal_expressions(text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_expression(cls, token: str) -> bool:
        """Validate complete Belarusian decimal/percent or BYN expressions."""
        if cls._is_supported_byn_scientific_amount(token):
            return True
        if cls._is_supported_byn_amount(token):
            return True
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, fraction_digits, _, _ = scientific
            return (
                not (len(integer_digits) > 1 and integer_digits.startswith("0"))
                and len(fraction_digits) <= 4
            )
        match = BaseNumberNormalizer._decimal_percent_expression_pattern(
            (",",), (" ", "\u00a0", "\u202f"), allow_positive_sign=True
        ).fullmatch(token)
        if match is None:
            return False
        fraction = match.group("fraction")
        return (
            fraction is None or len(fraction) <= 4
        ) and BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(" ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Belarusian scientific notation without evaluating its power."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render scientific notation with a deterministic Belarusian reading."""
        rendered = self._render_scientific_expression(match.group())
        return rendered if rendered is not None else match.group()

    def _render_scientific_expression(self, token: str) -> str | None:
        """Render a complete supported Belarusian scientific literal."""
        parts = self._scientific_components(token)
        if parts is None or not self._is_supported_expression(token):
            return None
        return self._format_scientific_components(parts)

    def _format_scientific_components(self, parts) -> str:
        """Render parsed scientific components using Belarusian math wording."""
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if fraction_digits:
            sign_prefix = sign if sign in {"-", "−", "+"} else ""
            mantissa = self._replace_decimal_expressions(
                f"{sign_prefix}{int(integer_digits)},{fraction_digits}"
            )
        else:
            mantissa = self._spell(int(integer_digits))
            if sign in {"-", "−"}:
                mantissa = f"мінус {mantissa}"
            elif sign == "+":
                mantissa = f"плюс {mantissa}"
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = f"мінус {exponent}"
        elif exponent_sign == "+":
            exponent = f"плюс {exponent}"
        # The school text documents readings of powers as ``a ў ступені n``
        # and the mathematical term ``паказчык ступені``. This expanded
        # scoring phrase keeps the exponent explicit and does not evaluate it.
        return f"{mantissa} памножыць на дзесяць з паказчыкам ступені {exponent}"

    @classmethod
    def _byn_scientific_components(cls, token: str) -> str | None:
        """Extract a validated scientific literal from an explicit BYN amount."""
        match = _BE_BYN_SCIENTIFIC.fullmatch(token)
        if match is None:
            return None
        if match.group("prefix"):
            signs = (
                match.group("prefix_sign") or "",
                match.group("prefix_number_sign") or "",
            )
            if sum(bool(sign) for sign in signs) > 1:
                return None
            number = signs[0] + signs[1] + match.group("prefix_number")
        else:
            number = match.group("suffix_number")
        parts = cls._scientific_components(number)
        if (
            parts is None
            or (len(parts[1]) > 1 and parts[1].startswith("0"))
            or len(parts[2]) > 4
        ):
            return None
        return number

    @classmethod
    def _is_supported_byn_scientific_amount(cls, token: str) -> bool:
        return cls._byn_scientific_components(token) is not None

    def _replace_byn_scientific_amounts(self, text: str) -> str:
        """Render explicit BYN scientific expressions with a currency name."""

        def replace(match: regex.Match[str]) -> str:
            number = self._byn_scientific_components(match.group())
            if number is None:
                return match.group()
            words = self._render_scientific_expression(number)
            return f"{words} беларускіх рублёў" if words is not None else match.group()

        return _BE_BYN_SCIENTIFIC.sub(replace, text)

    @classmethod
    def _is_supported_byn_amount(cls, token: str) -> bool:
        """Check the exact syntax and range of an explicit BYN amount."""
        match = _BE_BYN_AMOUNT.fullmatch(token)
        if match is None:
            return False
        sign_before = match.group("sign_before") or ""
        sign_after = match.group("sign_after") or ""
        if sign_before and sign_after:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return (
            BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(" ", "\u00a0", "\u202f"),
            )
            is not None
        )

    def _replace_byn_amount(self, match: regex.Match[str]) -> str:
        """Render one explicit BYN amount with Belarusian agreement."""
        if not self._is_supported_byn_amount(match.group()):
            return match.group()
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        value, fraction = BaseNumberNormalizer._parse_euro_amount(
            amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(" ", "\u00a0", "\u202f"),
        )
        rubel_forms = ("рубель", "рублі", "рублёў")
        rubel_form = self._quantity_form(value, rubel_forms)
        rubel_adjective = (
            "беларускі"
            if rubel_form == 0
            else "беларускія" if rubel_form == 1 else "беларускіх"
        )
        words = (
            f"{self._spell(value, gender='masculine')} "
            f"{rubel_adjective} {rubel_forms[rubel_form]}"
        )
        if fraction is not None:
            kopecks = int(fraction.ljust(2, "0"))
            kopeck_forms = ("капейка", "капейкі", "капеек")
            kopeck_form = self._quantity_form(kopecks, kopeck_forms)
            words += (
                f" {self._spell(kopecks, gender='feminine')} "
                f"{kopeck_forms[kopeck_form]}"
            )
        sign = match.group("sign_before") or match.group("sign_after") or ""
        if sign in {"-", "−"}:
            return f"мінус {words}"
        return f"плюс {words}" if sign == "+" else words

    @staticmethod
    def _quantity_form(value: int, forms: tuple[str, str, str]) -> int:
        """Select Belarusian singular, paucal, or genitive-plural form."""
        last_two = value % 100
        if 11 <= last_two <= 14:
            return 2
        last = value % 10
        if last == 1:
            return 0
        if 2 <= last <= 4:
            return 1
        return 2

    def _replace_decimal_expressions(self, text: str) -> str:
        """Render locale-validated comma decimals, signs, and percentages."""
        pattern = BaseNumberNormalizer._decimal_percent_expression_pattern(
            (",",), (" ", "\u00a0", "\u202f"), allow_positive_sign=True
        )

        def replace(match: regex.Match[str]) -> str:
            original = match.group()
            if not self._is_supported_expression(original):
                return original
            integer = match.group("integer")
            integer = regex.sub(r"[ \u00a0\u202f]", "", integer)
            integer = "".join(str(unicodedata.decimal(c)) for c in integer)
            value = int(integer)
            words = self._spell(value)
            fraction = match.group("fraction")
            if fraction is not None:
                fraction = "".join(str(unicodedata.decimal(c)) for c in fraction)
                place = len(fraction)
                fraction_value = int(fraction)
                forms = _BE_FRACTION_DENOMINATORS[place]
                form = self._quantity_form(fraction_value, forms)
                fraction_words = self._spell(fraction_value, gender="feminine")
                whole_forms = ("цэлая", "цэлыя", "цэлых")
                whole_form = self._quantity_form(value, whole_forms)
                whole_words = self._spell(value, gender="feminine")
                words = (
                    f"{whole_words} {whole_forms[whole_form]} "
                    f"{fraction_words} {forms[form]}"
                )
            if match.group("percent"):
                percent_forms = ("працэнт", "працэнты", "працэнтаў")
                percent_word = (
                    "працэнта"
                    if fraction is not None
                    else percent_forms[self._quantity_form(value, percent_forms)]
                )
                words += f" {percent_word}"
            if match.group("sign") in {"-", "−"}:
                words = f"мінус {words}"
            elif match.group("sign") == "+":
                words = f"плюс {words}"
            return words

        return pattern.sub(replace, text)

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Allow validated Belarusian expressions through text cleanup."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=(
                BelarusianDigitsToWordsNumberNormalizer._is_supported_expression
            ),
            additional_pattern=_BE_BYN_CANDIDATE,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int, feminine: bool = False) -> str:
        if value == 0:
            return ""
        ones = self._ones_f if feminine else self._ones_m
        words = []
        hundreds, value = divmod(value, 100)
        if hundreds:
            words.append(self._hundreds[hundreds])
        if value >= 20:
            tens, units = divmod(value, 10)
            words.append(self._tens[tens])
            if units:
                words.append(ones[units])
        elif value >= 10:
            words.append(self._teens[value - 10])
        elif value:
            words.append(ones[value])
        return " ".join(words)

    @staticmethod
    def _scale_form(value: int, forms: tuple[str, str, str]) -> str:
        last_two = value % 100
        if 11 <= last_two <= 14:
            return forms[2]
        last = value % 10
        if last == 1:
            return forms[0]
        if 2 <= last <= 4:
            return forms[1]
        return forms[2]

    def _spell(self, value: int, gender: str | None = None) -> str:
        gender = gender or self.gender
        if value == 0:
            return self._ones_m[0]
        groups = []
        for scale, forms, feminine in self._scales:
            group, value = divmod(value, scale)
            if not group:
                continue
            group_words = self._under_thousand(
                group, feminine=feminine or gender == "feminine"
            )
            scale_words = self._scale_form(group, forms)
            groups.append(f"{group_words} {scale_words}")
        if value:
            groups.append(self._under_thousand(value, feminine=gender == "feminine"))
        return " ".join(groups)


class BelarusianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Belarusian nominative cardinal words and scale agreement.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word class for API metadata.
        max_value: Largest cardinal value accepted by this parser.
        gender: Retained renderer setting; forward parsing accepts both genders.
    """

    digits_to_words_normalizer_class = BelarusianDigitsToWordsNumberNormalizer
    max_value = BelarusianDigitsToWordsNumberNormalizer.max_value

    def __init__(self, gender: str = "masculine") -> None:
        """Initialize while retaining the reverse normalizer's gender option.

        Args:
            gender: Canonical gender option from the paired reverse API.

        Raises:
            ValueError: If ``gender`` is not masculine or feminine.
        """
        if gender not in {"masculine", "feminine"}:
            raise ValueError("gender must be 'masculine' or 'feminine'")
        self.gender = gender
        self.digits_to_words_normalizer = BelarusianDigitsToWordsNumberNormalizer(
            gender=gender
        )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in _BE_NUMBER_WORDS

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word in _BE_ONES or word in _BE_TEENS:
            return _BE_ONES.get(word, _BE_TEENS.get(word)), start + 1
        if word in _BE_TENS:
            value = _BE_TENS[word]
            if start + 1 < len(words) and words[start + 1] in _BE_ONES:
                unit = _BE_ONES[words[start + 1]]
                if unit == 0:
                    return None
                return value + unit, start + 2
            return value, start + 1
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] in _BE_HUNDREDS:
            value = _BE_HUNDREDS[words[start]]
            end = start + 1
            remainder = cls._parse_under_hundred(words, end)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                value += remainder[0]
                end = remainder[1]
            return value, end
        return cls._parse_under_hundred(words, start)

    @staticmethod
    def _expected_scale_form(value: int, forms: tuple[str, str, str]) -> str:
        last_two = value % 100
        if 11 <= last_two <= 14:
            return forms[2]
        last = value % 10
        if last == 1:
            return forms[0]
        if 2 <= last <= 4:
            return forms[1]
        return forms[2]

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start < len(words) and words[start] in _BE_SCALES:
            scale, forms = _BE_SCALES[words[start]]
            if words[start] != forms[0]:
                return None
            total, previous_scale, end = scale, scale, start + 1
            if end == len(words):
                return total, end
            if words[end] in _BE_SCALES:
                group = 1
            else:
                remainder = cls._parse_under_thousand(words, end)
                if remainder is None or remainder[0] == 0:
                    return None
                group, end = remainder
        else:
            total, previous_scale = 0, cls.max_value * 10
            first = cls._parse_under_thousand(words, start)
            if first is None:
                return None
            group, end = first
            if group == 0:
                return 0, end

        while end < len(words) and words[end] in _BE_SCALES:
            scale, forms = _BE_SCALES[words[end]]
            if scale >= previous_scale:
                return None
            if words[end] != cls._expected_scale_form(group, forms):
                return None
            total += group * scale
            if total > cls.max_value:
                return None
            previous_scale = scale
            end += 1
            if end == len(words):
                return total, end
            if words[end] in _BE_SCALES:
                group = 1
                continue
            parsed = cls._parse_under_thousand(words, end)
            if parsed is None or parsed[0] == 0:
                return None
            group, end = parsed

        value = total + group
        return (value, end) if value <= cls.max_value else None

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        # ``адзін аднаго/аднаму`` is a sourced reciprocal construction, not a
        # standalone cardinal followed by another number.
        return not (
            words[start] == "адзін"
            and start + 1 < len(words)
            and words[start + 1] in {"аднаго", "аднаму"}
        )
